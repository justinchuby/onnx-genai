use super::*;
use onnx_genai_metadata::StateUpdate;
use onnx_runtime_session::{KeyedWeightFile, PendingHostArray};

mod producer;
use producer::{CapacityPair, Transfer, TransferPlan};

/// An exclusive, token-only Native CPU owner with an explicitly paired
/// all-visible logical-prefix graph. This never changes the shared Engine.
pub struct FixedCapacityHostDecoder {
    active: NativeDecodeSession,
    pending: Option<(PairedImport, NativeDecodeSession)>,
}

impl FixedCapacityHostDecoder {
    pub(crate) fn open(
        sources: &[onnx_runtime_loader::AdmittedWeightSource],
        options: onnx_genai_mobius::gguf::BuildOptions,
        (initial, larger): (usize, usize),
        resources: onnx_runtime_ep_cpu::CpuMemoryResources,
        scope: crate::ProcessorAllocationScope,
        mapping: Arc<dyn onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission>,
        load_limits: onnx_runtime_loader::OnnxLoadLimits,
    ) -> anyhow::Result<Self> {
        let pair = CapacityPair::build_sources(sources, options, initial, larger)
            .and_then(CapacityPair::with_logical_prefix)
            .map_err(anyhow::Error::msg)?;
        let provider = Arc::new(
            onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources)
                .context("initialize the paired Host execution provider on the prepared source's memory authority")?,
        );
        let provider: Arc<dyn onnx_runtime_ep_api::ExecutionProvider> = provider;
        let domain = provider.resource_domain().context(
            "fixed-capacity Host execution requires the CPU provider to retain the prepared resource domain",
        )?;
        let execution_resources = Arc::new(
            onnx_runtime_ep_api::resources::ExecutionResources::new(domain.clone(), vec![])?,
        );
        let sibling_storage = onnx_runtime_session::SiblingStoragePolicy::HostFunding(
            onnx_runtime_session::HostExecutorFunding::new(scope.host_resource_funding()?)?,
        );
        let (plan, active, target) = PairedImport::prepare(&pair, |model, weights| {
            let builder = InferenceSession::builder()
                .model_graph_with_keyed_weights(model.graph.clone(), weights.to_vec())
                .load_limits(load_limits)
                .runtime_policy(crate::native_decode_device::session_runtime_policy())
                .option("optimization", "none")
                .external_weight_mapping_admission(mapping.clone())
                .execution_provider(provider.clone())
                .cpu_fallback_provider(provider.clone())
                .execution_resources(execution_resources.clone())
                .sibling_executor_storage(sibling_storage.clone());
            bind(model, builder.build()?, Some(scope.clone()))
        })?;
        Ok(Self {
            active,
            pending: Some((plan, target)),
        })
    }

    /// Currently active slot count.
    pub fn capacity(&self) -> usize {
        self.active
            .fixed_attention_context
            .expect("paired Host decoder is validated as a fixed capacity")
    }

    /// Materialized token count, excluding any unsubmitted token.
    pub fn current_len(&self) -> usize {
        self.active.current_len()
    }

    /// Append tokens and return all of their logits on the active executor.
    pub fn decode(&mut self, tokens: &[TokenId]) -> anyhow::Result<LogitsBatch> {
        self.active.decode(tokens, self.current_len())
    }

    /// Atomically activate the admitted larger executor without token replay.
    /// A failed stage leaves the current executor and its cursor unchanged.
    pub fn grow(&mut self) -> anyhow::Result<()> {
        let cut = FixedCut::capture(&self.active)?;
        let (plan, mut target) = self.pending.take().context(
            "fixed-capacity Host decoder has no unused growth transition; open a new pair for a different ceiling",
        )?;
        if let Err(error) = plan.stage(&self.active, &cut, &mut target) {
            self.pending = Some((plan, target));
            return Err(error.context(
                "stage the admitted larger Host executor; the original owner is unchanged",
            ));
        }
        self.active = target;
        Ok(())
    }
}

struct PairedImport {
    source: Arc<()>,
    target: Arc<()>,
    initial_target: past_state::NativePastVersion,
    transfer: TransferPlan,
}

struct FixedCut {
    graph: NativeHostPastCheckpoint,
    conditioning: NativeConditioningCheckpoint,
}

impl FixedCut {
    fn capture(decoder: &NativeDecodeSession) -> anyhow::Result<Self> {
        Ok(Self {
            graph: decoder
                .capture_host_past_checkpoint()
                .context("fixed state capture needs an original Host graph owner")?,
            conditioning: decoder.capture_conditioning_checkpoint(),
        })
    }
}

struct PrefixCopy {
    old_stride: usize,
    new_stride: usize,
    bytes: usize,
    target_bytes: usize,
}

impl PrefixCopy {
    fn check(slot: &Transfer, value: &Tensor, len: usize, axis: usize) -> anyhow::Result<Self> {
        let old = &slot.old_shape;
        let new = &slot.new_shape;
        anyhow::ensure!(
            old.len() == new.len()
                && old
                    .iter()
                    .zip(new)
                    .enumerate()
                    .all(|(i, (a, b))| i == axis || a == b)
                && old
                    .get(axis)
                    .zip(new.get(axis))
                    .is_some_and(|(a, b)| len <= *a && a < b)
                && !old.contains(&0)
                && !value.dtype.is_sub_byte()
                && value.dtype != DataType::String,
            "fixed state '{}' has invalid growth geometry on axis {axis} at position {len}; rebuild the paired capacity plan",
            slot.input
        );
        let extent = |shape: &[usize]| shape.iter().try_fold(1usize, |n, &dim| n.checked_mul(dim));
        let stride = |shape: &[usize]| {
            extent(&shape[axis..]).and_then(|n| value.dtype.checked_storage_bytes(n))
        };
        let outer = extent(&old[..axis]).context("fixed state outer extent overflows")?;
        let old_stride = stride(old).context("fixed state source stride overflows")?;
        let new_stride = stride(new).context("fixed state destination stride overflows")?;
        let bytes = extent(&old[axis + 1..])
            .and_then(|n| n.checked_mul(len))
            .and_then(|n| value.dtype.checked_storage_bytes(n))
            .context("fixed state prefix byte count overflows")?;
        anyhow::ensure!(
            outer.checked_mul(old_stride) == Some(value.as_bytes().len())
                && outer.checked_mul(new_stride).is_some(),
            "fixed state '{}' backing does not match the paired geometry; capture from the prepared source graph",
            slot.input
        );
        Ok(Self {
            old_stride,
            new_stride,
            bytes,
            target_bytes: outer * new_stride,
        })
    }

    fn copy(
        &self,
        source: &[u8],
        seed: &[u8],
        target: &mut [u8],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if target.len() != self.target_bytes {
            return Err(std::io::Error::other("fixed state initializer shape differs from the paired destination geometry; rebuild the paired graph and initializer").into());
        }
        for ((src, dst), initial) in source
            .chunks_exact(self.old_stride)
            .zip(target.chunks_exact_mut(self.new_stride))
            .zip(seed.chunks_exact(self.new_stride))
        {
            dst[..self.bytes].copy_from_slice(&src[..self.bytes]);
            dst[self.bytes..].copy_from_slice(&initial[self.bytes..]);
        }
        Ok(())
    }
}

impl PairedImport {
    fn prepare(
        pair: &CapacityPair,
        mut bind: impl FnMut(
            &onnx_genai_mobius::models::decoder::BuiltModel,
            &[KeyedWeightFile],
        ) -> anyhow::Result<NativeDecodeSession>,
    ) -> anyhow::Result<(Self, NativeDecodeSession, NativeDecodeSession)> {
        let (transfer, source, target) = pair
            .prepare(|model, files| bind(model, files).map_err(|error| format!("{error:#}")))
            .map_err(anyhow::Error::msg)?;
        let plan = Self {
            source: source.physical_output_origin.clone(),
            target: target.physical_output_origin.clone(),
            initial_target: target.past.version().context(
                "paired fixed state destination has no initialized Host buffers; bind its declared replacement state",
            )?,
            transfer,
        };
        Ok((plan, source, target))
    }

    fn stage(
        &self,
        source: &NativeDecodeSession,
        cut: &FixedCut,
        target: &mut NativeDecodeSession,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(&self.source, &source.physical_output_origin)
                && Arc::ptr_eq(&self.target, &target.physical_output_origin),
            "fixed state plan belongs to a different source or destination graph owner; prepare this exact capacity pair"
        );
        anyhow::ensure!(
            Arc::ptr_eq(&cut.graph.origin, &self.source),
            "fixed state checkpoint belongs to a different source owner; recapture on the paired source graph"
        );
        let len = cut.graph.len;
        let past = cut.graph.full_past().context(
            "fixed state transfer requires a complete immutable Host past checkpoint; recapture the source before growth",
        )?;
        anyhow::ensure!(
            source.current_len == len
                && past
                    .version()
                    .is_some_and(|version| version.matches(&source.past)),
            "fixed state transfer requires the current committed cut; recapture the source before growth"
        );
        let caps = source
            .fixed_attention_context
            .zip(target.fixed_attention_context);
        anyhow::ensure!(
            caps.is_some_and(|(a, b)| len > 0 && len <= a && a < b)
                && target.current_len == 0
                && self.initial_target.matches(&target.past)
                && target.last_conditioning.is_none(),
            "fixed state transfer requires a materialized prefix and a fresh larger fixed-capacity destination; prepare a new destination"
        );
        for decoder in [source, &*target] {
            anyhow::ensure!(
                decoder.session.device_id().device_type == DeviceType::Cpu
                    && decoder.cuda.is_none()
                    && decoder.cpu_kv.is_none()
                    && decoder.shared_state_pool.is_none()
                    && decoder.compact_gqa.is_empty()
                    && decoder.prefix_window.is_none()
                    && decoder.exact_source_ports.is_empty()
                    && decoder.request_bindings.is_none()
                    && !decoder.has_eager_step_inputs()
                    && decoder.conditioning_identity.is_none(),
                "fixed state transfer only qualifies unconditioned token inputs and explicit Host replacement buffers; retain the original decoder for other state"
            );
            decoder.session.ensure_original_host_arena()
                .context("fixed state transfer needs both original Host arenas; complete cleanup or reload the paired graphs")?;
        }
        source.validate_conditioning_checkpoint(&cut.conditioning)?;
        anyhow::ensure!(
            source.conditioning_outputs == target.conditioning_outputs
                && source
                    .conditioning_outputs
                    .iter()
                    .eq(source.hidden_output.iter())
                && cut.conditioning.outputs.is_some() == !target.conditioning_outputs.is_empty(),
            "fixed state transfer cannot preserve a different or incomplete hidden output inventory; bind only the qualified paired outputs"
        );
        past.require_host_completion()?;
        target.past.require_host_completion()?;
        let transfers = self.transfer.slots();
        anyhow::ensure!(
            transfers.len() == past.len()
                && transfers.len() == target.past.len()
                && transfers.len() == source.present_to_past.len()
                && transfers.len() == target.present_to_past.len(),
            "fixed state plan does not cover the complete source and destination inventory; rebuild the paired plan"
        );
        let mut names = std::collections::HashSet::new();
        let slots = transfers.iter().map(|slot| {
            let name = &slot.input;
            let value = past.get(name).with_context(|| format!("fixed state '{name}' is missing from the source checkpoint; capture the full boundary"))?;
            let seed = target.past.get(name).with_context(|| format!("fixed state '{name}' is missing its destination initializer; prepare the paired graph"))?;
            anyhow::ensure!(
                names.insert(name) && value.shape == slot.old_shape && value.device().is_host_accessible() && value.layout.is_contiguous(&value.shape),
                "fixed state '{name}' is duplicated or does not match the paired contiguous source geometry; rebuild the plan from these graphs"
            );
            anyhow::ensure!(
                seed.dtype == value.dtype && seed.shape == slot.new_shape
                    && seed.device().is_host_accessible() && seed.layout.is_contiguous(&seed.shape),
                "fixed state '{name}' initializer does not match the paired contiguous destination geometry; rebuild the plan from these graphs"
            );
            let binding = |decoder: &NativeDecodeSession, shape: &[usize]| {
                let binding = decoder.state_bindings.get(name).with_context(|| format!("fixed state '{name}' is not bound; export the paired port"))?;
                anyhow::ensure!(
                    matches!(binding.update, StateUpdate::Replace)
                        && decoder.present_to_past.get(&slot.output) == Some(name)
                        && decoder.compressed_state.transition_for_present(&slot.output).is_none(),
                    "fixed state '{name}' is not the paired exact replacement; export its declared port and transition"
                );
                binding.validate_shape(name, value.dtype, shape, len)
            };
            binding(source, &slot.old_shape)?;
            binding(target, &slot.new_shape)?;
            let prefix = match slot.axis {
                Some(axis) => {
                    anyhow::ensure!(
                        caps == slot.old_shape.get(axis).copied().zip(slot.new_shape.get(axis).copied()),
                        "fixed state '{name}' prefix axis does not match the paired capacity; rebuild the plan"
                    );
                    let copy = PrefixCopy::check(slot, value, len, axis)?;
                    anyhow::ensure!(copy.target_bytes == seed.as_bytes().len(),
                        "fixed state '{name}' initializer backing does not match the paired destination geometry; prepare the paired graph");
                    Some(copy)
                }
                None => {
                    anyhow::ensure!(slot.old_shape == slot.new_shape,
                        "fixed carry '{name}' changes geometry; retain the original decoder");
                    None
                }
            };
            Ok((slot, value, seed, prefix))
        }).collect::<anyhow::Result<Vec<_>>>()?;

        let allocator = tensor::host_tensors_for_session(&target.session)?;
        let mut pending = PendingPastMap::new(
            target.semantic_payload_scope.as_ref(),
            slots
                .iter()
                .map(|(slot, _, _, _)| Ok((slot.input.as_str(), slot.new_shape.len(), true))),
        )?;
        for (index, (slot, source, seed, prefix)) in slots.into_iter().enumerate() {
            check_host_fixed_restore_stage(index, &slot.input)?;
            let value = match prefix {
                Some(prefix) => allocator.fill(seed.dtype, seed.shape.clone(), |bytes| {
                    prefix.copy(source.as_bytes(), seed.as_bytes(), bytes)
                })?,
                None => allocator.copy_tensor(source)?,
            };
            pending.insert_owned(&slot.input, value, slot.new_shape.len())?;
        }
        let conditioning = cut
            .conditioning
            .outputs
            .as_ref()
            .map(|outputs| {
                let mut values = PendingHostArray::new(allocator.array(outputs.values().len())?);
                values.as_mut_slice().copy_from_slice(outputs.values());
                let mut offsets = PendingHostArray::new(allocator.array(outputs.offsets().len())?);
                offsets.as_mut_slice().copy_from_slice(outputs.offsets());
                NativeConditioningOutputs::from_parts(
                    target.conditioning_outputs.clone(),
                    values,
                    offsets,
                )
            })
            .transpose()?;
        target.past = pending.finish()?;
        target.last_conditioning = conditioning;
        target.current_len = len;
        Ok(())
    }
}

fn bind(
    model: &onnx_genai_mobius::models::decoder::BuiltModel,
    session: InferenceSession,
    scope: Option<crate::ProcessorAllocationScope>,
) -> anyhow::Result<NativeDecodeSession> {
    let mut decoder = NativeDecodeSession::from_session_with_cuda_options_and_io(
        session,
        NativeDecodeCudaOptions {
            metadata_max_len: Some(model.max_sequence_length),
            ..Default::default()
        },
        Some(&model.decoder),
        scope,
    )?;
    anyhow::ensure!(
        decoder.fixed_attention_context == Some(model.max_sequence_length),
        "paired Host model did not bind its declared fixed capacity {}; rebuild it from the admitted all-visible recipe",
        model.max_sequence_length
    );
    anyhow::ensure!(
        !decoder.has_semantic_node_state()?,
        "fixed-capacity Host growth does not admit semantic node state; retain the ordinary decoder for this graph"
    );
    Ok(decoder)
}

#[cfg(test)]
fn fixture_bind(
    model: &onnx_genai_mobius::models::decoder::BuiltModel,
    weights: &[KeyedWeightFile],
) -> anyhow::Result<NativeDecodeSession> {
    bind(
        model,
        InferenceSession::builder()
            .model_graph_with_keyed_weights(model.graph.clone(), weights.to_vec())
            .device(onnx_runtime_session::DevicePreference::Cpu)
            .option("optimization", "none")
            .build()?,
        None,
    )
}

#[cfg(test)]
#[derive(Clone, Copy)]
enum CapacitySide {
    Source,
    Target,
}

#[cfg(test)]
fn state_fingerprints(
    transfer: &TransferPlan,
    decoder: &NativeDecodeSession,
    cursor: usize,
    side: CapacitySide,
) -> anyhow::Result<Vec<(String, [u8; 32])>> {
    use sha2::{Digest, Sha256};

    anyhow::ensure!(
        decoder.current_len() == cursor && decoder.past.len() == transfer.slots().len(),
        "Qwen4 cursor or state inventory differs from the qualified cut at {cursor}"
    );
    decoder.past.require_host_completion()?;
    let allocator = tensor::host_tensors_for_session(&decoder.session)?;
    let mut fingerprints = Vec::new();
    for slot in transfer.slots() {
        let value = decoder.past.get(&slot.input).with_context(|| {
            format!(
                "Qwen4 cut at {cursor} is missing paired state '{}'",
                slot.input
            )
        })?;
        let shape = match side {
            CapacitySide::Source => &slot.old_shape,
            CapacitySide::Target => &slot.new_shape,
        };
        anyhow::ensure!(
            &value.shape == shape
                && value.layout.is_contiguous(&value.shape)
                && value.device().is_host_accessible(),
            "Qwen4 state '{}' does not have its qualified contiguous geometry at cursor {cursor}",
            slot.input
        );
        let digest = match slot.axis {
            Some(axis) => {
                let prefix =
                    tensor::prefix_slice(&allocator, value, axis, cursor).with_context(|| {
                        format!("read committed prefix of Qwen4 state '{}'", slot.input)
                    })?;
                Sha256::digest(prefix.as_bytes())
            }
            None => Sha256::digest(value.as_bytes()),
        };
        fingerprints.push((slot.input.clone(), digest.into()));
    }
    let features = decoder
        .last_conditioning
        .as_ref()
        .context("Qwen4 cut is missing its declared last hidden output")?;
    anyhow::ensure!(
        features.names().as_ref() == decoder.conditioning_outputs.as_ref()
            && !features.names().is_empty(),
        "Qwen4 cut hidden output inventory differs from the paired graph contract"
    );
    for name in features.names().iter() {
        let mut digest = Sha256::new();
        let values = features
            .get(name)
            .with_context(|| format!("Qwen4 cut missing hidden row '{name}'"))?;
        for value in values {
            digest.update(value.to_bits().to_le_bytes());
        }
        fingerprints.push((name.clone(), digest.finalize().into()));
    }
    Ok(fingerprints)
}

#[test]
#[ignore = "opt-in original 35B checkpoint; set NXRT_REAL_QWEN4_GGUF and NXRT_REAL_QWEN4_HOST_BYTES"]
fn real_qwen4_fixed_capacity_import_8_to_16() -> anyhow::Result<()> {
    qualify_real_qwen4(AttentionProfile::Fixed)
}

#[test]
#[ignore = "opt-in original checkpoint arithmetic control; requires the same model and Host allowance"]
fn real_qwen4_fixed_capacity_import_8_to_16_qk_control() -> anyhow::Result<()> {
    qualify_real_qwen4(AttentionProfile::ScalarControl)
}

#[test]
#[ignore = "opt-in original checkpoint logical-prefix qualification; requires the same model and Host allowance"]
fn real_qwen4_fixed_capacity_import_8_to_16_logical_prefix() -> anyhow::Result<()> {
    qualify_real_qwen4(AttentionProfile::LogicalPrefix)
}

#[cfg(test)]
enum AttentionProfile {
    Fixed,
    ScalarControl,
    LogicalPrefix,
}

#[cfg(test)]
fn qualify_real_qwen4(profile: AttentionProfile) -> anyhow::Result<()> {
    use crate::{Engine, EngineConfig, EngineDecodeBackend, ImportedKvStorage, NativeDecodeDevice};
    use onnx_genai_mobius::gguf::BuildOptions;

    let path = std::env::var_os("NXRT_REAL_QWEN4_GGUF")
        .context("set NXRT_REAL_QWEN4_GGUF to the pinned Qwen4 GGUF directory")?;
    let bytes = std::env::var("NXRT_REAL_QWEN4_HOST_BYTES")
        .context("set NXRT_REAL_QWEN4_HOST_BYTES to the explicit Host admission allowance")?
        .parse()
        .context("NXRT_REAL_QWEN4_HOST_BYTES must be an integer byte allowance")?;
    let mut config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        context_limit: NonZeroUsize::new(16),
        ..Default::default()
    };
    // The normal CPU prepare path admits the original mappings with a growing cache.
    // Both executors under test are built below with the same fixed F16 profile.
    config.gguf_import.kv_storage = ImportedKvStorage::Float32;
    config.limits.host_ram_limit = crate::ResourceLimit::Bytes(bytes);
    let pins: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../docs/validation/2026-12-05-qwen4-full-native/validation.json"
    ))?;
    let expected = pins["source_files"]
        .as_array()
        .context("missing pinned Qwen4 shard inventory")?;
    let selection = crate::GgufSourceSelection::exact(
        expected
            .iter()
            .map(|entry| {
                let name = entry["name"]
                    .as_str()
                    .context("missing pinned Qwen4 shard name")?;
                Ok(Path::new(&path).join(name))
            })
            .collect::<anyhow::Result<Vec<_>>>()?,
    )?;
    eprintln!("admit pinned Qwen4 split GGUF; Host allowance {bytes} bytes");
    let prepared = Engine::prepare_gguf_source(
        &selection,
        &config,
        None,
        crate::ModelLoadControl::uncancelled(),
    )
    .context("prepare original Qwen4 GGUF with explicit Native CPU Host admission")?;
    let sources = prepared.admitted_gguf_sources_for_test()?;
    anyhow::ensure!(
        sources.len() == expected.len()
            && sources.iter().all(|source| {
                let digest = source.digest().map(|byte| format!("{byte:02x}")).join("");
                expected
                    .iter()
                    .any(|entry| entry["sha256"].as_str() == Some(digest.as_str()))
            }),
        "Qwen4 source bytes differ from the documented pinned checkpoint; provide all three original shards"
    );
    let pair = CapacityPair::build_sources(
        sources,
        BuildOptions {
            context_limit: None,
            cache_dtype: DataType::Float16,
            sequence_source: SequenceInputKind::TokenIds,
            max_layers: config.onnx_load_limits.expanded_nodes.get(),
            max_tensors: config.gguf_import.max_fact_values.get(),
            max_nodes: config.onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: config.gguf_import.graph_bytes.get(),
        },
        8,
        16,
    )
    .map_err(anyhow::Error::msg)
    .context("qualify the emitted fixed all-visible Qwen4 graphs")?;
    let production = matches!(profile, AttentionProfile::LogicalPrefix);
    let pair = match profile {
        AttentionProfile::Fixed => pair,
        // CPU Attention's optional QK output selects the scalar reference
        // arithmetic without changing the mask, positions, or prefill shape.
        AttentionProfile::ScalarControl => pair.with_qk_observers().map_err(anyhow::Error::msg)?,
        AttentionProfile::LogicalPrefix => {
            pair.with_logical_prefix().map_err(anyhow::Error::msg)?
        }
    };

    eprintln!("prepare the two qualified Native CPU fixed-capacity executors");
    let mut owner = if production {
        prepared.open_fixed_capacity_host_decoder(
            NonZeroUsize::new(8).unwrap(),
            NonZeroUsize::new(16).unwrap(),
        )?
    } else {
        let (plan, active, target) = PairedImport::prepare(&pair, fixture_bind)?;
        FixedCapacityHostDecoder {
            active,
            pending: Some((plan, target)),
        }
    };
    drop(prepared);
    let transfer = owner.pending.as_ref().unwrap().0.transfer.clone();
    let history = [100, 200, 300, 400, 248044, 500, 600, 700];
    let suffix = [800, 900];
    let prefix_rows = owner
        .decode(&history)
        .context("materialize all eight source positions")?;
    assert_eq!(prefix_rows.len(), history.len());
    let prefills = prefix_rows
        .iter()
        .map(|row| {
            assert_eq!(row.len(), 248_320);
            row.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    drop(prefix_rows);
    assert_eq!(owner.pending.as_ref().unwrap().1.current_len(), 0);
    let source_cut = state_fingerprints(
        &transfer,
        &owner.active,
        history.len(),
        CapacitySide::Source,
    )?;
    let old = owner.active.capture_host_past_checkpoint().unwrap();
    if production {
        let _fail = fail_host_fixed_restore_at(1);
        assert!(format!("{:#}", owner.grow().unwrap_err()).contains("failure at slot 1"));
        assert_eq!(owner.capacity(), 8);
        assert_eq!(owner.current_len(), 8);
        assert_eq!(
            source_cut,
            state_fingerprints(&transfer, &owner.active, 8, CapacitySide::Source)?
        );
        eprintln!(
            "Qwen4 failed activation preserved the original executor, cursor and all source hashes"
        );
    }
    owner
        .grow()
        .context("import committed Qwen4 Host buffers without a destination forward")?;
    assert_eq!(owner.capacity(), 16);
    assert_eq!(owner.current_len(), 8);
    assert!(
        owner
            .active
            .restore_host_past_checkpoint(old)
            .unwrap_err()
            .to_string()
            .contains("another executor")
    );
    eprintln!("Qwen4 replacement refused the original owner's checkpoint");
    let imported_cut = state_fingerprints(
        &transfer,
        &owner.active,
        history.len(),
        CapacitySide::Target,
    )?;
    assert_eq!(
        source_cut, imported_cut,
        "staging changed the source's committed semantic state"
    );
    eprintln!(
        "Qwen4 staging preserved all {} source state hashes at cursor 8",
        source_cut.len()
    );

    let continuation = |decoder: &mut NativeDecodeSession| -> anyhow::Result<Vec<Vec<u32>>> {
        suffix
            .into_iter()
            .enumerate()
            .map(|(index, token)| {
                let pos = history.len() + index;
                let logits = decoder
                    .decode(&[token], pos)
                    .with_context(|| format!("decode full logits at position {pos}"))?;
                assert_eq!(decoder.current_len(), pos + 1);
                assert_eq!(logits.len(), 1);
                assert_eq!(logits[0].len(), 248_320);
                Ok(logits[0].iter().map(|value| value.to_bits()).collect())
            })
            .collect()
    };
    eprintln!("run positions 8 and 9 on the migrated destination");
    let actual = continuation(&mut owner.active)?;
    assert_eq!(owner.current_len(), 10);
    drop(owner);

    eprintln!("build fresh 16-slot oracle, replay its prefix, and compare every logit");
    let mut oracle = pair
        .oracle(|model, session| bind(model, session, None).map_err(|error| format!("{error:#}")))
        .map_err(anyhow::Error::msg)?;
    assert_eq!(oracle.current_len(), 0);
    let prefix_rows = oracle
        .decode(&history, 0)
        .context("materialize the clean oracle history")?;
    assert_eq!(prefix_rows.len(), history.len());
    assert_eq!(oracle.current_len(), 8);
    let mut prefill_mismatches = 0;
    for (pos, (actual, expected)) in prefills.iter().zip(prefix_rows.iter()).enumerate() {
        assert_eq!(actual.len(), expected.len());
        let count = actual
            .iter()
            .zip(expected)
            .filter(|(a, b)| **a != b.to_bits())
            .count();
        prefill_mismatches += count;
        eprintln!(
            "Qwen4 prefill position {pos}: {count}/{} logits differ bitwise",
            actual.len()
        );
    }
    drop(prefix_rows);
    let oracle_cut = state_fingerprints(&transfer, &oracle, history.len(), CapacitySide::Target)?;
    assert_eq!(imported_cut.len(), oracle_cut.len());
    let mut state_mismatches = 0;
    for ((name, got), (want_name, want)) in imported_cut.iter().zip(&oracle_cut) {
        assert_eq!(name, want_name);
        if got != want {
            if state_mismatches == 0 {
                eprintln!(
                    "first differing Qwen4 state '{name}' at cursor 8: migrated {got:02x?}, oracle {want:02x?}"
                );
            }
            state_mismatches += 1;
        }
    }
    eprintln!(
        "Qwen4 committed state at cursor 8: {state_mismatches}/{} hashes differ from the oracle",
        imported_cut.len()
    );
    let expected = continuation(&mut oracle)?;
    let mut logit_mismatches = 0;
    for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
        let (count, max_abs) =
            got.iter()
                .zip(want)
                .fold((0, 0.0_f32), |(count, max_abs), (&a, &b)| {
                    (
                        count + usize::from(a != b),
                        max_abs.max((f32::from_bits(a) - f32::from_bits(b)).abs()),
                    )
                });
        eprintln!(
            "Qwen4 position {}: {count}/{} logits differ bitwise, maximum absolute difference {max_abs}",
            history.len() + index,
            got.len()
        );
        logit_mismatches += count;
    }
    assert_eq!(oracle.current_len(), 10);
    anyhow::ensure!(
        state_mismatches == 0 && logit_mismatches == 0 && prefill_mismatches == 0,
        "Qwen4 8->16 is not exact against the larger replay oracle: {state_mismatches} state hashes, {prefill_mismatches} prefill logits, and {logit_mismatches} continuation logits differ; this pair is not qualified for live migration"
    );
    eprintln!(
        "Qwen4 8->16: {} exact state hashes at cursor 8; 248320 bitwise-equal logits at each of positions 8 and 9; final cursor 10",
        imported_cut.len()
    );
    Ok(())
}

#[test]
fn qk_control_preserves_the_paired_fixture_prefill() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let weights = producer::open_fixture(dir.path());
    let pair = CapacityPair::build(&weights, 8, 16)
        .and_then(CapacityPair::with_qk_observers)
        .map_err(anyhow::Error::msg)?;
    let (plan, mut source, mut target) = PairedImport::prepare(&pair, fixture_bind)?;
    let history = [0, 1, 3, 2, 4, 5, 6, 1];
    assert_eq!(source.decode(&history, 0)?.len(), history.len());
    assert_eq!(target.decode(&history, 0)?.len(), history.len());
    assert_eq!(
        state_fingerprints(&plan.transfer, &source, history.len(), CapacitySide::Source)?,
        state_fingerprints(&plan.transfer, &target, history.len(), CapacitySide::Target)?
    );
    Ok(())
}

#[test]
fn fixed_capacity_import_preserves_committed_cut_and_continues_without_replay() -> anyhow::Result<()>
{
    exercise_synthetic_import(false)
}

#[test]
fn logical_attention_prefix_matches_prefill_and_continuation_across_capacity() -> anyhow::Result<()>
{
    exercise_synthetic_import(true)
}

#[cfg(test)]
fn exercise_synthetic_import(logical_prefix: bool) -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let weights = producer::open_fixture(dir.path());
    let pair = CapacityPair::build(&weights, 8, 16).map_err(anyhow::Error::msg)?;
    let pair = if logical_prefix {
        pair.with_logical_prefix().map_err(anyhow::Error::msg)?
    } else {
        pair
    };
    let (plan, mut source, mut target) = PairedImport::prepare(&pair, fixture_bind)?;
    let mut oracle = pair
        .oracle(|model, session| bind(model, session, None).map_err(|error| format!("{error:#}")))
        .map_err(anyhow::Error::msg)?;
    let scope = target.fixture_state_scope(3)?;
    let memory = scope.memory_governor();
    target.bind_semantic_payload_scope(scope.clone())?;
    let before = memory.available(onnx_runtime_memory_api::Tier::Host);
    let history = [0, 1, 3, 2, 4, 5, 6, 1];
    let bits = |logits: LogitsBatch| {
        logits
            .iter()
            .flatten()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    let chunk = if logical_prefix { 3 } else { 1 };
    for (i, tokens) in history.chunks(chunk).enumerate() {
        let pos = i * chunk;
        assert_eq!(
            bits(source.decode(tokens, pos)?),
            bits(oracle.decode(tokens, pos)?)
        );
    }
    let cut = FixedCut::capture(&source)?;
    let other_cut = FixedCut::capture(&oracle)?;
    let state_bytes = |decoder: &NativeDecodeSession| {
        decoder
            .past
            .iter()
            .map(|(name, value)| (name.clone(), value.as_bytes().to_vec()))
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let source_bytes = state_bytes(&source);
    let target_seed = state_bytes(&target);
    let version = source
        .past
        .version()
        .context("missing materialized source state")?;
    let mut stale_cut = FixedCut::capture(&source)?;
    stale_cut.graph.len -= 1;
    {
        let _fail = fail_host_fixed_restore_at(0);
        assert!(
            plan.stage(&source, &cut, &mut oracle)
                .unwrap_err()
                .to_string()
                .contains("different source or destination")
        );
        assert!(
            plan.stage(&source, &other_cut, &mut target)
                .unwrap_err()
                .to_string()
                .contains("different source owner")
        );
        assert!(
            plan.stage(&source, &stale_cut, &mut target)
                .unwrap_err()
                .to_string()
                .contains("current committed cut")
        );
    }
    {
        let _fail = fail_host_fixed_restore_at(1);
        let error = plan.stage(&source, &cut, &mut target).unwrap_err();
        assert!(error.to_string().contains("failure at slot 1"), "{error:#}");
    }
    {
        let _pressure =
            scope.reserve_external(before, crate::ProcessorAllocationRole::SemanticState)?;
        let error = plan.stage(&source, &cut, &mut target).unwrap_err();
        assert!(
            format!("{error:#}").contains("admit the complete Native past map"),
            "{error:#}"
        );
        assert_eq!(memory.available(onnx_runtime_memory_api::Tier::Host), 0);
    }
    assert!(version.matches(&source.past));
    assert_eq!(state_bytes(&source), source_bytes);
    assert_eq!(source.current_len(), 8);
    assert!(plan.initial_target.matches(&target.past));
    assert_eq!(state_bytes(&target), target_seed);
    assert!(target.last_conditioning.is_none());
    assert_eq!(target.current_len(), 0);
    assert_eq!(
        memory.available(onnx_runtime_memory_api::Tier::Host),
        before
    );

    plan.stage(&source, &cut, &mut target)?;
    assert!(version.matches(&source.past));
    assert_eq!(source.current_len(), 8);
    assert_eq!(target.current_len(), 8);
    assert_eq!(target.past.len(), oracle.past.len());
    for (name, value) in &target.past {
        assert_eq!(value.as_bytes(), oracle.past[name].as_bytes(), "{name}");
    }
    assert_eq!(target.last_conditioning, oracle.last_conditioning);
    for (i, tokens) in [5, 6]
        .chunks(if logical_prefix { 2 } else { 1 })
        .enumerate()
    {
        let pos = 8 + i;
        assert_eq!(
            bits(target.decode(tokens, pos)?),
            bits(oracle.decode(tokens, pos)?),
            "position {pos}"
        );
    }
    assert_eq!(state_bytes(&source), source_bytes);
    Ok(())
}

#[test]
fn fixed_capacity_producer_qualification() {
    let dir = tempfile::tempdir().unwrap();
    producer::check_profile_and_geometry(dir.path());
}

#[test]
fn fixed_capacity_initial_state_refuses_unfunded_descriptors() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let source = producer::open_fixture(dir.path());
    let pair = CapacityPair::build(&source, 8, 16)
        .and_then(CapacityPair::with_logical_prefix)
        .map_err(anyhow::Error::msg)?;
    let scope = crate::ProcessorAllocationScope::standalone(0);
    let error = pair
        .oracle(|model, session| {
            bind(model, session, Some(scope.clone())).map_err(|error| format!("{error:#}"))
        })
        .err()
        .context("fixed-capacity decoder installed initial state with no descriptor budget")?;
    assert!(
        error.contains("admit the complete Native past map"),
        "{error}"
    );
    Ok(())
}

#[test]
fn exclusive_growth_keeps_other_owners_and_rejects_the_old_checkpoint() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = producer::write_fixture(dir.path());
    let prepare = |context| {
        let config = crate::EngineConfig {
            decode_backend: crate::EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            context_limit: NonZeroUsize::new(context),
            ..Default::default()
        };
        crate::Engine::prepare_model_source(
            &path,
            &config,
            None,
            crate::ModelLoadControl::uncancelled(),
        )
    };
    let initial = NonZeroUsize::new(8).unwrap();
    let larger = NonZeroUsize::new(16).unwrap();
    let narrow = prepare(8)?;
    let error = narrow
        .open_fixed_capacity_host_decoder(initial, larger)
        .err()
        .context("8-slot admission incorrectly allowed growth to 16 slots")?
        .to_string();
    assert!(
        error.contains("8 -> 16 exceeds the prepared context ceiling 8"),
        "{error}"
    );
    assert!(
        error.contains("prepare the model with a context limit of at least 16"),
        "{error}"
    );
    drop(narrow);

    let prepared = prepare(16)?;
    let mut active = prepared.open_fixed_capacity_host_decoder(initial, larger)?;
    let mut other = prepared.open_fixed_capacity_host_decoder(initial, larger)?;
    assert!(active.active.past.descriptor_bytes()? > 0);
    assert!(active.pending.as_ref().unwrap().1.past.descriptor_bytes()? > 0);
    let history = [0, 1, 3, 2, 4, 5, 6, 1];
    active.decode(&history)?;
    other.decode(&history[..6])?;
    let previous = active.active.capture_host_past_checkpoint().unwrap();
    let other_cut = other.active.capture_host_past_checkpoint().unwrap();
    {
        let _fail = fail_host_fixed_restore_at(1);
        assert!(format!("{:#}", active.grow().unwrap_err()).contains("failure at slot 1"));
    }
    assert_eq!((active.capacity(), active.current_len()), (8, 8));
    let unchanged = active.active.capture_host_past_checkpoint().unwrap();
    active.active.restore_host_past_checkpoint(unchanged)?;
    active.grow()?;
    assert_eq!((active.capacity(), active.current_len()), (16, 8));
    assert!(
        active
            .active
            .restore_host_past_checkpoint(previous)
            .unwrap_err()
            .to_string()
            .contains("another executor")
    );
    assert!(
        active
            .grow()
            .unwrap_err()
            .to_string()
            .contains("no unused growth transition")
    );
    assert_eq!((other.capacity(), other.current_len()), (8, 6));
    other.active.restore_host_past_checkpoint(other_cut)?;
    assert_eq!(other.decode(&history[6..])?.len(), 2);
    assert_eq!(active.decode(&[2])?.len(), 1);
    Ok(())
}
