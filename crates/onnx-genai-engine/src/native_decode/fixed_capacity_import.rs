use super::*;
use crate::generation_payload::TokenIds;
use onnx_genai_metadata::StateUpdate;
use onnx_runtime_session::PendingHostArray;

#[path = "../../../onnx-genai-mobius/tests/support/fixed_capacity_pair.rs"]
mod producer;
use producer::{CapacityPair, Transfer, TransferPlan};

struct PairedImport {
    source: Arc<()>,
    target: Arc<()>,
    initial_target: past_state::NativePastVersion,
    transfer: TransferPlan,
}

struct FixedCut {
    history: TokenIds,
    graph: NativeHostPastCheckpoint,
    conditioning: NativeConditioningCheckpoint,
}

impl FixedCut {
    fn capture(decoder: &NativeDecodeSession, history: TokenIds) -> anyhow::Result<Self> {
        anyhow::ensure!(
            history.len() == decoder.current_len,
            "fixed state capture needs exactly the materialized token history; omit any pending sampled token"
        );
        Ok(Self {
            history,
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
    ) -> anyhow::Result<(Self, NativeDecodeSession, NativeDecodeSession)> {
        let (transfer, source, target) = pair.prepare(bind).map_err(anyhow::Error::msg)?;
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
        source: &mut NativeDecodeSession,
        cut: &FixedCut,
        target: &mut NativeDecodeSession,
        history: &[TokenId],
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
        let past = &cut.graph.past;
        anyhow::ensure!(
            cut.history.as_slice() == history
                && len == history.len()
                && source.current_len == len
                && past
                    .version()
                    .is_some_and(|version| version.matches(&source.past)),
            "fixed state transfer requires the current materialized token history without a pending token; recapture the committed source prefix"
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
        for decoder in [&mut *source, &mut *target] {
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
                    && decoder.conditioning_identity.is_none()
                    && !decoder.has_semantic_node_state()?,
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
) -> Result<NativeDecodeSession, String> {
    NativeDecodeSession::from_session_with_cuda_options_and_io(
        session,
        NativeDecodeCudaOptions {
            metadata_max_len: Some(model.max_sequence_length),
            ..Default::default()
        },
        Some(&model.decoder),
        None,
    )
    .map_err(|error| format!("{error:#}"))
}

#[test]
#[ignore = "opt-in original 35B checkpoint; set NXRT_REAL_QWEN4_GGUF and NXRT_REAL_QWEN4_HOST_BYTES"]
fn real_qwen4_fixed_capacity_import_8_to_16() -> anyhow::Result<()> {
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
        context_limit: NonZeroUsize::new(8),
        ..Default::default()
    };
    config.gguf_import.kv_storage = ImportedKvStorage::Float16;
    config.limits.host_ram_limit = crate::ResourceLimit::Bytes(bytes);
    eprintln!("admit pinned Qwen4 split GGUF; Host allowance {bytes} bytes");
    let prepared = Engine::prepare_model_source(
        Path::new(&path),
        &config,
        None,
        crate::ModelLoadControl::uncancelled(),
    )
    .context("prepare original Qwen4 GGUF with explicit Native CPU Host admission")?;
    let sources = prepared.admitted_gguf_sources_for_test()?;
    let pins: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../docs/validation/2026-12-05-qwen4-full-native/validation.json"
    ))?;
    let expected = pins["source_files"]
        .as_array()
        .context("missing pinned Qwen4 shard inventory")?;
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
    drop(prepared);

    eprintln!("prepare the two qualified Native CPU fixed-capacity executors");
    let (plan, mut source, mut target) = PairedImport::prepare(&pair)?;
    let history = [100, 200, 300, 400, 248044, 500, 600, 700];
    let suffix = [800, 900];
    let prefix_rows = source
        .decode(&history, 0)
        .context("materialize all eight source positions")?;
    assert_eq!(prefix_rows.len(), history.len());
    drop(prefix_rows);
    assert_eq!(target.current_len(), 0);
    let cut = FixedCut::capture(
        &source,
        TokenIds::copy_from(
            crate::ProcessorAllocationScope::standalone(64),
            &history,
            crate::ProcessorAllocationRole::History,
        )?,
    )?;
    plan.stage(&mut source, &cut, &mut target, &history)
        .context("import committed Qwen4 Host buffers without a destination forward")?;
    assert_eq!(source.current_len(), 8);
    assert_eq!(target.current_len(), 8);
    drop(cut);
    drop(source);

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
    let actual = continuation(&mut target)?;
    assert_eq!(target.current_len(), 10);
    drop(target);

    eprintln!("build fresh 16-slot oracle, replay its prefix, and compare every logit");
    let mut oracle = pair.oracle(bind).map_err(anyhow::Error::msg)?;
    assert_eq!(oracle.current_len(), 0);
    let prefix_rows = oracle
        .decode(&history, 0)
        .context("materialize the clean oracle history")?;
    assert_eq!(prefix_rows.len(), history.len());
    assert_eq!(oracle.current_len(), 8);
    drop(prefix_rows);
    let expected = continuation(&mut oracle)?;
    for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
        if let Some((token, (a, b))) = got.iter().zip(want).enumerate().find(|(_, (a, b))| a != b) {
            bail!(
                "Qwen4 migration changed logit {token} at position {}: {:08x} vs {:08x}",
                history.len() + index,
                a,
                b
            );
        }
    }
    assert_eq!(oracle.current_len(), 10);
    eprintln!(
        "Qwen4 8->16: 248320 bitwise-equal logits at each of positions 8 and 9; final cursor 10"
    );
    Ok(())
}
#[test]
fn fixed_capacity_import_preserves_committed_cut_and_continues_without_replay() -> anyhow::Result<()>
{
    let dir = tempfile::tempdir()?;
    let weights = producer::open_fixture(dir.path());
    let pair = CapacityPair::build(&weights, 8, 16).map_err(anyhow::Error::msg)?;
    let (plan, mut source, mut target) = PairedImport::prepare(&pair)?;
    let mut oracle = pair.oracle(bind).map_err(anyhow::Error::msg)?;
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
    for (pos, token) in history.iter().enumerate() {
        assert_eq!(
            bits(source.decode(&[*token], pos)?),
            bits(oracle.decode(&[*token], pos)?)
        );
    }
    let tokens = || {
        TokenIds::copy_from(
            crate::ProcessorAllocationScope::standalone(64),
            &history,
            crate::ProcessorAllocationRole::History,
        )
    };
    let cut = FixedCut::capture(&source, tokens()?)?;
    let other_cut = FixedCut::capture(&oracle, tokens()?)?;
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
    let mut wrong = history;
    wrong[7] = 0;
    {
        let _fail = fail_host_fixed_restore_at(0);
        assert!(
            plan.stage(&mut source, &cut, &mut oracle, &history)
                .unwrap_err()
                .to_string()
                .contains("different source or destination")
        );
        assert!(
            plan.stage(&mut source, &other_cut, &mut target, &history)
                .unwrap_err()
                .to_string()
                .contains("different source owner")
        );
        assert!(
            plan.stage(&mut source, &cut, &mut target, &wrong)
                .unwrap_err()
                .to_string()
                .contains("current materialized token history")
        );
    }
    {
        let _fail = fail_host_fixed_restore_at(1);
        let error = plan
            .stage(&mut source, &cut, &mut target, &history)
            .unwrap_err();
        assert!(error.to_string().contains("failure at slot 1"), "{error:#}");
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

    plan.stage(&mut source, &cut, &mut target, &history)?;
    assert!(version.matches(&source.past));
    assert_eq!(source.current_len(), 8);
    assert_eq!(target.current_len(), 8);
    assert_eq!(target.past.len(), oracle.past.len());
    for (name, value) in &target.past {
        assert_eq!(value.as_bytes(), oracle.past[name].as_bytes(), "{name}");
    }
    assert_eq!(target.last_conditioning, oracle.last_conditioning);
    for (pos, token) in [(8, 5), (9, 6)] {
        assert_eq!(
            bits(target.decode(&[token], pos)?),
            bits(oracle.decode(&[token], pos)?),
            "position {pos}"
        );
    }
    assert_eq!(state_bytes(&source), source_bytes);
    Ok(())
}
