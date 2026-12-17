//! Snapshot-only descriptors: CPU entries, semantic schemas and capsule header.
//! Persistent past maps/tensors carry independent owners in `past_state`.
use super::*;
use crate::{ProcessorAllocationRole, ProcessorExternalAdmission};
use std::mem::size_of;

pub(super) struct PendingDescriptors {
    admission: ProcessorExternalAdmission,
}
fn add(a: usize, b: usize) -> anyhow::Result<usize> {
    a.checked_add(b)
        .context("Native snapshot descriptor size overflows; reduce retained state")
}
fn times(a: usize, b: usize) -> anyhow::Result<usize> {
    a.checked_mul(b)
        .context("Native snapshot descriptor capacity overflows; reduce retained state")
}
fn owner_bytes() -> anyhow::Result<usize> {
    add(
        size_of::<NativePastSnapshot>(),
        add(
            size_of::<ProcessorExternalAdmission>(),
            2 * size_of::<usize>(),
        )?,
    )
}
fn cpu_metadata(cpu: &cpu::DecodeCpuKvState) -> anyhow::Result<usize> {
    let mut bytes = 0;
    for (pair, shape, _) in cpu.state_layout() {
        bytes = add(bytes, size_of::<cpu::CpuKvSnapshotEntry>())?;
        bytes = add(bytes, add(pair.0.len(), pair.1.len())?)?;
        bytes = add(bytes, times(shape.len(), size_of::<usize>())?)?;
        // Nonempty contiguous row backing uses OwnedHostArray's one-element
        // byte-shape Vec. Empty snapshots shrink this conservative allowance.
        bytes = add(bytes, size_of::<usize>())?;
    }
    Ok(bytes)
}
fn retained_cpu_metadata(cpu: &cpu::CpuKvSnapshot) -> anyhow::Result<usize> {
    let mut bytes = times(cpu.entries.capacity(), size_of::<cpu::CpuKvSnapshotEntry>())?;
    for entry in &cpu.entries {
        bytes = add(
            bytes,
            add(entry.pair.0.capacity(), entry.pair.1.capacity())?,
        )?;
        bytes = add(bytes, times(entry.shape.capacity(), size_of::<usize>())?)?;
        bytes = add(bytes, entry.rows.descriptor_bytes())?;
    }
    Ok(bytes)
}
impl NativeDecodeSession {
    fn snapshot_descriptor_bound(&mut self, initial: bool) -> anyhow::Result<usize> {
        let nodes = if initial {
            node_state::initial_capture_inventory(&self.session)?
        } else {
            node_state::capture_inventory(&mut self.session)?
        };
        let mut bytes = owner_bytes()?;
        if let Some(cpu) = &self.cpu_kv {
            bytes = add(bytes, cpu_metadata(cpu)?)?;
        }
        bytes = add(bytes, usize::try_from(nodes.descriptor_bytes()?)?)?;
        bytes = add(bytes, times(nodes.count, size_of::<usize>())?)?;
        Ok(bytes)
    }

    /// These low-level fixtures exercise snapshot semantics, not a pressure
    /// limit. Derive their finite allowance from the actual declared inventory
    /// and an explicit upper bound on concurrently retained/staged copies.
    #[cfg(test)]
    pub(super) fn fixture_state_scope(
        &mut self,
        concurrent_copies: usize,
    ) -> anyhow::Result<crate::ProcessorAllocationScope> {
        anyhow::ensure!(
            concurrent_copies > 0,
            "fixture retained-copy bound must be positive"
        );
        let snapshot = u64::try_from(self.snapshot_descriptor_bound(true)?)?;
        let past = PendingPastMap::inventory_bytes(self.present_to_past.values().map(|name| {
            let input = self
                .session
                .inputs()
                .iter()
                .find(|input| &input.name == name)
                .with_context(|| format!("fixture Native state input '{name}' is missing"))?;
            Ok((name.as_str(), input.shape.len(), true))
        }))?;
        let semantic = self.initial_node_state_payload_bytes()?;
        let bytes = snapshot
            .checked_add(past)
            .and_then(|bytes| bytes.checked_add(semantic))
            .and_then(|bytes| bytes.checked_mul(u64::try_from(concurrent_copies).ok()?))
            .context("fixture retained-state inventory overflows; reduce concurrent copies")?;
        Ok(crate::ProcessorAllocationScope::standalone(bytes))
    }

    pub(super) fn admit_snapshot_descriptors(
        &mut self,
        initial: bool,
    ) -> anyhow::Result<PendingDescriptors> {
        let scope = self.semantic_payload_scope()?.clone();
        let bytes = self.snapshot_descriptor_bound(initial)?;
        let admission = scope.reserve_external(u64::try_from(bytes)?, ProcessorAllocationRole::SemanticState)
            .context("admit Native snapshot-only CPU/node/header descriptors before copying; release Host/process headroom")?;
        Ok(PendingDescriptors { admission })
    }
}
impl PendingDescriptors {
    pub(super) fn audit_parts(
        &mut self,
        nodes: &[node_state::NativeNodeState],
        node_capacity: usize,
        cpu: Option<&cpu::CpuKvSnapshot>,
    ) -> anyhow::Result<()> {
        let mut bytes = add(
            owner_bytes()?,
            times(node_capacity, size_of::<node_state::NativeNodeState>())?,
        )?;
        for node in nodes {
            bytes = add(bytes, usize::try_from(node.descriptor_bytes()?)?)?;
            bytes = add(bytes, size_of::<usize>())?;
        }
        if let Some(cpu) = cpu {
            bytes = add(bytes, retained_cpu_metadata(cpu)?)?;
        }
        let bytes = u64::try_from(bytes)?;
        anyhow::ensure!(
            bytes <= self.admission.bytes(),
            "Native snapshot-only descriptors need {bytes} bytes beyond pre-admitted {}; use exact-capacity storage",
            self.admission.bytes()
        );
        self.admission.shrink_to(bytes);
        Ok(())
    }
    pub(super) fn into_owner(self) -> Arc<ProcessorExternalAdmission> {
        Arc::new(self.admission)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Engine, EngineConfig, EngineDecodeBackend, NativeDecodeDevice, NativeStateFilePolicy,
    };
    use onnx_runtime_memory_api::Tier;

    fn engine(fixture: &str) -> anyhow::Result<Engine> {
        Engine::from_dir(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures")
                .join(fixture),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                native_state_files: NativeStateFilePolicy::Required,
                ..Default::default()
            },
        )
    }

    fn owner(snapshot: &NativePastSnapshot) -> &Arc<ProcessorExternalAdmission> {
        match &snapshot.snapshot_descriptors {
            NativeSnapshotDescriptors::Intrinsic(owner) => owner,
            NativeSnapshotDescriptors::Imported { .. } => {
                panic!("capture fixture must own fresh intrinsic descriptors")
            }
        }
    }

    #[test]
    fn intrinsic_snapshot_descriptors_charge_empty_pure_semantic_state_and_outlive_executor()
    -> anyhow::Result<()> {
        let mut engine = engine("tiny-native-random-state")?;
        let manager = engine.governor().process_memory_manager();
        let before = manager.process_used(Tier::Host);
        let native = engine
            .native_session
            .as_mut()
            .context("Native fixture decoder")?;
        assert_eq!(
            native.snapshot_reservation_bytes()?,
            0,
            "pure semantic fixture has no legacy nonsemantic payload quota"
        );
        let saved = native.empty_past_snapshot()?;
        assert!(saved.past.is_empty());
        assert!(
            !saved.node_states.is_empty(),
            "fixture must retain real semantic codecs"
        );
        let descriptors = Arc::downgrade(owner(&saved));
        assert!(owner(&saved).bytes() > 0);
        assert!(
            manager.process_used(Tier::Host) > before,
            "zero legacy payload quota must still admit actual new descriptor backing"
        );
        drop(engine);
        assert!(descriptors.upgrade().is_some());
        assert!(manager.process_used(Tier::Host) > 0);
        drop(saved);
        assert!(descriptors.upgrade().is_none());
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }

    #[test]
    fn intrinsic_snapshot_descriptors_pressure_refuses_before_copy_and_retries_without_state_change()
    -> anyhow::Result<()> {
        let mut engine = engine("tiny-native-random-state")?;
        let manager = engine.governor().process_memory_manager();
        let native = engine
            .native_session
            .as_mut()
            .context("Native fixture decoder")?;
        let control = native.snapshot_past()?;
        let before = manager.process_used(Tier::Host);
        let limit = manager.process_limit(Tier::Host);
        manager.set_process_limit(Tier::Host, before)?;
        let rejected = native.snapshot_past();
        manager.set_process_limit(Tier::Host, limit)?;
        let error = match rejected {
            Ok(_) => anyhow::bail!("descriptor pressure must reject before copying"),
            Err(error) => error,
        };
        assert!(format!("{error:#}").contains("descriptors"), "{error:#}");
        assert_eq!(manager.process_used(Tier::Host), before);
        let retried = native.snapshot_past()?;
        assert_eq!(retried.len, control.len);
        assert_eq!(retried.node_states.len(), control.node_states.len());
        for (actual, expected) in retried.node_states.iter().zip(&control.node_states) {
            assert_eq!(
                actual.payload(),
                expected.payload(),
                "refused capture must not progress or reset kernel state"
            );
        }
        assert!(
            !Arc::ptr_eq(owner(&retried), owner(&control)),
            "fresh metadata copies cannot share their source's grant"
        );
        Ok(())
    }

    #[test]
    fn intrinsic_snapshot_descriptors_borrowed_restore_copies_and_owned_restore_transfers()
    -> anyhow::Result<()> {
        let mut engine = engine("tiny-native-engine")?;
        let native = engine
            .native_session
            .as_mut()
            .context("Native fixture decoder")?;
        native.decode(&[0], 0)?;
        anyhow::ensure!(
            !native.past.is_empty(),
            "ownership fixture must materialize real host past tensors"
        );
        let saved = native.snapshot_past()?;
        let header = Arc::downgrade(owner(&saved));
        let name = saved
            .past
            .keys()
            .next()
            .context("captured real KV tensor")?
            .clone();
        let saved_tensor = Arc::downgrade(&saved.past[&name]);
        native.restore_past_snapshot(&saved)?;
        assert!(
            !Arc::ptr_eq(&native.past[&name], &saved.past[&name]),
            "borrowed restore allocates and independently funds a real tensor copy"
        );
        let borrowed_tensor = Arc::downgrade(&native.past[&name]);
        native.restore_owned_past_snapshot(saved)?;
        assert!(
            saved_tensor.ptr_eq(&Arc::downgrade(&native.past[&name])),
            "owned restore transfers the exact funded tensor owner with its backing"
        );
        assert!(
            borrowed_tensor.upgrade().is_none(),
            "replaced tensor backing must release its own grant"
        );
        assert!(
            header.upgrade().is_none(),
            "snapshot-only CPU/node/header backing is dropped rather than overcharged to live state"
        );
        Ok(())
    }

    #[test]
    fn intrinsic_snapshot_descriptors_zero_payload_still_requires_fresh_metadata_admission()
    -> anyhow::Result<()> {
        let mut engine = engine("tiny-native-engine")?;
        let manager = engine.governor().process_memory_manager();
        let native = engine
            .native_session
            .as_mut()
            .context("Native fixture decoder")?;
        let saved = native.empty_past_snapshot()?;
        assert_eq!(
            saved.bytes(),
            0,
            "empty stateless fixture has no payload bytes"
        );
        assert!(
            owner(&saved).bytes() > 0,
            "zero payload does not mean descriptor owners are free"
        );
        let before = manager.process_used(Tier::Host);
        let limit = manager.process_limit(Tier::Host);
        manager.set_process_limit(Tier::Host, before)?;
        let refused = native.empty_past_snapshot();
        manager.set_process_limit(Tier::Host, limit)?;
        assert!(
            refused.is_err(),
            "a second empty descriptor copy needs its own admission"
        );
        assert_eq!(manager.process_used(Tier::Host), before);
        Ok(())
    }
}
