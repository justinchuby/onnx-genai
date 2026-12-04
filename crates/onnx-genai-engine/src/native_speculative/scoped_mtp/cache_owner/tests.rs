use super::*;
use crate::native_decode::NativeDecodeDevice;
use crate::pipeline::{NativeProposerGraph, NativeProposerGraphLoad};
use onnx_genai_ort::{MtpDecodeOptions, MtpDecodeSession, MtpDraftKvMode, MtpStepOutput};
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{
    LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};
use std::{collections::BTreeMap, sync::Arc};
const LIMIT: u64 = 8 * 1024 * 1024;
fn allocation_rows(
    snapshot: &onnx_runtime_memory_governor::ProcessMemorySnapshot,
) -> std::collections::HashMap<onnx_runtime_memory_api::AllocationIdentity, serde_json::Value> {
    snapshot
        .allocations
        .iter()
        .map(|row| {
            (
                row.identity,
                serde_json::json!({
                    "charged":row.charged_bytes,"reserved":row.process_reserved_bytes,
                    "physical":row.physical_bytes,"mapped":row.mapped_bytes,
                    "state":format!("{:?}",row.state),"role":format!("{:?}",row.role),
                }),
            )
        })
        .collect()
}
fn external_rows(
    snapshot: &onnx_runtime_memory_governor::ProcessMemorySnapshot,
) -> std::collections::BTreeMap<u64, serde_json::Value> {
    snapshot
        .external_capacities
        .iter()
        .map(|row| {
            (
                row.id,
                serde_json::json!({
                    "bytes":row.bytes,"reserved":row.process_reserved_bytes,
                    "authority":format!("{:?}",row.authority),"holder":format!("{:?}",row.holder),
                    "role":format!("{:?}",row.role),
                }),
            )
        })
        .collect()
}

struct Fixture {
    root: tempfile::TempDir,
    books: Arc<LedgerGovernor>,
    manager: ProcessMemoryManager,
    resources: CpuMemoryResources,
    scope: ProcessorAllocationScope,
}
struct Output {
    value: MtpStepOutput,
    _workspace: ProcessorExternalAdmission,
}
impl Fixture {
    fn new() -> anyhow::Result<Self> {
        let root = tempfile::tempdir()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            LIMIT,
            0,
        )));
        let manager = ProcessMemoryManager::new()?;
        let resources = CpuMemoryResources::default()
            .with_buffer_memory(CpuBufferMemory::governed(&manager, books.clone())?)?;
        let scope = ProcessorAllocationScope::external_host(books.clone(), &manager)?;
        let path = root.path().join("head.onnx.textproto");
        write_head(&path)?;
        Ok(Self {
            root,
            books,
            manager,
            resources,
            scope,
        })
    }
    fn head(
        &self,
    ) -> anyhow::Result<(
        Arc<NativeProposerGraph>,
        MtpDecodeSession<'static>,
        CacheOwner,
    )> {
        self.head_portable(false)
    }
    fn head_portable(
        &self,
        portable_files: bool,
    ) -> anyhow::Result<(
        Arc<NativeProposerGraph>,
        MtpDecodeSession<'static>,
        CacheOwner,
    )> {
        let path = self.root.path().join("head.onnx.textproto");
        let head = NativeProposerGraph::load(NativeProposerGraphLoad {
            onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
            component_name: "mtp_head",
            path: &path,
            package_root: self.root.path(),
            graph_weights: &crate::keyed_weights::GraphWeightFiles::default(),
            device: &NativeDecodeDevice::Cpu,
            resources: self.resources.clone(),
            mapping_admission: None,
            portable_files,
        })?;
        head.bind_semantic_payload_scope(self.scope.clone())?;
        let session = MtpDecodeSession::from_executor(
            head.executor(),
            MtpDecodeOptions {
                kv_mode: MtpDraftKvMode::GrowCache,
                ..Default::default()
            },
        )?;
        let owner = CacheOwner::new(
            self.scope.clone(),
            session.snapshot_past(),
            session.cache_descriptor_bytes()?,
        )?;
        Ok((head, session, owner))
    }
    fn forward(
        &self,
        session: &mut MtpDecodeSession<'_>,
        owner: &mut CacheOwner,
        value: f32,
        position: i64,
    ) -> anyhow::Result<Output> {
        let credit = owner.prepare_map()?;
        let workspace = self.scope.reserve_external(
            session.host_workspace_bytes(1)?,
            ProcessorAllocationRole::Scratch,
        )?;
        let result = session.step_with_state(&[value; 7], &[0.25; 7], position);
        owner.adopt(credit, session.snapshot_past())?;
        Ok(Output {
            value: result?,
            _workspace: workspace,
        })
    }
}
fn write_head(path: &std::path::Path) -> anyhow::Result<()> {
    let mut text = String::from(
        r#"ir_version:9
opset_import {domain:"" version:19}
graph {name:"actual_mtp_cache"
initializer {name:"start" data_type:7 dims:1 int64_data:0}
initializer {name:"axis" data_type:7 dims:1 int64_data:2}
initializer {name:"unsqueeze.one" data_type:7 dims:1 int64_data:1}
initializer {name:"unsqueeze.two" data_type:7 dims:1 int64_data:2}
node {op_type:"Add" input:"inputs_embeds" input:"hidden_states" output:"sum"}
node {name:"head_rng" op_type:"RandomUniformLike" input:"sum" output:"noise" attribute {name:"seed" type:FLOAT f:13}}
node {op_type:"Add" input:"sum" input:"noise" output:"mtp_hidden"}
input {name:"inputs_embeds" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:7}}}}}
input {name:"hidden_states" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:7}}}}}
output {name:"mtp_hidden" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:7}}}}}
"#,
    );
    for (i, suffix, width, axis, rank, dtype) in [
        (0, "0.key", 2, 2, 4, 1),
        (1, "0.value", 3, 1, 3, 10),
        (2, "1.key", 5, 1, 4, 1),
    ] {
        text += &format!(
            "initializer {{name:\"end{i}\" data_type:7 dims:1 int64_data:{width}}}\nnode {{op_type:\"Slice\" input:\"inputs_embeds\" input:\"start\" input:\"end{i}\" input:\"axis\" output:\"slice{i}\"}}\n"
        );
        let mut append = format!("slice{i}");
        if dtype == 10 {
            text += &format!(
                "node {{op_type:\"Cast\" input:\"{append}\" output:\"half{i}\" attribute {{name:\"to\" type:INT i:10}}}}\n"
            );
            append = format!("half{i}");
        }
        if rank == 4 {
            let axes = if axis == 2 {
                "unsqueeze.one"
            } else {
                "unsqueeze.two"
            };
            text += &format!(
                "node {{op_type:\"Unsqueeze\" input:\"{append}\" input:\"{axes}\" output:\"append{i}\"}}\n"
            );
            append = format!("append{i}");
        }
        text += &format!(
            "node {{op_type:\"Concat\" input:\"past_key_values.{suffix}\" input:\"{append}\" output:\"present.{suffix}\" attribute {{name:\"axis\" type:INT i:{axis}"
        );
        text += "}}\n";
        for (prefix, symbol) in [("past_key_values", "P"), ("present", "T")] {
            let dims = match (rank, axis) {
                (3, 1) => format!(
                    "dim {{dim_value:1}} dim {{dim_param:\"{symbol}\"}} dim {{dim_value:{width}}}"
                ),
                (4, 1) => format!(
                    "dim {{dim_value:1}} dim {{dim_param:\"{symbol}\"}} dim {{dim_value:1}} dim {{dim_value:{width}}}"
                ),
                _ => format!(
                    "dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_param:\"{symbol}\"}} dim {{dim_value:{width}}}"
                ),
            };
            let direction = if prefix == "present" {
                "output"
            } else {
                "input"
            };
            text += &format!(
                "{direction} {{name:\"{prefix}.{suffix}\" type {{tensor_type {{elem_type:{dtype} shape {{"
            );
            text += &dims;
            text += "}}}}\n";
        }
    }
    text += "}\n";
    std::fs::write(path, text)?;
    Ok(())
}
#[derive(Debug, PartialEq, Eq)]
struct CacheRecord {
    shape: Vec<i64>,
    dtype: onnx_genai_ort::DataType,
    bytes: Vec<u8>,
}
fn cache_bytes(snapshot: &MtpPastSnapshot) -> anyhow::Result<BTreeMap<String, CacheRecord>> {
    snapshot
        .tensors()
        .map(|(name, value)| {
            Ok((
                name.to_owned(),
                CacheRecord {
                    shape: value.shape().to_vec(),
                    dtype: value.dtype(),
                    bytes: value.as_raw_bytes()?.to_vec(),
                },
            ))
        })
        .collect()
}
#[test]
fn native_mtp_cache_nonempty_mixed_ports_and_actual_kernel_undo_match_independent_native()
-> anyhow::Result<()> {
    let f = Fixture::new()?;
    let (head, mut session, mut owner) = f.head()?;
    let (reference, mut ref_session, mut ref_owner) = f.head()?;
    let first = f.forward(&mut session, &mut owner, 1., 0)?;
    let first_ref = f.forward(&mut ref_session, &mut ref_owner, 1., 0)?;
    assert_eq!(first.value, first_ref.value);
    drop((first, first_ref));
    let saved = owner.capture()?;
    let graph = head.capture_execution_state()?;
    assert_eq!(saved.snapshot().len(), 1);
    let original = cache_bytes(saved.snapshot())?;
    assert_eq!(original.len(), 3);
    assert_eq!(original["past_key_values.0.key"].shape, [1, 1, 1, 2]);
    assert_eq!(original["past_key_values.0.value"].shape, [1, 1, 3]);
    assert_eq!(original["past_key_values.1.key"].shape, [1, 1, 1, 5]);
    assert_eq!(
        original["past_key_values.0.value"].dtype,
        onnx_genai_ort::DataType::Float16
    );
    let second = f.forward(&mut session, &mut owner, 2., 1)?;
    let expected = f.forward(&mut ref_session, &mut ref_owner, 2., 1)?;
    assert_eq!(second.value, expected.value);
    drop(second);
    let third = f.forward(&mut session, &mut owner, 3., 2)?;
    drop(third);
    assert_eq!(
        cache_bytes(saved.snapshot())?,
        original,
        "actual later forwards cannot mutate a retained map"
    );
    head.restore_execution_state(&graph)?;
    session.restore_past(saved.snapshot())?;
    owner.restore(saved.clone())?;
    let retried = f.forward(&mut session, &mut owner, 2., 1)?;
    assert_eq!(
        retried.value, expected.value,
        "actual RNG and KV restore must match an independent Native executor"
    );
    assert_eq!(
        cache_bytes(&session.snapshot_past())?,
        cache_bytes(&ref_session.snapshot_past())?
    );
    assert!(head.completed_executions()? > reference.completed_executions()?);
    Ok(())
}
#[test]
fn native_mtp_cache_foreign_origin_and_real_quota_deny_before_forward_then_retry()
-> anyhow::Result<()> {
    let f = Fixture::new()?;
    let (head, mut session, mut owner) = f.head()?;
    let (_, mut foreign, mut foreign_owner) = f.head()?;
    drop(f.forward(&mut foreign, &mut foreign_owner, 1., 0)?);
    let before = head.completed_executions()?;
    let initial = cache_bytes(&session.snapshot_past())?;
    assert!(session.restore_past(&foreign.snapshot_past()).is_err());
    assert!(owner.restore(foreign_owner.capture()?).is_err());
    assert_eq!(head.completed_executions()?, before);
    assert_eq!(cache_bytes(&session.snapshot_past())?, initial);
    // Replace legitimately reclaimable idle headroom with actual owned
    // storage before measuring the strict one-byte-short map admission.
    // The existing pressure mechanism performs reclamation; no trim is used.
    let reclaimable = f
        .resources
        .buffer_memory()
        .context("managed Host fixture")?
        .retained_bytes();
    f.manager
        .set_process_limit(Tier::Host, f.manager.process_used(Tier::Host))?;
    let _owned_blocker = f.scope.allocate::<u8>(
        usize::try_from(reclaimable)?, ProcessorAllocationRole::Scratch,
    ).context("hold measured reclaimable Host headroom as actual owned storage before one-byte-short MTP map admission")?;
    assert_eq!(f.resources.buffer_memory().unwrap().retained_bytes(), 0);
    let base = f.manager.process_used(Tier::Host);
    let governed = f.books.used(Tier::Host);
    let required = owner.replacement_bytes;
    f.manager.set_process_limit(
        Tier::Host,
        base.checked_add(required)
            .and_then(|n| n.checked_sub(1))
            .context("test quota threshold overflow")?,
    )?;
    assert!(owner.prepare_map().is_err());
    assert_eq!(head.completed_executions()?, before);
    assert_eq!(f.manager.process_used(Tier::Host), base);
    assert_eq!(
        f.books.used(Tier::Host),
        governed,
        "process refusal must refund its provisional governor admission"
    );
    f.manager.set_process_limit(Tier::Host, LIMIT)?;
    drop(f.forward(&mut session, &mut owner, 1., 0)?);
    assert_eq!(session.past_len(), 1);
    Ok(())
}
#[test]
fn native_mtp_cache_shares_original_map_credit_and_releases_it_only_after_last_alias()
-> anyhow::Result<()> {
    let f = Fixture::new()?;
    let (head, mut session, mut owner) = f.head()?;
    drop(f.forward(&mut session, &mut owner, 1., 0)?);
    let first = owner.capture()?;
    let used = f.books.used(Tier::Host);
    let process = f.manager.process_used(Tier::Host);
    let second = owner.capture()?;
    assert!(FundedRc::ptr_eq(&first.owner, &second.owner));
    assert_eq!(f.books.used(Tier::Host), used);
    assert_eq!(f.manager.process_used(Tier::Host), process);
    let weak = Rc::downgrade(first.owner.backing());
    let credit_witness = first.owner.credit().clone();
    session.reset();
    owner.finish_reset(session.snapshot_past())?;
    drop((owner, session, head));
    assert_eq!(weak.strong_count(), 2);
    let reservations = || -> anyhow::Result<u64> {
        Ok(f.manager
            .snapshot()?
            .external_capacities
            .iter()
            .map(|r| r.bytes)
            .sum())
    };
    let before = reservations()?;
    let current_credit = first.owner._descriptors.bytes();
    let map_credit = current_credit
        + first
            .owner
            ._origin_owner
            .as_ref()
            .context("nonempty map must retain fixed original origin")?
            ._descriptors
            .bytes();
    drop(first);
    assert_eq!(weak.strong_count(), 1);
    assert_eq!(reservations()?, before);
    drop(second);
    assert_eq!(weak.strong_count(), 0);
    assert_eq!(
        before - reservations()?,
        map_credit - current_credit,
        "the fixed origin allocation is gone, but the observed current Rc allocation still has a Weak owner"
    );
    drop(weak);
    assert_eq!(before - reservations()?, map_credit - current_credit);
    drop(credit_witness);
    assert_eq!(
        before - reservations()?,
        map_credit,
        "only the actual final backing drop may refund its original map/origin admissions"
    );
    Ok(())
}

#[test]
fn native_mtp_managed_forward_pressure_retry_preserves_real_cache_and_carry() -> anyhow::Result<()>
{
    use super::super::managed_forward::{self, MtpForwardRequest, MtpInputPosition};
    use crate::speculative::{LinearEmbedder, LinearLmHead};
    let f = Fixture::new()?;
    let (head, mut session, mut owner) = f.head()?;
    let embedder = LinearEmbedder::new(vec![1.; 14], 2, 7)?;
    let lm_head = LinearLmHead::new(vec![1.; 14], 7, 2)?;
    let original = cache_bytes(&session.snapshot_past())?;
    let executions = head.completed_executions()?;
    let base = f.manager.process_used(Tier::Host);
    f.manager.set_process_limit(Tier::Host, base)?;
    let denied = managed_forward::forward(
        &f.scope,
        &mut session,
        &mut owner,
        None,
        MtpForwardRequest {
            embedder: &embedder,
            lm_head: &lm_head,
            token: 0,
            state: &[0.25; 7],
            position: MtpInputPosition(0),
        },
    );
    assert!(denied.is_err());
    assert_eq!(head.completed_executions()?, executions);
    assert_eq!(cache_bytes(&session.snapshot_past())?, original);
    assert_eq!(f.manager.process_used(Tier::Host), base);
    f.manager.set_process_limit(Tier::Host, LIMIT)?;
    let carry = managed_forward::forward(
        &f.scope,
        &mut session,
        &mut owner,
        None,
        MtpForwardRequest {
            embedder: &embedder,
            lm_head: &lm_head,
            token: 0,
            state: &[0.25; 7],
            position: MtpInputPosition(0),
        },
    )?;
    let retained_state = carry.state().to_vec();
    let retained_cache = owner.capture()?;
    let retained_bytes = cache_bytes(retained_cache.snapshot())?;
    let next = managed_forward::forward(
        &f.scope,
        &mut session,
        &mut owner,
        None,
        MtpForwardRequest {
            embedder: &embedder,
            lm_head: &lm_head,
            token: carry.prediction(),
            state: carry.state(),
            position: MtpInputPosition(1),
        },
    )?;
    assert_eq!(session.past_len(), 2);
    assert_eq!(head.completed_executions()?, executions + 2);
    assert_eq!(carry.state(), retained_state);
    assert_eq!(cache_bytes(retained_cache.snapshot())?, retained_bytes);
    assert_eq!(next.state().len(), 7);
    Ok(())
}

#[test]
fn native_mtp_second_step_pressure_restores_executed_branch_original_carry_and_ledger()
-> anyhow::Result<()> {
    use super::super::NativeMtpPhysical;
    use crate::speculative::{LinearEmbedder, LinearLmHead, MtpEmbedder, MtpLmHead, MtpProposer};
    let f = Fixture::new()?;
    let (head, session, initial_owner) = f.head()?;
    drop(initial_owner);
    let inner = MtpProposer::from_decode_session(
        session,
        MtpEmbedder::Linear(LinearEmbedder::new(vec![1.; 14], 2, 7)?),
        MtpLmHead::Linear(LinearLmHead::new(vec![1.; 14], 7, 2)?),
        crate::MtpCacheScope::ProposalLocal,
    )?;
    let mut config = crate::config::ResolvedMtpConfig::from_manual(crate::MtpConfig {
        head_model: f.root.path().join("head.onnx.textproto"),
        target_hidden_output: "mtp_hidden".into(),
        embedding_weights: "unused.embedding".into(),
        lm_head_weights: "unused.head".into(),
        vocab_size: 2,
        hidden_size: 7,
        kv_mode: MtpDraftKvMode::GrowCache,
        num_speculative_tokens: 3,
    });
    config.kernel_state_lifetime = onnx_genai_metadata::MtpKernelStateLifetime::SessionRetained;
    let mut physical = NativeMtpPhysical::new(inner, head.clone(), &config)?;
    let first = physical.forward_input(0, &[0.25; 7], 0)?;
    f.resources
        .buffer_memory()
        .context("fixture requires actual managed CPU memory")?
        .trim_idle(u64::MAX)?;
    let original = cache_bytes(&physical.inner.tensor_snapshot())?;
    let baseline_allocations = f.manager.snapshot()?.allocations;
    let process = f.manager.process_used(Tier::Host);
    let governed = f.books.used(Tier::Host);
    let before = head.completed_executions()?;
    let undo = physical.capture_boundary()?;
    let branch = physical.forward_input(first.prediction(), first.state(), 1)?;
    let expected_retry = branch.state().to_vec();
    assert_eq!(head.completed_executions()?, before + 1);
    // Existing actual process-budget admission is the failure gate: no new
    // production fault configuration and no first-step-only rejection.
    f.manager
        .set_process_limit(Tier::Host, f.manager.process_used(Tier::Host))?;
    let failed = physical.forward_input(branch.prediction(), branch.state(), 2);
    assert!(failed.is_err());
    assert_eq!(head.completed_executions()?, before + 1);
    f.manager.set_process_limit(Tier::Host, LIMIT)?;
    drop(branch);
    physical.restore_boundary(undo)?;
    f.resources
        .buffer_memory()
        .context("fixture requires actual managed CPU memory")?
        .trim_idle(u64::MAX)?;
    assert!(FundedRc::ptr_eq(
        physical
            .carry
            .as_ref()
            .context("original carry must be restored")?,
        &first
    ));
    assert_eq!(cache_bytes(&physical.inner.tensor_snapshot())?, original);
    if f.manager.process_used(Tier::Host) != process {
        eprintln!(
            "rollback ledger before={baseline_allocations:#?} after={:#?} CPU retained={}",
            f.manager.snapshot()?,
            f.resources
                .buffer_memory()
                .context("managed diagnostic domain")?
                .retained_bytes()
        );
    }
    assert_eq!(f.manager.process_used(Tier::Host), process);
    assert_eq!(f.books.used(Tier::Host), governed);
    let retry = physical.forward_input(first.prediction(), first.state(), 1)?;
    assert_eq!(
        retry.state(),
        expected_retry,
        "actual RNG/KV retry must reproduce the rolled-back branch"
    );
    drop((retry, first, physical, head));
    f.resources
        .buffer_memory()
        .context("fixture requires actual managed CPU memory")?
        .trim_idle(u64::MAX)?;
    assert_eq!(f.manager.process_used(Tier::Host), 0);
    assert_eq!(f.books.used(Tier::Host), 0);
    Ok(())
}

#[test]
fn native_mtp_fixed_cells_use_declared_initializer_real_updates_and_original_undo()
-> anyhow::Result<()> {
    for passthrough in [false, true] {
        fixed_cells_scenario(passthrough)?;
    }
    Ok(())
}
fn fixed_cells_scenario(passthrough: bool) -> anyhow::Result<()> {
    use super::super::{
        fixed_cells::FixedCells,
        managed_forward::{self, MtpForwardRequest, MtpInputPosition},
    };
    use crate::speculative::{LinearEmbedder, LinearLmHead};
    let f = Fixture::new()?;
    let path = f.root.path().join("head.onnx.textproto");
    let mut graph = std::fs::read_to_string(&path)?;
    let end = graph
        .rfind('}')
        .context("fixture graph closing delimiter")?;
    graph.insert_str(end, r#"
node {op_type:"Add" input:"fixed.in" input:"inputs_embeds" output:"fixed.out"}
input {name:"fixed.in" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:7}}}}}
output {name:"fixed.out" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:7}}}}}
"#);
    if passthrough {
        graph = graph
            .replace(
                r#"node {op_type:"Add" input:"fixed.in" input:"inputs_embeds" output:"fixed.out"}"#,
                "
",
            )
            .replace(r#"output {name:"fixed.out""#, r#"output {name:"fixed.in""#);
    }
    std::fs::write(&path, graph)?;
    let (head, mut session, mut owner) = f.head()?;
    head.bind_scoped_host_inputs()?;
    let mut config = crate::config::ResolvedMtpConfig::from_manual(crate::MtpConfig {
        head_model: path,
        target_hidden_output: "mtp_hidden".into(),
        embedding_weights: "unused.embedding".into(),
        lm_head_weights: "unused.head".into(),
        vocab_size: 2,
        hidden_size: 7,
        kv_mode: MtpDraftKvMode::GrowCache,
        num_speculative_tokens: 3,
    });
    config.recurrent_cells.push(crate::config::ResolvedMtpCell {
        storage: crate::config::ResolvedMtpCellStorage { sequence_axis:None, update:Some(onnx_genai_metadata::StateUpdate::Replace) },
        binding: serde_json::from_value(serde_json::json!({"state":"fixed", "input":"fixed.in", "output":if passthrough {"fixed.in"}else{"fixed.out"}}))?,
        state: serde_json::from_value(serde_json::json!({"contract":{"dtype":"float32", "shape":[1,1,7]}, "scope":"session", "initializer":"fixed.seed", "recurrence":{"kind":"invariant"}}))?,
        initializer: serde_json::from_value(serde_json::json!({"contract":{"dtype":"float32", "shape":[1,1,7]}, "role":{"kind":"opaque"}, "source":{"kind":"literal"}, "default":0.0}))?,
    });
    let mut cells = FixedCells::new(&session, &config, f.scope.clone())?
        .context("actual fixed cell participant")?;
    let initial = cells.capture();
    assert_eq!(initial.raw_payloads()?, vec![vec![0; 28]]);
    let embedder = LinearEmbedder::new(vec![1.; 14], 2, 7)?;
    let lm_head = LinearLmHead::new(vec![1.; 14], 7, 2)?;
    let first = managed_forward::forward(
        &f.scope,
        &mut session,
        &mut owner,
        Some(&mut cells),
        MtpForwardRequest {
            embedder: &embedder,
            lm_head: &lm_head,
            token: 0,
            state: &[0.25; 7],
            position: MtpInputPosition(0),
        },
    )?;
    let retained = cells.capture();
    let ones = [if passthrough { 0f32 } else { 1f32 }; 7]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    assert_eq!(retained.raw_payloads()?, vec![ones.clone()]);
    drop(managed_forward::forward(
        &f.scope,
        &mut session,
        &mut owner,
        Some(&mut cells),
        MtpForwardRequest {
            embedder: &embedder,
            lm_head: &lm_head,
            token: first.prediction(),
            state: first.state(),
            position: MtpInputPosition(1),
        },
    )?);
    let twos = [if passthrough { 0f32 } else { 2f32 }; 7]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    assert_eq!(cells.capture().raw_payloads()?, vec![twos]);
    assert_eq!(retained.raw_payloads()?, vec![ones]);
    if passthrough {
        let boundary = cells.capture();
        let graph = head.capture_execution_state()?;
        let cache = owner.capture()?;
        let before = head.completed_executions()?;
        let process = f.manager.process_used(Tier::Host);
        let governed = f.books.used(Tier::Host);
        f.manager.set_process_limit(Tier::Host, process)?;
        assert!(
            managed_forward::forward(
                &f.scope,
                &mut session,
                &mut owner,
                Some(&mut cells),
                MtpForwardRequest {
                    embedder: &embedder,
                    lm_head: &lm_head,
                    token: 0,
                    state: first.state(),
                    position: MtpInputPosition(2)
                }
            )
            .is_err()
        );
        f.manager.set_process_limit(Tier::Host, LIMIT)?;
        assert_eq!(head.completed_executions()?, before);
        assert_eq!(cells.capture().raw_payloads()?, boundary.raw_payloads()?);
        assert_eq!(
            cache_bytes(&session.snapshot_past())?,
            cache_bytes(cache.snapshot())?
        );
        assert_eq!(
            head.capture_execution_state()?.semantic_contents()?,
            graph.semantic_contents()?
        );
        assert_eq!(f.manager.process_used(Tier::Host), process);
        assert_eq!(f.books.used(Tier::Host), governed);
        drop(managed_forward::forward(
            &f.scope,
            &mut session,
            &mut owner,
            Some(&mut cells),
            MtpForwardRequest {
                embedder: &embedder,
                lm_head: &lm_head,
                token: 0,
                state: first.state(),
                position: MtpInputPosition(2),
            },
        )?);
        assert_eq!(
            cells.capture().raw_payloads()?,
            boundary.raw_payloads()?,
            "input-is-output owned fallback must stay readable after scoped loans end and a retry runs"
        );
    }
    cells.restore(initial.clone())?;
    assert_eq!(cells.capture().raw_payloads()?, initial.raw_payloads()?);
    let foreign = FixedCells::new(&session, &config, f.scope.clone())?
        .context("independent fixed-cell owner")?;
    let before = head.completed_executions()?;
    assert!(cells.restore(foreign.capture()).is_err());
    assert_eq!(head.completed_executions()?, before);
    Ok(())
}

impl Fixture {
    fn conditioning_target(
        &self,
        delta: i64,
    ) -> anyhow::Result<crate::native_decode::NativeDecodeSession> {
        self.conditioning_target_with_rng(delta, false)
    }
    fn conditioning_target_with_rng(
        &self,
        delta: i64,
        rng: bool,
    ) -> anyhow::Result<crate::native_decode::NativeDecodeSession> {
        use crate::native_decode::{NativeDecodeLoadOptions, NativeDecodeSession};
        use onnx_genai_metadata::{DecoderAbi, KvOwnership, SequenceInputKind};
        let path = self.root.path().join("conditioning-target.onnx.textproto");
        let mut text = String::from(
            r#"ir_version:9
opset_import {domain:"" version:19}
graph {name:"conditioning_target"
initializer {name:"vocabulary" data_type:7 int64_data:2}
initializer {name:"scores" data_type:1 dims:2 float_data:0 float_data:20}
initializer {name:"axes" data_type:7 dims:2 int64_data:1 int64_data:3}
initializer {name:"embedding" data_type:1 dims:2 dims:7
"#,
        );
        for value in [0.25f32; 7].into_iter().chain([1.25f32; 7]) {
            text += &format!("float_data:{value}\n");
        }
        text += r#"}
node {op_type:"OneHot" input:"tokens" input:"vocabulary" input:"scores" output:"logits" attribute {name:"axis" type:INT i:-1}}
node {op_type:"Gather" input:"embedding" input:"tokens" output:"target.hidden" attribute {name:"axis" type:INT i:0}}
node {op_type:"Cast" input:"tokens" output:"floating" attribute {name:"to" type:INT i:1}}
node {op_type:"Unsqueeze" input:"floating" input:"axes" output:"rows"}
node {op_type:"Concat" input:"target.key" input:"rows" output:"target.present.key" attribute {name:"axis" type:INT i:2}}
node {op_type:"Concat" input:"target.value" input:"rows" output:"target.present.value" attribute {name:"axis" type:INT i:2}}
input {name:"tokens" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"S"}}}}}
input {name:"target.key" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_param:"P"} dim {dim_value:1}}}}}
input {name:"target.value" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_param:"P"} dim {dim_value:1}}}}}
output {name:"logits" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_param:"S"} dim {dim_value:2}}}}}
output {name:"target.hidden" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_param:"S"} dim {dim_value:7}}}}}
output {name:"target.present.key" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_param:"T"} dim {dim_value:1}}}}}
output {name:"target.present.value" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_param:"T"} dim {dim_value:1}}}}}
}
"#;
        text = text.replace(
            r#"node {op_type:"OneHot" input:"tokens""#,
            &format!(
                r#"initializer {{name:"target.offset" data_type:7 int64_data:{delta}}}
node {{op_type:"Add" input:"tokens" input:"target.offset" output:"target.shifted"}}
node {{op_type:"Mod" input:"target.shifted" input:"vocabulary" output:"target.selected"}}
node {{op_type:"OneHot" input:"target.selected""#
            ),
        );
        if rng {
            assert_eq!(text.matches("output:\"logits\" attribute").count(), 1);
            text = text.replacen(
                "output:\"logits\" attribute",
                "output:\"logits.pre_rng\" attribute",
                1,
            );
            let nodes = r#"node {op_type:"RandomUniformLike" input:"logits.pre_rng" output:"target.noise" attribute {name:"seed" type:FLOAT f:13} attribute {name:"low" type:FLOAT f:0} attribute {name:"high" type:FLOAT f:0.01}}
node {op_type:"Add" input:"logits.pre_rng" input:"target.noise" output:"logits"}
"#;
            text = text.replacen(
                "input {name:\"tokens\"",
                &format!("{nodes}input {{name:\"tokens\""),
                1,
            );
        }
        std::fs::write(&path, text)?;
        let io = DecoderAbi {
            sequence_source: Some(SequenceInputKind::TokenIds),
            kv_ownership: Some(KvOwnership::Owned),
            token_input: Some("tokens".into()),
            logits_output: Some("logits".into()),
            hidden_output: Some("target.hidden".into()),
            kv_inputs: Some(vec!["target.key".into(), "target.value".into()]),
            kv_outputs: Some(vec![
                "target.present.key".into(),
                "target.present.value".into(),
            ]),
            ..Default::default()
        };
        let mut target = NativeDecodeSession::load_with_resources(
            &path,
            NativeDecodeDevice::Cpu,
            NativeDecodeLoadOptions {
                onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
                state_scope: self.scope.clone(),
                parameter_overlay_sources: &[],
                external_mapping_admission: None,
                keyed_weight_files: &[],
                cpu_resources: self.resources.clone(),
                #[cfg(feature = "native-cuda")]
                cuda_offload_policy: None,
                #[cfg(feature = "native-cuda")]
                cuda_memory_governor: self.books.clone(),
                #[cfg(feature = "native-cuda")]
                process_memory_manager: self.manager.clone(),
                io: Some(&io),
                metadata_max_len: Some(64),
                key_sequence_lengths_policy: crate::decode::KeySequenceLengthsPolicy::Canonical,
                decode_precision: onnx_runtime_session::DecodePrecision::Model,
                decode_batch: Some(1),
            },
        )?;
        target.declare_conditioning_outputs(&["target.hidden".into()])?;
        Ok(target)
    }
}

struct PanicAfterActualHead {
    inner: Box<dyn onnx_genai_ort::ProposerGraphExecution>,
    armed: Rc<std::cell::Cell<bool>>,
}
impl onnx_genai_ort::GraphIo for PanicAfterActualHead {
    fn inputs(&self) -> &[onnx_genai_ort::TensorInfo] {
        self.inner.inputs()
    }
    fn outputs(&self) -> &[onnx_genai_ort::TensorInfo] {
        self.inner.outputs()
    }
    fn input_names(&self) -> &[String] {
        self.inner.input_names()
    }
    fn output_names(&self) -> &[String] {
        self.inner.output_names()
    }
}
impl onnx_genai_ort::ProposerGraphExecution for PanicAfterActualHead {
    fn run(
        &mut self,
        inputs: &[(&str, &onnx_genai_ort::Value)],
    ) -> onnx_genai_ort::Result<Vec<onnx_genai_ort::Value>> {
        let actual = self.inner.run(inputs)?;
        assert!(
            !self.armed.replace(false),
            "intentional panic after actual MTP catch-up head execution"
        );
        Ok(actual)
    }
    fn materialize_f32_on_host(
        &self,
        value: &onnx_genai_ort::Value,
    ) -> onnx_genai_ort::Result<Vec<f32>> {
        self.inner.materialize_f32_on_host(value)
    }
}

fn explicit_conditioning_scenario(
    lifetime: onnx_genai_metadata::MtpKernelStateLifetime,
    delta: i64,
) -> anyhow::Result<()> {
    use super::super::{
        NativeScopedMtpProposer, fixed_cells::FixedCells, target_anchor::MtpTargetAnchor,
    };
    use crate::speculative::{
        LinearEmbedder, LinearLmHead, MtpEmbedder, MtpLmHead, MtpProposer, SpeculativeProposer,
        SpeculativeProposerContext,
    };
    let f = Fixture::new()?;
    let path = f.root.path().join("head.onnx.textproto");
    let mut graph = std::fs::read_to_string(&path)?;
    graph = graph.replacen(r#"input {name:"hidden_states" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:7}}}}}"#,
        r#"input {name:"hidden_states" type {tensor_type {elem_type:1 shape {dim {dim_param:"B"} dim {dim_param:"S"} dim {dim_value:7}}}}}"#,1);
    let end = graph
        .rfind('}')
        .context("head fixture graph closing delimiter")?;
    graph.insert_str(end, r#"
initializer {name:"conditioning.offset" data_type:1 float_data:1}
node {op_type:"Add" input:"mtp_hidden" input:"conditioning.offset" output:"conditioning.next"}
output {name:"conditioning.next" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:7}}}}}
"#);
    std::fs::write(&path, graph)?;
    let (head, old_session, old_owner) = f.head_portable(true)?;
    drop((old_session, old_owner));
    let catchup_panic = Rc::new(std::cell::Cell::new(false));
    let session = MtpDecodeSession::from_executor(
        Box::new(PanicAfterActualHead {
            inner: head.executor(),
            armed: catchup_panic.clone(),
        }),
        MtpDecodeOptions {
            kv_mode: MtpDraftKvMode::GrowCache,
            state_output: Some("conditioning.next".into()),
            ..Default::default()
        },
    )?;
    assert_eq!(
        session
            .input_metadata()
            .iter()
            .find(|port| port.name == "hidden_states")
            .context("declared conditioning port")?
            .shape,
        vec![-1, -1, 7],
        "fixture must exercise symbolic batch/sequence resolved by the explicit MTP layout"
    );
    let inner = MtpProposer::from_decode_session(
        session,
        MtpEmbedder::Linear(LinearEmbedder::new(
            [vec![1.; 7], vec![2.; 7]].concat(),
            2,
            7,
        )?),
        MtpLmHead::Linear(LinearLmHead::new(vec![1.; 14], 7, 2)?),
        crate::MtpCacheScope::ProposalLocal,
    )?;
    let closed = crate::config::ResolvedMtpConfig::from_manual(crate::MtpConfig {
        head_model: path,
        target_hidden_output: "target.hidden".into(),
        embedding_weights: "unused.embedding".into(),
        lm_head_weights: "unused.head".into(),
        vocab_size: 2,
        hidden_size: 7,
        kv_mode: MtpDraftKvMode::GrowCache,
        num_speculative_tokens: 2,
    });
    let mut owner = NativeScopedMtpProposer::new(inner, head.clone(), &closed)?;
    let mut aligned = closed.clone();
    aligned.mtp_state_output = Some("conditioning.next".into());
    aligned.proposal_state = serde_json::from_value(serde_json::json!({"kind":"accepted_prefix",
        "recurrent":[{"state":"conditioning", "input":"hidden_states", "output":"conditioning.next"}],
        "conditioning":{"state":"conditioning", "initialization":"target_hidden_on_cold_or_reset"}}))?;
    aligned.kernel_state_lifetime = lifetime;
    aligned.recurrent_cells.push(crate::config::ResolvedMtpCell {
        storage: crate::config::ResolvedMtpCellStorage { sequence_axis:None, update:Some(onnx_genai_metadata::StateUpdate::Replace) },
        binding:serde_json::from_value(serde_json::json!({"state":"conditioning", "input":"hidden_states", "output":"conditioning.next"}))?,
        state:serde_json::from_value(serde_json::json!({"contract":{"dtype":"float32","shape":["batch","sequence","hidden"]},"scope":"session","initializer":"conditioning.seed","recurrence":{"kind":"invariant"}}))?,
        initializer:serde_json::from_value(serde_json::json!({"contract":{"dtype":"float32","shape":["batch","sequence","hidden"]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"default":0.0}))?,
    });
    aligned.require_native_state_contract()?;
    {
        let mut physical = owner.0.try_borrow_mut()?;
        physical.cells = physical.inner.with_native_decode(|session, _, _| {
            FixedCells::new(session, &aligned, f.scope.clone())
        })?;
        physical.private_scope = crate::MtpCacheScope::AcceptedPrefix;
        physical.lifetime = aligned.kernel_state_lifetime;
        assert!(
            physical
                .cells
                .as_ref()
                .context("conditioning owner")?
                .aligned_conditioning()
                .is_none()
        );
    }
    let mut target = f.conditioning_target(delta)?;
    let prompt = if delta == 0 { 0 } else { 1 };
    let expected_seed = 0.25 + prompt as f32;
    drop(target.decode(&[prompt], 0)?);
    let options = crate::GenerateOptions::default();
    let chain = crate::logits::ProcessorChain::new(f.scope.clone());
    let before_unprepared = (
        f.books.used(Tier::Host),
        f.manager.process_used(Tier::Host),
        head.completed_executions()?,
    );
    let error = owner
        .propose(&SpeculativeProposerContext {
            width: 3,
            context_tokens: &[prompt],
            generated_tokens: &[],
            generated_text: "",
            first_step: 0,
            options: &options,
            chain: &chain,
            target_hidden: target.primary_conditioning(),
            target_hidden_layers: None,
            guaranteed_token: Some(0),
        })
        .err()
        .context("a scoped MTP driver cannot forward without its target/cancellation guard")?;
    assert!(
        format!("{error:#}").contains("prepared target"),
        "{error:#}"
    );
    assert_eq!(
        (
            f.books.used(Tier::Host),
            f.manager.process_used(Tier::Host),
            head.completed_executions()?
        ),
        before_unprepared
    );
    // Pin real reusable idle headroom with an owned allocation. This isolates
    // the new Box's exact one-byte denial from legitimate cache retirement.
    let memory = f
        .resources
        .buffer_memory()
        .context("managed proposal Box fixture")?;
    let idle = memory.retained_bytes();
    f.manager
        .set_process_limit(Tier::Host, f.manager.process_used(Tier::Host))?;
    let box_idle_blocker = f
        .scope
        .allocate::<u8>(usize::try_from(idle)?, ProcessorAllocationRole::Scratch)?;
    assert_eq!(memory.retained_bytes(), 0);
    let box_baseline = (f.books.used(Tier::Host), f.manager.process_used(Tier::Host));
    let box_records = f.manager.snapshot()?;
    let box_bytes = u64::try_from(std::mem::size_of::<
        super::super::PreparedNativeMtpTransaction,
    >())?;
    f.manager.set_process_limit(
        Tier::Host,
        box_baseline
            .1
            .checked_add(box_bytes)
            .context("proposal Box limit overflow")?
            - 1,
    )?;
    let error = match owner.prepare_target(&mut target, &[prompt]) {
        Err(error) => error,
        Ok(_) => {
            anyhow::bail!("one-byte short actual proposal Box allowance unexpectedly succeeded")
        }
    };
    assert!(
        format!("{error:#}").contains("admit Native MTP proposal Box before target/head replay"),
        "{error:#}"
    );
    drop(error);
    assert_eq!(
        (f.books.used(Tier::Host), f.manager.process_used(Tier::Host)),
        box_baseline
    );
    assert_eq!(
        allocation_rows(&f.manager.snapshot()?),
        allocation_rows(&box_records)
    );
    assert_eq!(
        external_rows(&f.manager.snapshot()?),
        external_rows(&box_records)
    );
    assert_eq!(
        head.completed_executions()?,
        before_unprepared.2,
        "Box denial must precede every real head forward"
    );
    assert_eq!(target.current_len(), 1);
    assert_eq!(
        target
            .primary_conditioning()
            .context("seed after Box denial")?,
        &[expected_seed; 7]
    );
    f.manager.set_process_limit(Tier::Host, LIMIT)?;
    let rejected = owner.prepare_target(&mut target, &[prompt])?;
    assert_eq!(rejected._metadata.bytes(), box_bytes);
    let error = rejected
        .commit_verified(&[], &mut target)
        .err()
        .context("invalid real commit must cancel its prepared Box")?;
    assert!(
        format!("{error:#}").contains("does not extend"),
        "{error:#}"
    );
    drop(error);
    assert_eq!(
        (f.books.used(Tier::Host), f.manager.process_used(Tier::Host)),
        box_baseline,
        "commit error must destroy the actual Box and refund its original allowance"
    );
    let dropped = owner.prepare_target(&mut target, &[prompt])?;
    assert_eq!(dropped._metadata.bytes(), box_bytes);
    drop(dropped);
    assert_eq!(
        (f.books.used(Tier::Host), f.manager.process_used(Tier::Host)),
        box_baseline,
        "normal final Drop must roll back the complete owner before refunding its Box allowance"
    );
    assert_eq!(head.completed_executions()?, before_unprepared.2);
    assert!(owner.0.try_borrow()?.phase == super::super::NativeMtpPhase::Quiescent);
    drop(box_idle_blocker);
    let mut prepared = owner.prepare_target(&mut target, &[prompt])?;
    let seed = target
        .primary_conditioning()
        .context("real target hidden seed")?;
    assert_eq!(
        seed, &[expected_seed; 7],
        "actual target seed differs from literal zero"
    );
    let proposal = owner.propose(&SpeculativeProposerContext {
        width: 3,
        context_tokens: &[prompt],
        generated_tokens: &[],
        generated_text: "",
        first_step: 0,
        options: &options,
        chain: &chain,
        target_hidden: Some(seed),
        target_hidden_layers: None,
        guaranteed_token: Some(0),
    })?;
    assert_eq!(proposal.tokens, vec![0, 0, 0]);
    prepared.set_tokens(crate::TokenIds::copy_from_slices(
        f.scope.clone(),
        &proposal.tokens,
        &[],
        ProcessorAllocationRole::Scratch,
    )?);
    let verified = target.decode(&[0], 1)?;
    let correction = crate::TokenId::try_from(
        crate::speculative::argmax(verified.last().context("actual verifier logits")?)
            .context("actual verifier choice")?,
    )?;
    drop(verified);
    assert_eq!(correction, delta as crate::TokenId);
    let history = [prompt, 0, correction];
    let saved_target = MtpTargetAnchor::capture(&mut target, &history[..2])?;
    prepared.commit_verified(&history, &mut target)?;
    assert_eq!(target.current_len(), 2);
    assert_eq!(
        head.completed_executions()?,
        3,
        "two actual attempt steps plus one accepted replay"
    );
    let (reference, unused_session, unused_owner) = f.head()?;
    drop((unused_session, unused_owner));
    let mut reference_session = MtpDecodeSession::from_executor(
        reference.executor(),
        MtpDecodeOptions {
            kv_mode: MtpDraftKvMode::GrowCache,
            state_output: Some("conditioning.next".into()),
            ..Default::default()
        },
    )?;
    let mut reference_owner = CacheOwner::new(
        f.scope.clone(),
        reference_session.snapshot_past(),
        reference_session.cache_descriptor_bytes()?,
    )?;
    let mut reference_cells = FixedCells::new(&reference_session, &aligned, f.scope.clone())?
        .context("reference conditioning owner")?;
    let reference_initial = reference.initial_execution_state()?;
    let embedder = LinearEmbedder::new([vec![1.; 7], vec![2.; 7]].concat(), 2, 7)?;
    let lm_head = LinearLmHead::new(vec![1.; 14], 7, 2)?;
    let correct = super::super::managed_forward::forward(
        &f.scope,
        &mut reference_session,
        &mut reference_owner,
        Some(&mut reference_cells),
        super::super::managed_forward::MtpForwardRequest {
            embedder: &embedder,
            lm_head: &lm_head,
            token: 0,
            state: &[expected_seed; 7],
            position: super::super::managed_forward::MtpInputPosition(1),
        },
    )?;
    let one = reference.capture_execution_state()?;
    let one_cache = reference_owner.capture()?;
    drop(super::super::managed_forward::forward(
        &f.scope,
        &mut reference_session,
        &mut reference_owner,
        Some(&mut reference_cells),
        super::super::managed_forward::MtpForwardRequest {
            embedder: &embedder,
            lm_head: &lm_head,
            token: 0,
            state: correct.state(),
            position: super::super::managed_forward::MtpInputPosition(2),
        },
    )?);
    let two = reference.capture_execution_state()?;
    let expected_kernel = match lifetime {
        onnx_genai_metadata::MtpKernelStateLifetime::ProposalLocal => &reference_initial,
        onnx_genai_metadata::MtpKernelStateLifetime::AcceptedPrefix => &one,
        onnx_genai_metadata::MtpKernelStateLifetime::SessionRetained => &two,
    };
    assert_eq!(
        head.capture_execution_state()?.semantic_contents()?,
        expected_kernel.semantic_contents()?
    );
    {
        let physical = owner.0.try_borrow()?;
        assert_eq!(
            physical.carry.as_ref().context("accepted carry")?.state(),
            correct.state()
        );
        assert_eq!(
            cache_bytes(&physical.inner.tensor_snapshot())?,
            cache_bytes(one_cache.snapshot())?
        );
    }
    reference.restore_execution_state(&reference_initial)?;
    reference_session.reset();
    reference_owner.finish_reset(reference_session.snapshot_past())?;
    reference_cells.reset()?;
    let literal_winner = super::super::managed_forward::forward(
        &f.scope,
        &mut reference_session,
        &mut reference_owner,
        Some(&mut reference_cells),
        super::super::managed_forward::MtpForwardRequest {
            embedder: &embedder,
            lm_head: &lm_head,
            token: 0,
            state: &[0.; 7],
            position: super::super::managed_forward::MtpInputPosition(1),
        },
    )?;
    assert_ne!(
        correct.state(),
        literal_winner.state(),
        "the real fixture must distinguish target seed from literal initializer"
    );
    let after = MtpTargetAnchor::capture(&mut target, &history[..2])?;
    assert_eq!(
        after.state().host_contents(),
        saved_target.state().host_contents()
    );
    {
        let physical = owner.0.try_borrow()?;
        assert_eq!(physical.inner.tensor_snapshot().len(), 1);
        assert!(
            physical
                .cells
                .as_ref()
                .context("conditioning owner")?
                .aligned_conditioning()
                .is_some()
        );
        assert!(
            physical
                .carry
                .as_ref()
                .context("aligned carry")?
                .state()
                .iter()
                .all(|&x| x > 2.)
        );
    }
    assert_conditioning_portable_roundtrip(
        &f,
        &owner,
        &aligned,
        &closed,
        &mut target,
        &history,
        delta,
    )?;
    // Materialize the actual pending selected token while MTP is inactive.
    drop(target.decode(&[correction], 2)?);
    let executions = head.completed_executions()?;
    let target_before_catchup = MtpTargetAnchor::capture(&mut target, &history)?;
    let (original_carry, original_cache, original_kernel) = {
        let physical = owner.0.try_borrow()?;
        (
            physical
                .carry
                .clone()
                .context("original carry before catch-up")?,
            cache_bytes(&physical.inner.tensor_snapshot())?,
            head.capture_execution_state()?,
        )
    };
    let pending = owner.prepare_target(&mut target, &history)?;
    let capture_error = match owner.capture_state() {
        Ok(_) => anyhow::bail!(
            "prepared MTP transaction was incorrectly published without its cancellation owner"
        ),
        Err(error) => error,
    };
    assert!(format!("{capture_error:#}").contains("commit or abort"));
    assert!(
        owner.prepare_target(&mut target, &history).is_err(),
        "a second proposal must not steal the original prepared cancellation owner"
    );
    assert_eq!(
        target.current_len(),
        3,
        "historical target replay restores the exact current cursor"
    );
    assert_eq!(
        head.completed_executions()?,
        executions + 1,
        "one unseen actual input must be head-forwarded during catch-up"
    );
    {
        let physical = owner.0.try_borrow()?;
        assert_eq!(physical.inner.tensor_snapshot().len(), 2);
        let snapshot = physical.inner.tensor_snapshot();
        let (_, key) = snapshot
            .tensors()
            .find(|(name, _)| *name == "past_key_values.0.key")
            .context("real caught-up head key")?;
        let expected_row = [1. + correction as f32; 2]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect::<Vec<_>>();
        assert!(
            key.as_raw_bytes()?.ends_with(&expected_row),
            "catch-up must embed the actual correction token, not the old draft prediction"
        );
        assert!(
            physical
                .carry
                .as_ref()
                .context("continued conditioning carry")?
                .state()
                .iter()
                .all(|&x| x > 4.)
        );
    }
    pending.abort()?;
    {
        let physical = owner.0.try_borrow()?;
        assert!(
            physical.phase == super::super::NativeMtpPhase::Quiescent,
            "successful abort returns the same physical owner to its quiescent checkpoint boundary"
        );
        assert_eq!(
            physical.inner.tensor_snapshot().len(),
            1,
            "aborting setup restores the same pre-catchup runner and cells"
        );
        assert!(
            FundedRc::ptr_eq(
                physical
                    .carry
                    .as_ref()
                    .context("original carry after abort")?,
                &original_carry
            ),
            "catch-up rollback must restore the exact original carry owner and funding"
        );
        assert_eq!(
            cache_bytes(&physical.inner.tensor_snapshot())?,
            original_cache
        );
        assert_eq!(
            head.capture_execution_state()?.semantic_contents()?,
            original_kernel.semantic_contents()?
        );
    }
    let target_after_abort = MtpTargetAnchor::capture(&mut target, &history)?;
    assert_eq!(
        target_after_abort.state().host_contents(),
        target_before_catchup.state().host_contents(),
        "temporary historical replay must leave the complete live target unchanged after abort"
    );
    let before_panic_conditioning = target.primary_conditioning().map(<[f32]>::to_vec);
    // The private arena may reissue and retire completed idle storage. Pin
    // actual nonreclaimable owners, not the old optional cache occupancy.
    let idle_before_panic = f
        .resources
        .buffer_memory()
        .context("managed Host fixture")?
        .retained_bytes();
    f.manager
        .set_process_limit(Tier::Host, f.manager.process_used(Tier::Host))?;
    let _panic_idle_blocker = f
        .scope
        .allocate::<u8>(
            usize::try_from(idle_before_panic)?,
            ProcessorAllocationRole::Scratch,
        )
        .context(
            "hold actual completed-idle headroom before the executed-head panic rollback baseline",
        )?;
    assert_eq!(f.resources.buffer_memory().unwrap().retained_bytes(), 0);
    f.manager.set_process_limit(Tier::Host, LIMIT)?;
    let original_live_records = f.manager.snapshot()?;
    let before_panic_governor = f.books.used(Tier::Host);
    let before_panic_process = f.manager.process_used(Tier::Host);
    let before_panic_executions = head.completed_executions()?;
    catchup_panic.set(true);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        owner.prepare_target(&mut target, &history)
    }));
    let error = match caught {
        Ok(Err(error)) => error,
        Ok(Ok(_)) => anyhow::bail!("actual catch-up head panic was not injected"),
        Err(_) => {
            anyhow::bail!("historical head panic bypassed target restoration/Engine Result abort")
        }
    };
    assert!(
        format!("{error:#}").contains("intentional panic after actual MTP catch-up head execution")
    );
    drop(error);
    assert_eq!(
        head.completed_executions()?,
        before_panic_executions + 1,
        "the failed catch-up really executed its head before panic"
    );
    {
        let physical = owner.0.try_borrow()?;
        assert!(physical.phase == super::super::NativeMtpPhase::Quiescent);
        assert!(FundedRc::ptr_eq(
            physical
                .carry
                .as_ref()
                .context("original carry after panic")?,
            &original_carry
        ));
        assert_eq!(
            cache_bytes(&physical.inner.tensor_snapshot())?,
            original_cache
        );
        assert_eq!(
            head.capture_execution_state()?.semantic_contents()?,
            original_kernel.semantic_contents()?
        );
    }
    let restored = MtpTargetAnchor::capture(&mut target, &history)?;
    assert_eq!(target.current_len(), history.len());
    assert_eq!(
        restored.state().host_contents(),
        target_before_catchup.state().host_contents()
    );
    assert_eq!(
        restored.state().semantic_contents(),
        target_before_catchup.state().semantic_contents()
    );
    assert_eq!(
        restored.state().cpu_kv_snapshot(),
        target_before_catchup.state().cpu_kv_snapshot()
    );
    assert_eq!(
        target.primary_conditioning(),
        before_panic_conditioning.as_deref()
    );
    drop(restored);
    let rolled_back_records = f.manager.snapshot()?;
    assert_eq!(
        allocation_rows(&rolled_back_records),
        allocation_rows(&original_live_records),
        "executed-head panic rollback must preserve all original live allocation identities and retire every new private owner"
    );
    assert_eq!(
        external_rows(&rolled_back_records),
        external_rows(&original_live_records),
        "executed-head panic rollback must preserve original descriptor allowances"
    );
    assert_eq!(f.books.used(Tier::Host), before_panic_governor);
    assert_eq!(f.manager.process_used(Tier::Host), before_panic_process);
    let retry = owner.prepare_target(&mut target, &history)?;
    retry.abort()?;
    assert_eq!(f.books.used(Tier::Host), before_panic_governor);
    assert_eq!(f.manager.process_used(Tier::Host), before_panic_process);
    Ok(())
}

#[test]
fn native_mtp_explicit_conditioning_cold_seed_replay_and_real_target_catchup() -> anyhow::Result<()>
{
    for lifetime in [
        onnx_genai_metadata::MtpKernelStateLifetime::ProposalLocal,
        onnx_genai_metadata::MtpKernelStateLifetime::AcceptedPrefix,
        onnx_genai_metadata::MtpKernelStateLifetime::SessionRetained,
    ] {
        for delta in [0, 1] {
            explicit_conditioning_scenario(lifetime, delta)?;
        }
    }
    Ok(())
}

#[test]
fn native_mtp_proposal_second_step_real_pressure_automatically_restores_original_owner()
-> anyhow::Result<()> {
    use super::super::NativeMtpPhysical;
    use crate::speculative::{
        LinearEmbedder, LinearLmHead, MtpProposer, SpeculativeProposer, SpeculativeProposerContext,
        TokenEmbedder,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct BudgetGateEmbedder {
        inner: LinearEmbedder,
        manager: ProcessMemoryManager,
        calls: Arc<AtomicUsize>,
        fail_at: Arc<AtomicUsize>,
    }
    impl TokenEmbedder for BudgetGateEmbedder {
        fn hidden_size(&self) -> usize {
            self.inner.hidden_size()
        }
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn embed(&self, token: crate::TokenId, out: &mut [f32]) -> anyhow::Result<()> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            if call == self.fail_at.load(Ordering::SeqCst) {
                self.manager
                    .set_process_limit(Tier::Host, self.manager.process_used(Tier::Host))?;
            }
            self.inner.embed(token, out)
        }
    }
    let f = Fixture::new()?;
    let (head, session, unused_owner) = f.head()?;
    drop(unused_owner);
    let calls = Arc::new(AtomicUsize::new(0));
    let fail_at = Arc::new(AtomicUsize::new(usize::MAX));
    let inner = MtpProposer::from_decode_session(
        session,
        BudgetGateEmbedder {
            inner: LinearEmbedder::new(vec![1.; 14], 2, 7)?,
            manager: f.manager.clone(),
            calls: calls.clone(),
            fail_at: fail_at.clone(),
        },
        LinearLmHead::new(vec![1.; 14], 7, 2)?,
        crate::MtpCacheScope::ProposalLocal,
    )?;
    let closed = crate::config::ResolvedMtpConfig::from_manual(crate::MtpConfig {
        head_model: f.root.path().join("head.onnx.textproto"),
        target_hidden_output: "mtp_hidden".into(),
        embedding_weights: "unused.embedding".into(),
        lm_head_weights: "unused.head".into(),
        vocab_size: 2,
        hidden_size: 7,
        kv_mode: MtpDraftKvMode::GrowCache,
        num_speculative_tokens: 3,
    });
    let mut physical = NativeMtpPhysical::new(inner, head.clone(), &closed)?;
    physical.private_scope = crate::MtpCacheScope::AcceptedPrefix;
    physical.lifetime = onnx_genai_metadata::MtpKernelStateLifetime::SessionRetained;
    // Warm exact-layout CPU working buffers before the ledger baseline. Their
    // original legal idle owners remain included, rather than mistaken for a
    // failed-proposal leak or silently removed from the budget observation.
    drop(physical.forward_input(0, &[0.25; 7], 0)?);
    let carry = physical.carry.clone().context("first real carry")?;
    drop(physical.forward_input(carry.prediction(), carry.state(), 1)?);
    physical.close_private(&[])?;
    physical.head.restore_execution_state(&physical.initial)?;
    drop(carry);
    let first = physical.forward_input(0, &[0.25; 7], 0)?;
    let expected_graph = head.capture_execution_state()?;
    let expected_cache = cache_bytes(&physical.inner.tensor_snapshot())?;
    let baseline_allocations = f.manager.snapshot()?.allocations;
    let process = f.manager.process_used(Tier::Host);
    let governed = f.books.used(Tier::Host);
    let before = head.completed_executions()?;
    let first_call = calls.load(Ordering::SeqCst);
    fail_at.store(first_call + 1, Ordering::SeqCst);
    let options = crate::GenerateOptions::default();
    let chain = crate::logits::ProcessorChain::new(f.scope.clone());
    let result = physical.propose(&SpeculativeProposerContext {
        width: 3,
        context_tokens: &[0],
        generated_tokens: &[],
        generated_text: "",
        first_step: 1,
        options: &options,
        chain: &chain,
        target_hidden: Some(&[0.25; 7]),
        target_hidden_layers: None,
        guaranteed_token: Some(0),
    });
    assert!(
        result.is_err(),
        "second actual head step must hit the real process budget"
    );
    assert_eq!(calls.load(Ordering::SeqCst), first_call + 2);
    assert_eq!(
        head.completed_executions()?,
        before + 1,
        "the first proposal step really executed; the second failed"
    );
    f.manager.set_process_limit(Tier::Host, LIMIT)?;
    fail_at.store(usize::MAX, Ordering::SeqCst);
    assert!(FundedRc::ptr_eq(
        physical
            .carry
            .as_ref()
            .context("automatically restored original carry")?,
        &first
    ));
    assert_eq!(
        cache_bytes(&physical.inner.tensor_snapshot())?,
        expected_cache
    );
    assert_eq!(
        head.capture_execution_state()?.semantic_contents()?,
        expected_graph.semantic_contents()?
    );
    if f.manager.process_used(Tier::Host) != process {
        eprintln!(
            "rollback ledger before={baseline_allocations:#?} after={:#?} CPU retained={}",
            f.manager.snapshot()?,
            f.resources
                .buffer_memory()
                .context("managed diagnostic domain")?
                .retained_bytes()
        );
    }
    assert_eq!(f.manager.process_used(Tier::Host), process);
    assert_eq!(f.books.used(Tier::Host), governed);
    assert!(physical.attempt.is_none());
    let error = result
        .err()
        .context("second-step budget failure must remain an error")?;
    assert!(
        format!("{error:#}")
            .contains("actual pre-proposal graph, KV, carry and original funding restored")
    );
    drop(error);
    let retry_undo = physical.capture_boundary()?;
    let retried = physical.propose(&SpeculativeProposerContext {
        width: 3,
        context_tokens: &[0],
        generated_tokens: &[],
        generated_text: "",
        first_step: 1,
        options: &options,
        chain: &chain,
        target_hidden: Some(&[0.25; 7]),
        target_hidden_layers: None,
        guaranteed_token: Some(0),
    })?;
    assert_eq!(retried.tokens.len(), 3);
    assert_eq!(
        head.completed_executions()?,
        before + 3,
        "retry performs both actual steps after the one successful failed-attempt step"
    );
    assert_eq!(physical.inner.tensor_snapshot().len(), 3);
    physical.restore_boundary(retry_undo)?;
    assert!(FundedRc::ptr_eq(
        physical
            .carry
            .as_ref()
            .context("same original carry after retry undo")?,
        &first
    ));
    drop((first, physical, head, expected_graph, chain));
    f.resources
        .buffer_memory()
        .context("managed CPU fixture")?
        .trim_idle(u64::MAX)?;
    assert_eq!(f.manager.process_used(Tier::Host), 0);
    assert_eq!(f.books.used(Tier::Host), 0);
    Ok(())
}

/// Internal complete-participant test with the actual target capability.
/// Public Engine lifecycle coverage separately uses the publication factory;
/// this codec test never serializes a pointer handle as portable state.
fn assert_conditioning_portable_roundtrip(
    f: &Fixture,
    source: &super::super::NativeScopedMtpProposer,
    aligned: &crate::config::ResolvedMtpConfig,
    closed: &crate::config::ResolvedMtpConfig,
    target: &mut crate::native_decode::NativeDecodeSession,
    history: &[crate::TokenId],
    delta: i64,
) -> anyhow::Result<()> {
    use super::super::{NativeScopedMtpProposer, fixed_cells::FixedCells, portable};
    use crate::engine::{MtpHeadModel, MtpModel};
    use crate::speculative::{LinearEmbedder, LinearLmHead, MtpEmbedder, MtpLmHead, MtpProposer};
    fn model(
        owner: NativeScopedMtpProposer,
        head: Arc<NativeProposerGraph>,
        config: &crate::config::ResolvedMtpConfig,
        target: &crate::native_decode::NativeDecodeSession,
    ) -> anyhow::Result<MtpModel> {
        let embedder = MtpEmbedder::Linear(LinearEmbedder::new(
            [vec![1.; 7], vec![2.; 7]].concat(),
            2,
            7,
        )?);
        let lm_head = MtpLmHead::Linear(LinearLmHead::new(vec![1.; 14], 7, 2)?);
        let binding = crate::speculative::mtp_execution_identity(
            &embedder,
            &lm_head,
            config,
            head.portable_artifact_identity()
                .context("portable fixture actual head identity")?,
        )?;
        Ok(MtpModel {
            native_portable_binding: Some(binding),
            native_owner: crate::engine::NativeMtpModelOwner::Prepared {
                owner,
                target: crate::engine::ValidatedNativeMtpTarget::admit(target, config)?,
            },
            config: config.public_config.clone(),
            runtime_config: config.clone(),
            session: MtpHeadModel::Native(head),
            embedder,
            lm_head,
            hidden_output: "target.hidden".into(),
            kv_mode: MtpDraftKvMode::GrowCache,
            num_speculative_tokens: 2,
        })
    }
    let source_head = source.0.try_borrow()?.head.clone();
    let source_model = model(source.clone(), source_head, aligned, target)?;
    source_model.require_native_execution_state()?;
    let saved = source_model.capture_native_state()?;
    saved.validate_history(history)?;
    let expected = {
        let physical = source.0.try_borrow()?;
        (
            cache_bytes(&physical.inner.tensor_snapshot())?,
            physical
                .carry
                .as_ref()
                .context("source carry")?
                .state()
                .to_vec(),
            physical
                .cells
                .as_ref()
                .context("source cells")?
                .capture()
                .raw_payloads()?,
            physical
                .head
                .capture_execution_state()?
                .semantic_contents()?,
        )
    };
    let limits = crate::native_decode::NativeStateFileLimits::default();
    let layout = saved.portable_layout(&source_model, limits, f.books.as_ref())?;
    let json = serde_json::to_vec(&layout)?;
    let mut payload = Vec::new();
    assert_eq!(
        saved.write_portable_payload(&layout, &mut payload)?,
        u64::try_from(payload.len())?
    );
    // The separate receiving graph/runner and actual target use the same real
    // authority, but have independent initial cache origins and kernel owners.
    let (head, unused_session, unused_cache) = f.head_portable(true)?;
    drop((unused_session, unused_cache));
    let session = MtpDecodeSession::from_executor(
        head.executor(),
        MtpDecodeOptions {
            kv_mode: MtpDraftKvMode::GrowCache,
            state_output: Some("conditioning.next".into()),
            ..Default::default()
        },
    )?;
    let inner = MtpProposer::from_decode_session(
        session,
        MtpEmbedder::Linear(LinearEmbedder::new(
            [vec![1.; 7], vec![2.; 7]].concat(),
            2,
            7,
        )?),
        MtpLmHead::Linear(LinearLmHead::new(vec![1.; 14], 7, 2)?),
        crate::MtpCacheScope::ProposalLocal,
    )?;
    let receiving = NativeScopedMtpProposer::new(inner, head.clone(), closed)?;
    {
        let mut physical = receiving.0.try_borrow_mut()?;
        physical.cells = physical.inner.with_native_decode(|session, _, _| {
            FixedCells::new(session, aligned, f.scope.clone())
        })?;
        physical.private_scope = crate::MtpCacheScope::AcceptedPrefix;
        physical.lifetime = aligned.kernel_state_lifetime;
    }
    let receiving_target = f.conditioning_target(delta)?;
    let receiving_model = model(receiving.clone(), head.clone(), aligned, &receiving_target)?;
    let raw = Arc::new(
        f.books.reserve(
            Tier::Host,
            u64::try_from(json.len())?
                .checked_mul(16)
                .context("test raw manifest bound")?,
            crate::engine::Holder::NativeSessionSnapshot.role(),
            crate::engine::Holder::NativeSessionSnapshot.id(),
        )?,
    );
    let decode_layout = || -> anyhow::Result<portable::NativeMtpPortableLayout> {
        Ok(serde_json::from_slice(&json)?)
    };
    struct NoRead;
    impl std::io::Read for NoRead {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            panic!("foreign MTP portable proof consumed payload")
        }
    }
    let initial = super::super::state::NativeMtpState::private_initial(
        source_model.native_graph()?.initial_execution_state()?,
    );
    let initial_layout = initial.portable_layout(&source_model, limits, f.books.as_ref())?;
    let initial_proof = portable::validate(
        &source_model,
        target,
        initial_layout,
        limits,
        f.books.as_ref(),
    )?;
    assert!(
        portable::read(
            &receiving_model,
            target,
            initial_proof,
            &mut NoRead,
            f.books.as_ref(),
            raw.clone(),
            crate::native_file_publication::NativeFilePublication::new(&f.scope)?.read_lease(),
        )
        .is_err(),
        "an initial graph-only capsule also binds its exact physical receiver before payload reads"
    );
    let foreign = portable::validate(
        &source_model,
        target,
        decode_layout()?,
        limits,
        f.books.as_ref(),
    )?;
    assert!(
        portable::read(
            &receiving_model,
            target,
            foreign,
            &mut NoRead,
            f.books.as_ref(),
            raw.clone(),
            crate::native_file_publication::NativeFilePublication::new(&f.scope)?.read_lease(),
        )
        .is_err(),
        "another head runner must reject a foreign proof before payload"
    );
    let foreign = portable::validate(
        &source_model,
        target,
        decode_layout()?,
        limits,
        f.books.as_ref(),
    )?;
    assert!(
        portable::read(
            &source_model,
            &receiving_target,
            foreign,
            &mut NoRead,
            f.books.as_ref(),
            raw.clone(),
            crate::native_file_publication::NativeFilePublication::new(&f.scope)?.read_lease(),
        )
        .is_err(),
        "another actual target must reject a foreign anchor proof before payload"
    );
    let mut wrong_assets = model(receiving.clone(), head.clone(), aligned, &receiving_target)?;
    wrong_assets.embedder = MtpEmbedder::Linear(LinearEmbedder::new(vec![9.; 14], 2, 7)?);
    wrong_assets.native_portable_binding = Some(crate::speculative::mtp_execution_identity(
        &wrong_assets.embedder,
        &wrong_assets.lm_head,
        aligned,
        head.portable_artifact_identity()
            .context("actual projection asset identity")?,
    )?);
    let error = portable::validate(
        &wrong_assets,
        &receiving_target,
        decode_layout()?,
        limits,
        f.books.as_ref(),
    )
    .err()
    .context("changed actual embedding bytes must reject the complete file before payload")?;
    assert!(format!("{error:#}").contains("graph/projection/state-binding identity"));
    drop(wrong_assets);
    let mut invalid_shape: serde_json::Value = serde_json::from_slice(&json)?;
    let cache_name = invalid_shape["runtime"]["cache"][0]["name"]
        .as_str()
        .context("actual mixed cache name")?
        .to_owned();
    invalid_shape["runtime"]["cache"][0]["shape"][0] = serde_json::json!(-1);
    let error = portable::validate(
        &receiving_model,
        &receiving_target,
        serde_json::from_value(invalid_shape)?,
        limits,
        f.books.as_ref(),
    )
    .err()
    .context("negative cache extent must reject before payload")?;
    let message = format!("{error:#}");
    assert!(
        message.contains(&cache_name) && message.contains("axis 0"),
        "{message}"
    );
    let mut wrong_phase: serde_json::Value = serde_json::from_slice(&json)?;
    assert_eq!(
        wrong_phase["runtime"]["fixed"]["phase"], "aligned",
        "the actual exported conditioning participant has already consumed accepted input"
    );
    wrong_phase["runtime"]["fixed"]["phase"] = serde_json::json!("cold");
    let error = portable::validate(
        &receiving_model,
        &receiving_target,
        serde_json::from_value(wrong_phase)?,
        limits,
        f.books.as_ref(),
    )
    .err()
    .context("an advanced conditioning owner cannot import a cold initialization event")?;
    assert!(
        format!("{error:#}").contains("conditioning phase"),
        "{error:#}"
    );
    let before_kernel = head.capture_execution_state()?.semantic_contents()?;
    let before_cache = cache_bytes(&receiving.0.try_borrow()?.inner.tensor_snapshot())?;
    // A rejected import may legitimately retire an old completed idle block
    // reissued to its new candidate. Keep the strict baseline nonreclaimable:
    // actual held storage replaces measured idle headroom before the test, with
    // the normal pressure path rather than a trim or any live-buffer marker.
    let reclaimable = f
        .resources
        .buffer_memory()
        .context("managed Host fixture")?
        .retained_bytes();
    f.manager
        .set_process_limit(Tier::Host, f.manager.process_used(Tier::Host))?;
    let _owned_idle_blocker = f
        .scope
        .allocate::<u8>(
            usize::try_from(reclaimable)?,
            ProcessorAllocationRole::Scratch,
        )
        .context(
            "hold actual completed-idle headroom before pinning the complete-import live baseline",
        )?;
    assert_eq!(f.resources.buffer_memory().unwrap().retained_bytes(), 0);
    f.manager.set_process_limit(Tier::Host, LIMIT)?;
    let live_records = f.manager.snapshot()?;
    let process = f.manager.process_used(Tier::Host);
    let governed = f.books.used(Tier::Host);
    let proof = portable::validate(
        &receiving_model,
        &receiving_target,
        decode_layout()?,
        limits,
        f.books.as_ref(),
    )?;
    let mut truncated = &payload[..payload
        .len()
        .checked_sub(1)
        .context("nonempty complete MTP payload")?];
    assert!(
        portable::read(
            &receiving_model,
            &receiving_target,
            proof,
            &mut truncated,
            f.books.as_ref(),
            raw.clone(),
            crate::native_file_publication::NativeFilePublication::new(&f.scope)?.read_lease(),
        )
        .is_err()
    );
    let after_read_records = f.manager.snapshot()?;
    assert_eq!(
        allocation_rows(&after_read_records),
        allocation_rows(&live_records),
        "truncated import must preserve every original live allocation identity/state/charge and retire every fresh candidate"
    );
    assert_eq!(
        external_rows(&after_read_records),
        external_rows(&live_records),
        "truncated import must preserve original metadata owners and refund new descriptor allowances"
    );
    assert_eq!(
        head.capture_execution_state()?.semantic_contents()?,
        before_kernel
    );
    assert_eq!(
        cache_bytes(&receiving.0.try_borrow()?.inner.tensor_snapshot())?,
        before_cache
    );
    assert_eq!(
        f.manager.process_used(Tier::Host),
        process,
        "truncated staged import must refund every new owner"
    );
    assert_eq!(f.books.used(Tier::Host), governed);
    let proof = portable::validate(
        &receiving_model,
        &receiving_target,
        decode_layout()?,
        limits,
        f.books.as_ref(),
    )?;
    let mut bytes = payload.as_slice();
    let publication = crate::native_file_publication::NativeFilePublication::new(&f.scope)?;
    let imported = portable::read(
        &receiving_model,
        &receiving_target,
        proof,
        &mut bytes,
        f.books.as_ref(),
        raw.clone(),
        publication.read_lease(),
    )?;
    assert!(bytes.is_empty());
    imported.validate_history(history)?;
    publication.commit();
    let alias = imported.clone();
    drop(imported);
    drop(raw);
    drop(layout);
    drop(json);
    drop(payload);
    receiving_model.restore_native_state(&alias)?;
    drop(alias);
    {
        let physical = receiving.0.try_borrow()?;
        assert_eq!(cache_bytes(&physical.inner.tensor_snapshot())?, expected.0);
        assert_eq!(
            physical
                .carry
                .as_ref()
                .context("restored complete carry")?
                .state(),
            expected.1
        );
        assert_eq!(
            physical
                .cells
                .as_ref()
                .context("restored complete cells")?
                .capture()
                .raw_payloads()?,
            expected.2
        );
        assert_eq!(
            physical
                .head
                .capture_execution_state()?
                .semantic_contents()?,
            expected.3
        );
        assert_eq!(
            physical
                .alignment
                .target()
                .context("restored complete replay anchor")?
                .history()
                .values(),
            &history[..2]
        );
    }
    // Imported physical state must retain all payload/schema funding after the
    // last input capsule and manifest alias die, and remain computable.
    let branch = receiving.0.try_borrow()?.capture_boundary()?;
    let seed = receiving.0.try_borrow_mut()?.seed_for_input(&[99.; 7])?;
    assert_eq!(
        seed.as_slice(),
        expected.1,
        "aligned imported conditioning must keep its actual owner instead of adopting the supplied cold seed again"
    );
    drop(
        receiving
            .0
            .try_borrow_mut()?
            .forward_input(history[2], seed.as_slice(), 2)?,
    );
    receiving.0.try_borrow_mut()?.restore_boundary(branch)?;
    let initial =
        crate::native_speculative::NativeMtpState::private_initial(head.initial_execution_state()?);
    receiving_model.restore_native_state(&initial)?;
    {
        let physical = receiving.0.try_borrow()?;
        assert!(physical.inner.tensor_snapshot().is_empty());
        assert!(physical.carry.is_none());
        assert!(physical.alignment.target().is_none());
        assert!(
            physical
                .cells
                .as_ref()
                .context("cold fixed owner")?
                .aligned_conditioning()
                .is_none()
        );
    }
    Ok(())
}

#[test]
fn native_mtp_loaded_inventory_requires_every_actual_cache_owner_before_admission()
-> anyhow::Result<()> {
    let f = Fixture::new()?;
    let (head, session, cache) = f.head()?;
    let mut config = crate::config::ResolvedMtpConfig::from_manual(crate::MtpConfig {
        head_model: f.root.path().join("head.onnx.textproto"),
        target_hidden_output: "target.hidden".into(),
        embedding_weights: "unused.embedding".into(),
        lm_head_weights: "unused.head".into(),
        vocab_size: 2,
        hidden_size: 7,
        kv_mode: MtpDraftKvMode::GrowCache,
        num_speculative_tokens: 2,
    });
    config.require_native_head_contract(&session)?;
    config.proposal_state = serde_json::from_value(serde_json::json!({
        "kind":"accepted_prefix", "recurrent":[]
    }))?;
    let governor = f.books.used(Tier::Host);
    let process = f.manager.process_used(Tier::Host);
    let forwards = head.completed_executions()?;
    let missing = config.require_native_head_contract(&session).unwrap_err();
    assert!(
        missing
            .to_string()
            .contains("has no declared recurrent owner"),
        "{missing:#}"
    );
    for (input, dtype, shape, axis) in session.cache_inputs() {
        let output = session
            .output_metadata()
            .iter()
            .find(|port| session.owns_cache_binding(input, &port.name, axis))
            .context("actual loaded cache output")?;
        config.recurrent_cells.push(crate::config::ResolvedMtpCell {
            storage: crate::config::ResolvedMtpCellStorage {
                sequence_axis: Some(axis), update: Some(onnx_genai_metadata::StateUpdate::Append),
            },
            binding: serde_json::from_value(serde_json::json!({
                "state":input,"input":input,"output":output.name
            }))?,
            // This test isolates the loaded port inventory, not geometry or
            // initializer admission (those remain the fixed/cache factories).
            state: serde_json::from_value(serde_json::json!({
                "contract":{"dtype":format!("{dtype:?}").to_lowercase(),"shape":shape.iter().map(|n| if *n < 0 { serde_json::json!("dynamic") } else { serde_json::json!(n) }).collect::<Vec<_>>()}, "scope":"session",
                "initializer":"seed", "recurrence":{"kind":"invariant"}
            }))?,
            initializer: serde_json::from_value(serde_json::json!({
                "contract":{"dtype":"float32","shape":[]}, "role":{"kind":"opaque"},
                "source":{"kind":"literal"}, "default":0.0
            }))?,
        });
    }
    assert!(
        !config.recurrent_cells.is_empty(),
        "fixture needs real loaded caches"
    );
    config.require_native_head_contract(&session)?;
    let original = config.recurrent_cells[0].clone();
    config.recurrent_cells.push(original.clone());
    let duplicate = config.require_native_head_contract(&session).unwrap_err();
    assert!(
        duplicate.to_string().contains("recurrent writers"),
        "{duplicate:#}"
    );
    config.recurrent_cells.pop();
    config.recurrent_cells[0].storage.sequence_axis = Some(usize::MAX);
    let axis = config.require_native_head_contract(&session).unwrap_err();
    assert!(
        axis.to_string()
            .contains("actual append pair and sequence axis"),
        "{axis:#}"
    );
    config.recurrent_cells[0] = original;
    config.require_native_head_contract(&session)?;
    assert_eq!(head.completed_executions()?, forwards);
    assert_eq!(f.books.used(Tier::Host), governor);
    assert_eq!(f.manager.process_used(Tier::Host), process);
    drop((config, cache, session, head));
    f.resources
        .buffer_memory()
        .context("managed CPU fixture")?
        .trim_idle(u64::MAX)?;
    assert_eq!(f.books.used(Tier::Host), 0);
    assert_eq!(f.manager.process_used(Tier::Host), 0);
    Ok(())
}

#[test]
fn native_mtp_historical_target_err_and_panic_restore_real_rng_cursor_and_ledger()
-> anyhow::Result<()> {
    use super::super::{target_anchor::MtpTargetAnchor, target_replay};
    let f = Fixture::new()?;
    let mut target = f.conditioning_target_with_rng(0, true)?;
    let history = [0, 1, 0, 1];
    drop(target.decode(&history[..1], 0)?);
    let start = MtpTargetAnchor::capture(&mut target, &history[..1])?;
    // This is the actual committed token history, materialized in the same
    // single-input schedule as ordinary sequential target generation.
    for position in 1..history.len() {
        drop(target.decode(&history[position..position + 1], position)?);
    }
    let live = MtpTargetAnchor::capture(&mut target, &history)?;
    assert!(
        !live.state().semantic_contents().is_empty(),
        "fixture must own actual target RNG state"
    );
    assert_ne!(
        start.state().semantic_contents(),
        live.state().semantic_contents(),
        "actual target decoding must have advanced seeded kernel state"
    );
    let hidden = target.primary_conditioning().map(<[f32]>::to_vec);
    f.resources
        .buffer_memory()
        .context("managed target fixture")?
        .trim_idle(u64::MAX)?;
    let governed = f.books.used(Tier::Host);
    let process = f.manager.process_used(Tier::Host);
    for panic in [false, true] {
        for fail_at in [0usize, 1] {
            let mut calls = 0;
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                target_replay::replay_prefix(
                    &mut target,
                    &start,
                    &history,
                    history.len(),
                    |actual, position, _| {
                        assert_eq!(actual.current_len(), 1 + calls);
                        assert_eq!(position, 1 + calls);
                        let this_call = calls;
                        calls += 1;
                        if this_call == fail_at {
                            if panic {
                                panic!(
                                    "intentional historical target callback panic at {this_call}"
                                );
                            }
                            anyhow::bail!(
                                "intentional historical target callback error at {this_call}"
                            );
                        }
                        Ok(())
                    },
                )
            }));
            let error = match caught {
                Ok(Err(error)) => error,
                Ok(Ok(_)) => {
                    anyhow::bail!("historical replay did not hit the actual injected failure")
                }
                Err(_) => anyhow::bail!(
                    "historical replay unwind skipped the live target restore boundary"
                ),
            };
            let detail = format!("{error:#}");
            assert!(
                detail.contains(if panic {
                    "callback panic"
                } else {
                    "callback error"
                }),
                "{detail}"
            );
            assert_eq!(
                calls,
                fail_at + 1,
                "second callback failure requires a completed actual historical target decode/RNG advance"
            );
            drop(error);
            let after = MtpTargetAnchor::capture(&mut target, &history)?;
            assert_eq!(target.current_len(), history.len());
            assert_eq!(after.state().host_contents(), live.state().host_contents());
            assert_eq!(
                after.state().cpu_kv_snapshot(),
                live.state().cpu_kv_snapshot()
            );
            assert_eq!(
                after.state().semantic_contents(),
                live.state().semantic_contents()
            );
            assert_eq!(target.primary_conditioning(), hidden.as_deref());
            drop(after);
            assert_eq!(f.books.used(Tier::Host), governed);
            assert_eq!(f.manager.process_used(Tier::Host), process);
        }
    }
    // A real retry, then ordinary continuation, must consume the same next RNG
    // draws and produce the same target state as the saved live boundary.
    let retry =
        target_replay::replay_prefix(&mut target, &start, &history, history.len(), |_, _, _| {
            Ok(())
        })?;
    assert_eq!(
        retry.state().semantic_contents(),
        live.state().semantic_contents()
    );
    drop(retry);
    assert_eq!(f.books.used(Tier::Host), governed);
    assert_eq!(f.manager.process_used(Tier::Host), process);
    let expected = target.decode(&[0], history.len())?;
    let expected_state = target.snapshot_past()?;
    target.restore_past_snapshot(live.state())?;
    let actual = target.decode(&[0], history.len())?;
    let actual_state = target.snapshot_past()?;
    assert_eq!(actual.last(), expected.last());
    assert_eq!(
        actual_state.semantic_contents(),
        expected_state.semantic_contents()
    );
    assert_eq!(actual_state.host_contents(), expected_state.host_contents());
    assert_eq!(
        actual_state.cpu_kv_snapshot(),
        expected_state.cpu_kv_snapshot()
    );
    drop((
        actual,
        expected,
        actual_state,
        expected_state,
        hidden,
        live,
        start,
        target,
    ));
    f.resources
        .buffer_memory()
        .context("managed target fixture")?
        .trim_idle(u64::MAX)?;
    assert_eq!(f.books.used(Tier::Host), 0);
    assert_eq!(f.manager.process_used(Tier::Host), 0);
    Ok(())
}

#[test]
fn native_mtp_complete_replay_boundary_rejects_foreign_decoder_before_state_writes()
-> anyhow::Result<()> {
    let f = Fixture::new()?;
    let mut original = f.conditioning_target_with_rng(0, true)?;
    drop(original.decode(&[0], 0)?);
    let boundary = original.capture_replay_boundary()?;
    let mut foreign = f.conditioning_target_with_rng(0, true)?;
    drop(foreign.decode(&[1], 0)?);
    drop(foreign.decode(&[0], 1)?);
    let before = foreign.snapshot_past()?;
    let conditioning = foreign.primary_conditioning().map(<[f32]>::to_vec);
    let governed = f.books.used(Tier::Host);
    let process = f.manager.process_used(Tier::Host);
    let error = foreign.restore_replay_boundary(&boundary).expect_err("a complete boundary must reject another physical decoder even with identical graph identity and Host authority");
    assert!(format!("{error:#}").contains("before any CPU or kernel state writes"));
    assert_eq!(foreign.current_len(), 2);
    assert_eq!(f.books.used(Tier::Host), governed);
    assert_eq!(f.manager.process_used(Tier::Host), process);
    let after = foreign.snapshot_past()?;
    assert_eq!(after.host_contents(), before.host_contents());
    assert_eq!(after.cpu_kv_snapshot(), before.cpu_kv_snapshot());
    assert_eq!(after.semantic_contents(), before.semantic_contents());
    assert_eq!(foreign.primary_conditioning(), conditioning.as_deref());
    Ok(())
}
