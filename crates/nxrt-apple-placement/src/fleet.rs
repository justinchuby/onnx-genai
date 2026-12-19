//! Reapply a validated multi-model assignment without spending the global
//! weight budget a second time on each model's independent local ranking.
use super::ApplePlacement;
use anyhow::{Context, Result, ensure};
use nxrt_engine::engine::PipelineScope;
use nxrt_engine::{EngineConfig, NativeDecodeDevice, NativePluginHostResources};
use nxrt_ep_ane::prefill::RegionEstimate;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FleetPlan {
    /// Process-wide native CPU budget used for calibration, when explicit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_cores: Option<NonZeroUsize>,
    pub ane_weight_bytes: u64,
    /// Count each owner's resident regions once, including shared worker banks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ane_max_regions: Option<NonZeroUsize>,
    pub models: Vec<Assignment>,
    /// Fresh counters shared only by owners of this loaded plan.
    #[serde(skip)]
    pub load: Arc<nxrt_engine::native_decode::PrefillLoad>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Assignment {
    pub id: String,
    pub identity: [u8; 32],
    pub path: PathBuf,
    pub context: NonZeroUsize,
    pub prompt_rows: NonZeroUsize,
    /// Use signed blockwise MIL constants for funded Q4_0 projections.
    #[serde(default)]
    pub ane_blockwise: bool,
    /// Include standalone and shared-input linear projections in prefill costing.
    #[serde(default)]
    pub ane_linear: bool,
    /// Enable direct normalization only when included in calibration.
    #[serde(default)]
    pub ane_direct_input: bool,
    /// Preserve the procedure width used for costing and execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ane_tile_rows: Option<NonZeroUsize>,
    /// Exact widths compiled together during calibration, including lengths
    /// later kept on Drift. Empty preserves the general tile schedule.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ane_prefill_widths: Vec<NonZeroUsize>,
    /// Worker topology measured by the paired checkpoint probe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workers: Option<NonZeroUsize>,
    /// Maximum rendezvous per shared SwiGLU bank for one-row calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_pair_us: Option<std::num::NonZeroU16>,
    pub route: Route,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Route {
    Drift,
    /// Whole plugin decoder with native state growth and no fixed KV handoff.
    DynamicDrift,
    Pipeline {
        #[serde(default)]
        scope: PipelineScope,
        cut: NonZeroUsize,
        regions: Regions,
    },
    DecodeGuard {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cut: Option<NonZeroUsize>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        extra_rows: Vec<NonZeroUsize>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        prefixes: Vec<GuardPrefix>,
        regions: Regions,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        peer_wait_us: Option<std::num::NonZeroU16>,
    },
    Adaptive {
        host_ns: std::num::NonZeroU64,
        regions: Regions,
    },
    Split {
        regions: Regions,
    },
    Host {
        regions: Regions,
        decode: bool,
        drift_projection: bool,
    },
}

impl Route {
    fn whole_drift(&self) -> bool {
        matches!(self, Self::Drift | Self::DynamicDrift)
    }
}

/// Measured alternate depth using the leading banks of the primary prefix.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GuardPrefix {
    pub cut: NonZeroUsize,
    pub rows: Vec<NonZeroUsize>,
    pub regions: Regions,
}

/// Original optimized node id and immutable FP16 bytes, in admission order.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct Regions(pub Vec<(u32, NonZeroUsize)>);

impl Regions {
    pub fn resolve(&self, offers: &[RegionEstimate]) -> Result<Vec<usize>> {
        self.0.iter().map(|&(node, bytes)| {
            offers.iter().position(|r| r.node.0 == node && r.weight_bytes == bytes)
                .with_context(|| format!("planned ANE node {node} ({bytes} bytes) missing from this optimized graph. Re-run --serve-plan with the deployed model and build"))
        }).collect()
    }
}

impl FleetPlan {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.models.is_empty(),
            "empty Apple plan. Supply at least one validated assignment"
        );
        if let Some(cores) = self.cpu_cores {
            let available = std::thread::available_parallelism()
                .context("query host parallelism for Apple plan")?;
            ensure!(
                cores <= available,
                "Apple plan requests {cores} CPU workers but this host offers {available}. Recalibrate on the serving host"
            );
        }
        if self.models.iter().any(|m| {
            matches!(
                m.route,
                Route::DecodeGuard {
                    peer_wait_us: Some(_),
                    ..
                }
            )
        }) {
            ensure!(
                self.models
                    .iter()
                    .filter(|m| !m.route.whole_drift())
                    .count()
                    == 1,
                "a peer arrival window requires one guarded model and only whole Drift peers. Re-run --serve-plan"
            );
        }
        let mut remaining = self.ane_weight_bytes;
        let mut remaining_regions = self.ane_max_regions.map_or(usize::MAX, NonZeroUsize::get);
        let mut ids = HashSet::new();
        for m in &self.models {
            ensure!(
                !m.id.trim().is_empty() && ids.insert(&m.id),
                "expected unique nonempty Apple plan model id, got {:?}",
                m.id
            );
            ensure!(
                m.path.is_absolute() && m.prompt_rows <= m.context,
                "model '{}' needs an absolute path and prompt_rows within context. Re-run --serve-plan",
                m.id
            );
            ensure!(
                !m.ane_linear || !m.route.whole_drift(),
                "model '{}' sets ane_linear on a whole Drift route. Re-run --serve-plan or disable ane_linear",
                m.id
            );
            if let Some(rows) = m.ane_tile_rows {
                ensure!(
                    !m.route.whole_drift() && i32::try_from(rows.get()).is_ok(),
                    "model '{}' has ane_tile_rows={rows} but needs an ANE route and a positive signed 32-bit width. Re-run --serve-plan",
                    m.id
                );
            }
            if !m.ane_prefill_widths.is_empty() {
                let shapes = nxrt_ep_ane::prefill::ExactPrefill::new(&m.ane_prefill_widths);
                ensure!(
                    matches!(&m.route, Route::DecodeGuard { extra_rows, .. } if extra_rows.iter().chain([&m.prompt_rows]).all(|r| m.ane_prefill_widths.contains(r)))
                        && shapes.is_some_and(|s| Some(s.tile_rows()) == m.ane_tile_rows
                            && s.tile_rows() <= m.context),
                    "invalid ane_prefill_widths for '{}'. Recalibrate a single-launch guard covering every routed length within context",
                    m.id
                );
            }
            if m.decode_pair_us.is_some() {
                ensure!(
                    m.workers == NonZeroUsize::new(2)
                        && m.ane_direct_input
                        && m.ane_tile_rows.is_none_or(|r| r.get() > 2)
                        && matches!(
                            m.route,
                            Route::Pipeline {
                                scope: PipelineScope::All,
                                ..
                            }
                        ),
                    "model '{}' requires two pipeline workers, direct normalization and tiles wider than two for decode pairing. Re-run --pipeline-plan",
                    m.id
                );
            }
            if let Some(workers) = m.workers {
                ensure!(
                    workers.get() <= 2
                        && (m.route.whole_drift()
                            || matches!(
                                m.route,
                                Route::Pipeline { .. } | Route::DecodeGuard { cut: Some(_), .. }
                            )),
                    "model '{}' requires one or two calibrated Drift or pipeline workers. Re-run --pipeline-plan",
                    m.id
                );
            }
            if let Route::Pipeline { regions, scope, .. } = &m.route {
                ensure!(
                    *scope == PipelineScope::All
                        || (m.prompt_rows.get() > 1 && scope.accepts(m.prompt_rows.get())),
                    "prefill pipeline '{}' needs a multi-row calibration prompt matching {scope:?}. Re-run --serve-plan",
                    m.id
                );
                ensure!(
                    m.workers.is_some() && !regions.0.is_empty(),
                    "pipeline '{}' requires calibrated workers and funded prefix regions. Re-run --pipeline-plan",
                    m.id
                );
            }
            let (Route::Pipeline { regions, .. }
            | Route::Host { regions, .. }
            | Route::DecodeGuard { regions, .. }
            | Route::Split { regions }
            | Route::Adaptive { regions, .. }) = &m.route
            else {
                continue;
            };
            if matches!(m.route, Route::DecodeGuard { cut: Some(_), .. }) {
                ensure!(
                    m.workers == Some(NonZeroUsize::MIN),
                    "guarded pipeline '{}' needs one calibrated worker. Re-run --serve-plan",
                    m.id
                );
            }
            if let Route::DecodeGuard {
                extra_rows,
                prefixes,
                cut,
                ..
            } = &m.route
            {
                ensure!(
                    extra_rows.windows(2).all(|pair| pair[0] < pair[1])
                        && extra_rows
                            .iter()
                            .all(|&r| r.get() > 1 && r <= m.context && r != m.prompt_rows),
                    "invalid guard lengths for '{}'. Supply sorted distinct multi-row lengths within context excluding prompt_rows",
                    m.id
                );
                let mut routes = nxrt_scheduler::fleet::PrefillRoutes::default();
                let mut cuts = HashSet::new();
                let mut assigned = 0usize;
                for branch in prefixes {
                    ensure!(
                        cut.is_some_and(|deep| deep > branch.cut)
                            && cuts.insert(branch.cut)
                            && branch.rows.iter().all(
                                |&r| r == m.prompt_rows || extra_rows.binary_search(&r).is_ok()
                            ),
                        "invalid prefill prefix for '{}'. Supply distinct shallower cuts with calibrated lengths",
                        m.id
                    );
                    routes.insert(&branch.rows, branch.cut).with_context(|| {
                        format!("invalid route for model '{}'. Re-run --serve-plan", m.id)
                    })?;
                    assigned += branch.rows.len();
                    nxrt_ep_ane::prefill::ProgramPool::default()
                        .prefix_view(&regions.0, &branch.regions.0)?;
                }
                ensure!(
                    assigned <= extra_rows.len(),
                    "model '{}' needs at least one calibrated length for the primary cut. Re-run --serve-plan",
                    m.id
                );
                ensure!(
                    m.prompt_rows.get() > 1
                        && !regions.0.is_empty()
                        && self
                            .models
                            .iter()
                            .any(|other| other.id != m.id && other.route.whole_drift()),
                    "decode_guard for '{}' needs a multi-row prompt, funded regions and a Drift peer. Re-run --serve-plan",
                    m.id
                );
            }
            remaining_regions = remaining_regions.checked_sub(regions.0.len()).with_context(|| format!(
                "model '{}' needs {} ANE regions but only {remaining_regions} remain in the shared region budget. Re-run --serve-plan", m.id, regions.0.len()
            ))?;
            let mut seen = HashSet::new();
            for &(node, bytes) in &regions.0 {
                ensure!(
                    seen.insert(node),
                    "duplicate ANE node {node} for model '{}'. Re-run --serve-plan",
                    m.id
                );
                remaining = remaining.checked_sub(bytes.get() as u64)
                    .with_context(||format!("model '{}' node {node} exceeds shared ANE budget of {} bytes. Re-run --serve-plan",m.id,self.ane_weight_bytes))?;
            }
        }
        Ok(())
    }

    pub fn check_identity(&self, id: &str, identity: Option<[u8; 32]>) -> Result<()> {
        ensure!(
            self.models
                .iter()
                .any(|m| m.id == id && Some(m.identity) == identity),
            "Apple plan identity mismatch for '{id}'. Restore the calibrated source, tokenizer and import settings or re-run --serve-plan"
        );
        Ok(())
    }

    /// Select before importing the source. A path change must not inherit
    /// another model's assignment on lazy load or catalog reload.
    pub fn configure(
        &self,
        id: &str,
        path: &Path,
        config: &mut EngineConfig,
    ) -> Result<Option<NonZeroUsize>> {
        self.validate()?;
        let m = self.models.iter().find(|m| m.id == id).with_context(|| {
            format!("model '{id}' absent from Apple plan. Re-run --serve-plan with this catalog")
        })?;
        let canonical = path
            .canonicalize()
            .with_context(|| format!("resolve model '{id}' at {}", path.display()))?;
        ensure!(
            canonical == m.path,
            "Apple plan for '{id}' expects {}, found {}. Recalibrate the catalog",
            m.path.display(),
            canonical.display()
        );
        ensure!(
            config.context_limit.is_none_or(|v| v == m.context),
            "Apple plan for '{id}' requires context {}. Omit --ctx-size or recalibrate",
            m.context
        );
        let Some(NativeDecodeDevice::Plugin {
            library,
            provider_name,
            require_full_graph: true,
            plugin_host_resources: Some(NativePluginHostResources::MappedWeights),
            ..
        }) = &config.native_device
        else {
            anyhow::bail!("Apple plan for '{id}' requires a trusted --drift-metal DYLIB");
        };
        ensure!(
            provider_name == "ml_drift:metal"
                && config.host_placement.is_none()
                && config.host_prefill.is_none()
                && config.fixed_pipeline.is_none(),
            "model '{id}' needs an unmodified Drift Metal target. Omit other placement flags"
        );
        let library = library.clone();
        config.context_limit = Some(m.context);
        config.gguf_import.fixed_attention =
            !matches!(m.route, Route::Host { .. } | Route::DynamicDrift);
        let policy = |regions: &Regions, decode, projection: bool| {
            let mut p = ApplePlacement::new(decode);
            p.prompt_rows = m.prompt_rows;
            p.blockwise = m.ane_blockwise;
            p.exact_prefill = nxrt_ep_ane::prefill::ExactPrefill::new(&m.ane_prefill_widths);
            p.linear_prefill = m.ane_linear;
            p.direct_input = m.ane_direct_input;
            p.decode_pair_us = m.decode_pair_us;
            if let Some(rows) = m.ane_tile_rows {
                p.tile_rows = rows;
            }
            p.drift_projection = projection.then(|| library.clone());
            p.assigned = Some(Arc::new(Regions(regions.0.clone())));
            Arc::new(p)
        };
        if self
            .models
            .iter()
            .any(|m| matches!(m.route, Route::Adaptive { .. } | Route::DecodeGuard { .. }))
        {
            config.prefill_load = Some(Arc::new(nxrt_engine::native_decode::PrefillParticipant {
                model: m.id.clone(),
                peer_wait_us: self.models.iter().find_map(|entry| match entry.route {
                    Route::DecodeGuard { peer_wait_us, .. } => peer_wait_us,
                    _ => None,
                }),
                load: self.load.clone(),
                decode_guard_rows: match &m.route {
                    Route::DecodeGuard { extra_rows, .. } => {
                        let mut rows = extra_rows.clone();
                        rows.push(m.prompt_rows);
                        rows.sort_unstable();
                        rows
                    }
                    _ => vec![],
                },
                estimate: match &m.route {
                    Route::Adaptive { host_ns, .. } => {
                        Some(nxrt_engine::native_decode::PrefillCost {
                            rows: m.prompt_rows,
                            ns: *host_ns,
                        })
                    }
                    _ => None,
                },
            }));
        }
        let route = match &m.route {
            Route::Drift => "drift",
            Route::DynamicDrift => "dynamic_drift",
            Route::DecodeGuard {
                cut: Some(cut),
                regions,
                prefixes,
                ..
            } => {
                let mut primary = policy(regions, false, false);
                let shared = (!prefixes.is_empty()).then(|| {
                    Arc::new(super::Model {
                        pool: Arc::default(),
                        funding: Default::default(),
                    })
                });
                Arc::make_mut(&mut primary).siblings = shared.clone();
                let owner = primary.assigned.clone();
                let mut pipeline = nxrt_engine::engine::FixedPipeline::new(*cut, primary, false);
                pipeline.scope = PipelineScope::Prefill;
                for branch in prefixes {
                    let mut other = policy(&branch.regions, false, false);
                    let p = Arc::make_mut(&mut other);
                    p.siblings = shared.clone();
                    p.prefix_owner = owner.clone();
                    p.prompt_rows = *branch
                        .rows
                        .last()
                        .context("missing prefill prefix lengths. Recalibrate the plan")?;
                    pipeline.add_prefill_route(&branch.rows, branch.cut, other)?;
                }
                config.fixed_pipeline = Some(pipeline);
                "guarded_pipeline"
            }
            Route::Pipeline {
                cut,
                regions,
                scope,
            } => {
                let mut pipeline = nxrt_engine::engine::FixedPipeline::new(
                    *cut,
                    policy(regions, scope.accepts(1), false),
                    false,
                );
                pipeline.scope = *scope;
                config.fixed_pipeline = Some(pipeline);
                if !scope.accepts(1) {
                    "prefill_pipeline"
                } else {
                    "pipeline"
                }
            }
            Route::Host {
                regions,
                decode,
                drift_projection,
            } => {
                config.native_device = Some(NativeDecodeDevice::Cpu);
                config.host_placement = Some(policy(regions, *decode, *drift_projection));
                "host"
            }
            Route::Split { regions }
            | Route::Adaptive { regions, .. }
            | Route::DecodeGuard { regions, .. } => {
                let adaptive = matches!(m.route, Route::Adaptive { .. });
                config.host_prefill = Some(nxrt_engine::native_decode::HostPrefill {
                    placement: policy(regions, false, false),
                    calibrate: adaptive,
                    warmup_rows: (!regions.0.is_empty()
                        && !matches!(m.route, Route::DecodeGuard { .. }))
                    .then_some(m.prompt_rows),
                    min_tokens: NonZeroUsize::new(2).unwrap(),
                });
                if adaptive {
                    "adaptive"
                } else if matches!(m.route, Route::DecodeGuard { .. }) {
                    "decode_guard"
                } else {
                    "split"
                }
            }
        };
        tracing::info!(
            model = id,
            route,
            workers = ?m.workers,
            ane_blockwise = m.ane_blockwise,
            ane_linear = m.ane_linear,
            ane_direct_input = m.ane_direct_input,
            ane_tile_rows = ?m.ane_tile_rows,
            ane_prefill_widths = ?m.ane_prefill_widths,
            context = m.context.get(),
            "applied Apple fleet placement"
        );
        Ok(m.workers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assignment(id: &str) -> Assignment {
        Assignment {
            id: id.into(),
            workers: None,
            decode_pair_us: None,
            ane_blockwise: false,
            ane_linear: false,
            ane_direct_input: false,
            ane_tile_rows: None,
            ane_prefill_widths: vec![],
            identity: [1; 32],
            path: std::env::current_dir().unwrap().canonicalize().unwrap(),
            context: NonZeroUsize::new(16).unwrap(),
            prompt_rows: NonZeroUsize::MIN,
            route: Route::Host {
                regions: Regions(vec![(1, NonZeroUsize::new(10).unwrap())]),
                decode: true,
                drift_projection: false,
            },
        }
    }

    #[test]
    fn fleet_budget_is_global_and_node_identity_is_local() {
        let mut plan = FleetPlan {
            cpu_cores: None,
            load: Default::default(),
            ane_weight_bytes: 19,
            ane_max_regions: None,
            models: vec![assignment("a"), assignment("b")],
        };
        assert!(
            plan.validate()
                .unwrap_err()
                .to_string()
                .contains("shared ANE budget")
        );
        plan.ane_weight_bytes = 20;
        plan.validate().unwrap();
        plan.ane_max_regions = Some(NonZeroUsize::MIN);
        let replay: FleetPlan =
            serde_json::from_slice(&serde_json::to_vec(&plan).unwrap()).unwrap();
        let error = replay.validate().unwrap_err().to_string();
        assert!(
            error.contains("model 'b'") && error.contains("shared region budget"),
            "{error}"
        );
        plan.ane_max_regions = NonZeroUsize::new(2);
        plan.validate().unwrap();
        plan.models[1].id = "a".into();
        assert!(plan.validate().is_err());
        plan.models.pop();
        plan.models[0].route = Route::Split {
            regions: Regions(vec![(1, NonZeroUsize::MIN); 2]),
        };
        assert!(
            plan.validate()
                .unwrap_err()
                .to_string()
                .contains("duplicate ANE node")
        );
    }

    #[test]
    fn fleet_replays_exact_slots_and_rejects_stale_graphs() {
        let offers = [1, 2].map(|id| RegionEstimate {
            node: nxrt_ir::NodeId(id),
            weight_bytes: NonZeroUsize::MIN,
            prefill_saved_us: 1.,
            decode_saved_us: 0.,
        });
        let mut regions = Regions(vec![(2, NonZeroUsize::MIN)]);
        assert_eq!(regions.resolve(&offers).unwrap(), [1]);
        assert!(regions.resolve(&offers[..1]).is_err());
        regions.0[0].1 = NonZeroUsize::new(2).unwrap();
        assert!(
            regions
                .resolve(&offers)
                .unwrap_err()
                .to_string()
                .contains("node 2")
        );
    }

    #[test]
    fn fleet_matches_id_path_context_and_route() -> Result<()> {
        let mut plan = FleetPlan {
            cpu_cores: None,
            load: Default::default(),
            ane_weight_bytes: 10,
            ane_max_regions: None,
            models: vec![assignment("local")],
        };
        let mut base = EngineConfig {
            native_device: Some(NativeDecodeDevice::Plugin {
                library: "trusted".into(),
                registration_name: None,
                session_options: Default::default(),
                provider_name: "ml_drift:metal".into(),
                require_full_graph: true,
                dimension_overrides: vec![],
                plugin_host_resources: Some(NativePluginHostResources::MappedWeights),
            }),
            ..EngineConfig::default()
        };
        plan.check_identity("local", Some([1; 32]))?;
        assert!(plan.check_identity("local", Some([2; 32])).is_err());
        assert!(plan.check_identity("local", None).is_err());
        let path = Path::new(".");
        assert!(plan.configure("other", path, &mut base).is_err());
        assert!(plan.configure("local", Path::new(".."), &mut base).is_err());
        plan.models[0].ane_linear = true;
        plan.models[0].ane_blockwise = true;
        plan.models[0].ane_direct_input = true;
        plan.models[0].ane_tile_rows = NonZeroUsize::new(192);
        let plan_json = serde_json::to_string(&plan)?;
        plan = serde_json::from_str(&plan_json)?;
        assert!(plan.models[0].ane_linear);
        assert!(plan.models[0].ane_blockwise && plan.models[0].ane_direct_input);
        assert_eq!(plan.models[0].ane_tile_rows, NonZeroUsize::new(192));
        let mut host = base.clone();
        plan.configure("local", path, &mut host)?;
        assert!(host.host_placement.is_some() && !host.gguf_import.fixed_attention);
        assert_eq!(host.native_device, Some(NativeDecodeDevice::Cpu));
        plan.models[0].route = Route::Drift;
        plan.models[0].ane_linear = false;
        assert!(plan.validate().is_err());
        plan.models[0].ane_tile_rows = None;
        plan.models[0].ane_linear = true;
        assert!(
            plan.validate()
                .unwrap_err()
                .to_string()
                .contains("ane_linear")
        );
        plan.models[0].ane_linear = false;
        plan.models[0].workers = NonZeroUsize::new(3);
        assert!(plan.validate().is_err());
        plan.models[0].workers = NonZeroUsize::new(2);
        let mut whole = base.clone();
        assert_eq!(
            plan.configure("local", path, &mut whole)?,
            NonZeroUsize::new(2)
        );
        plan.models[0].route = Route::DynamicDrift;
        let mut dynamic = base.clone();
        dynamic.gguf_import.fixed_attention = true;
        plan.configure("local", path, &mut dynamic)?;
        assert!(!dynamic.gguf_import.fixed_attention);
        assert!(dynamic.host_prefill.is_none() && dynamic.host_placement.is_none());
        assert_eq!(dynamic.native_device, whole.native_device);
        plan.models[0].ane_linear = true;
        assert!(plan.validate().is_err());
        plan.models[0].ane_linear = false;
        let cut = NonZeroUsize::new(3).unwrap();
        plan.models[0].route = Route::Pipeline {
            scope: PipelineScope::All,
            cut,
            regions: Regions(vec![]),
        };
        assert!(plan.validate().is_err());
        plan.models[0].route = Route::Pipeline {
            scope: PipelineScope::All,
            cut,
            regions: Regions(vec![(1, NonZeroUsize::new(10).unwrap())]),
        };
        plan.models[0].decode_pair_us = std::num::NonZeroU16::new(100);
        plan.models[0].workers = NonZeroUsize::new(1);
        assert!(plan.validate().is_err());
        plan.models[0].workers = NonZeroUsize::new(2);
        plan.models[0].ane_direct_input = false;
        assert!(plan.validate().is_err());
        plan.models[0].ane_direct_input = true;
        let mut pipeline = base.clone();
        plan.configure("local", path, &mut pipeline)?;
        assert!(pipeline.gguf_import.fixed_attention);
        assert_eq!(pipeline.fixed_pipeline.unwrap().cut, cut);
        if let Route::Pipeline { scope, .. } = &mut plan.models[0].route {
            *scope = PipelineScope::Prefill;
        }
        assert!(plan.validate().is_err());
        plan.models[0].decode_pair_us = None;
        plan.models[0].prompt_rows = NonZeroUsize::MIN;
        assert!(plan.validate().is_err());
        plan.models[0].prompt_rows = NonZeroUsize::new(2).unwrap();
        let mut prompt = base.clone();
        plan.configure("local", path, &mut prompt)?;
        assert_eq!(prompt.fixed_pipeline.unwrap().scope, PipelineScope::Prefill);
        if let Route::Pipeline { scope, .. } = &mut plan.models[0].route {
            *scope = PipelineScope::Exact(NonZeroUsize::new(4).unwrap());
        }
        assert!(plan.validate().is_err());
        plan.models[0].prompt_rows = NonZeroUsize::new(4).unwrap();
        let mut exact = base.clone();
        let wire = serde_json::to_value(&plan)?;
        assert_eq!(wire["models"][0]["route"]["pipeline"]["scope"]["exact"], 4);
        let loaded: FleetPlan = serde_json::from_value(wire)?;
        loaded.configure("local", path, &mut exact)?;
        assert_eq!(
            exact.fixed_pipeline.unwrap().scope,
            PipelineScope::Exact(plan.models[0].prompt_rows)
        );
        plan.models[0].workers = None;
        assert!(plan.validate().is_err());
        assert!(whole.gguf_import.fixed_attention && whole.host_prefill.is_none());
        plan.models[0].route = Route::Split {
            regions: Regions(vec![]),
        };
        let mut split = base.clone();
        plan.configure("local", path, &mut split)?;
        assert!(split.host_prefill.is_some() && split.gguf_import.fixed_attention);
        assert!(split.prefill_load.is_none());
        assert_eq!(split.host_prefill.unwrap().warmup_rows, None);
        plan.models[0].route = Route::Split {
            regions: Regions(vec![(7, NonZeroUsize::MIN)]),
        };
        let mut funded = base.clone();
        plan.configure("local", path, &mut funded)?;
        assert_eq!(
            funded.host_prefill.unwrap().warmup_rows,
            Some(plan.models[0].prompt_rows)
        );
        plan.models[0].route = Route::Adaptive {
            regions: Regions(vec![]),
            host_ns: std::num::NonZeroU64::MIN,
        };
        let mut other = assignment("other");
        other.route = Route::Drift;
        plan.models.push(other);
        let mut adaptive = base.clone();
        let mut peer = base.clone();
        plan.configure("local", path, &mut adaptive)?;
        plan.configure("other", path, &mut peer)?;
        assert!(adaptive.host_prefill.unwrap().calibrate);
        assert!(peer.host_prefill.is_none());
        let (a, b) = (adaptive.prefill_load.unwrap(), peer.prefill_load.unwrap());
        assert!(a.estimate.is_some() && b.estimate.is_none());
        assert!(Arc::ptr_eq(&a.load, &b.load));
        let loaded: FleetPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
        assert!(!Arc::ptr_eq(&loaded.load, &a.load));
        plan.models[0].route = Route::DecodeGuard {
            cut: None,
            prefixes: vec![],
            extra_rows: vec![],
            peer_wait_us: std::num::NonZeroU16::new(1000),
            regions: Regions(vec![]),
        };
        assert!(plan.validate().is_err());
        plan.models[0].prompt_rows = NonZeroUsize::new(2).unwrap();
        assert!(plan.validate().is_err());
        plan.models[0].route = Route::DecodeGuard {
            cut: None,
            prefixes: vec![],
            extra_rows: vec![],
            peer_wait_us: std::num::NonZeroU16::new(1000),
            regions: Regions(vec![(1, NonZeroUsize::MIN)]),
        };
        let mut protected = base.clone();
        plan.configure("local", path, &mut protected)?;
        assert!(!protected.host_prefill.unwrap().calibrate);
        let protected = protected.prefill_load.unwrap();
        assert_eq!(protected.decode_guard_rows, [NonZeroUsize::new(2).unwrap()]);
        let mut primary = base.clone();
        plan.configure("other", path, &mut primary)?;
        let primary = primary.prefill_load.unwrap();
        assert!(primary.decode_guard_rows.is_empty());
        assert_eq!(protected.peer_wait_us, std::num::NonZeroU16::new(1000));
        assert_eq!(protected.peer_wait_us, primary.peer_wait_us);
        assert!(Arc::ptr_eq(&protected.load, &primary.load));
        if let Route::DecodeGuard { cut: layer, .. } = &mut plan.models[0].route {
            *layer = Some(cut);
        }
        assert!(plan.validate().is_err());
        plan.models[0].workers = Some(NonZeroUsize::MIN);
        if let Route::DecodeGuard { extra_rows, .. } = &mut plan.models[0].route {
            extra_rows.push(NonZeroUsize::new(2).unwrap());
        }
        assert!(plan.validate().is_err());
        if let Route::DecodeGuard { extra_rows, .. } = &mut plan.models[0].route {
            extra_rows[0] = NonZeroUsize::new(3).unwrap();
        }
        if let Route::DecodeGuard { prefixes, .. } = &mut plan.models[0].route {
            prefixes.push(GuardPrefix {
                cut: NonZeroUsize::MIN,
                rows: vec![NonZeroUsize::new(3).unwrap()],
                regions: Regions(vec![(7, NonZeroUsize::MIN)]),
            });
        }
        plan.validate()?;
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut calibrated: FleetPlan = serde_json::from_value(serde_json::to_value(&plan)?)?;
        calibrated.models[0].ane_tile_rows = Some(nz(4));
        calibrated.models[0].ane_prefill_widths = vec![nz(4), nz(3), nz(2)];
        let restored: FleetPlan = serde_json::from_value(serde_json::to_value(&calibrated)?)?;
        restored.validate()?;
        assert_eq!(restored.models[0].ane_prefill_widths, [nz(4), nz(3), nz(2)]);
        for widths in [
            vec![4, 2],
            vec![4, 3, 3, 2],
            vec![5, 3, 2],
            vec![4, 3, 2, 1],
        ] {
            calibrated.models[0].ane_prefill_widths = widths.into_iter().map(nz).collect();
            assert!(calibrated.validate().is_err());
        }
        for (row, bytes) in [(4, 1), (3, 2)] {
            let mut invalid: FleetPlan = serde_json::from_value(serde_json::to_value(&plan)?)?;
            if let Route::DecodeGuard { prefixes, .. } = &mut invalid.models[0].route {
                let branch = &mut prefixes[0];
                branch.rows[0] = NonZeroUsize::new(row).unwrap();
                branch.regions.0[0].1 = NonZeroUsize::new(bytes).unwrap();
            }
            assert!(invalid.validate().is_err());
        }
        let mut guarded = base.clone();
        plan.configure("local", path, &mut guarded)?;
        assert_eq!(
            guarded
                .prefill_load
                .as_ref()
                .unwrap()
                .decode_guard_rows
                .len(),
            2
        );
        assert!(guarded.host_prefill.is_none());
        assert_eq!(
            guarded.fixed_pipeline.unwrap().scope,
            PipelineScope::Prefill
        );
        assert!(Arc::ptr_eq(
            &guarded.prefill_load.unwrap().load,
            &primary.load
        ));
        if let Route::DecodeGuard {
            prefixes,
            extra_rows,
            ..
        } = &mut plan.models[0].route
        {
            extra_rows.push(NonZeroUsize::new(4).unwrap());
            prefixes.push(GuardPrefix {
                cut: NonZeroUsize::new(2).unwrap(),
                rows: vec![NonZeroUsize::new(4).unwrap()],
                regions: Regions(vec![(9, NonZeroUsize::MIN)]),
            });
        }
        plan.validate()?;
        plan.configure("local", path, &mut base.clone())?;
        for (depth, rows) in [
            (1, vec![4]),
            (2, vec![3]),
            (2, vec![2, 4]),
            (3, vec![4]),
            (2, vec![]),
        ] {
            let mut invalid: FleetPlan = serde_json::from_value(serde_json::to_value(&plan)?)?;
            if let Route::DecodeGuard { prefixes, .. } = &mut invalid.models[0].route {
                prefixes[1].cut = NonZeroUsize::new(depth).unwrap();
                prefixes[1].rows = rows
                    .into_iter()
                    .map(|i| NonZeroUsize::new(i).unwrap())
                    .collect();
            }
            assert!(invalid.validate().is_err());
        }
        plan.models.pop();
        assert!(plan.validate().is_err());
        plan.models[0].route = Route::Drift;
        base.context_limit = Some(NonZeroUsize::MIN);
        assert!(plan.configure("local", path, &mut base).is_err());
        Ok(())
    }
}
