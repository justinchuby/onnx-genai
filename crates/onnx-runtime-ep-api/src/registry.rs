//! Op → kernel-factory registry and the EP registry (§4.3, §4.6).

use std::collections::HashMap;
#[cfg(feature = "ort-bridge")]
use std::path::Path;

use onnx_runtime_ir::{DataType, Node, Shape, TensorLayout};

#[cfg(feature = "ort-bridge")]
use crate::abi::LegacyOrtEp;
use crate::error::Result;
use crate::kernel::{Kernel, KernelMatch, WorkspacePlanning};
#[cfg(feature = "ort-bridge")]
use crate::provider::EpConfig;
use crate::provider::{EpId, ExecutionProvider};

/// Registry key: an operator identity plus the opset version it was introduced.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct OpKey {
    pub op_type: String,
    pub domain: String,
    pub since_version: u64,
}

impl OpKey {
    pub fn new(op_type: impl Into<String>, domain: impl Into<String>, since_version: u64) -> Self {
        Self {
            op_type: op_type.into(),
            domain: domain.into(),
            since_version,
        }
    }
}

/// Normalise the default ONNX domain: the empty string and `"ai.onnx"` name the
/// same (standard) domain. Contrib domains (e.g. `"com.microsoft"`) are left
/// untouched. Keeps dispatch keyed on `(op_type, domain)` model-agnostically.
fn norm_domain(domain: &str) -> &str {
    if domain == "ai.onnx" { "" } else { domain }
}

/// Retained cold compilation context for independently compiled expert programs.
/// Uses the existing executor scope and resource owners; creates no new domain.
pub struct ExpertProgramContext {
    pub scope: crate::GraphKernelScope,
    pub resources: Option<std::sync::Arc<crate::resources::ExecutionResources>>,
}

/// A selected factory's independently placeable expert program. Provider
/// orchestration sees only a complete tensor graph; source arithmetic, bindings,
/// routing and final publication stay with the factory that proved them.
pub trait ExpertProgramBuilder: Send {
    fn graph(&self) -> &onnx_runtime_ir::Graph;
    fn experts(&self) -> usize;
    /// `body` was compiled by `target`. Retain the provider through any saved
    /// workspace context reader and prepare target scratch in that context.
    fn finish(
        self: Box<Self>,
        body: Box<dyn Kernel>,
        target: std::sync::Arc<dyn crate::ExecutionProvider>,
        eligible_experts: &[usize],
        placement: crate::ExpertPlacementPolicy,
        context: ExpertProgramContext,
    ) -> Result<Box<dyn Kernel>>;
}

/// Creates kernels for a specific op.
pub trait KernelFactory: Send + Sync {
    /// Cold source geometry only. The caller separately validates immutable
    /// initializer ownership/backing; this does not enable paging or compile a body.
    fn expert_bank_metadata(
        &self,
        _graph: &onnx_runtime_ir::Graph,
        _node: &Node,
    ) -> Result<Vec<crate::ExpertBankMetadata>> {
        Ok(Vec::new())
    }

    /// Cold metadata-only capability. No source weight materialization, target
    /// compilation or resource admission occurs during discovery.
    fn expert_program(
        &self,
        _graph: &onnx_runtime_ir::Graph,
        _node: &Node,
    ) -> Result<Option<Box<dyn ExpertProgramBuilder>>> {
        Ok(None)
    }

    /// Immutable input delivery contract. The selected versioned factory must
    /// advertise host mapping only for slots its kernel can read on the CPU.
    /// This query performs no preparation, grants, or payload allocation.
    fn weight_delivery(&self, _node: &Node) -> crate::NodeWeightDelivery {
        crate::NodeWeightDelivery::Resident
    }

    /// A structural capability rejection from immutable node metadata.
    ///
    /// Registries query the selected versioned factory before partitioning.
    /// Return None when no additional restriction is known from the supplied
    /// metadata. Input dimensions may be symbolic, and metadata arrays may be
    /// incomplete; empty claim shapes can also represent unknown rank under
    /// the current IR contract. Keep this query free of kernel preparation, device work,
    /// thread-pool initialization and memory grants; never decline on timing.
    /// Factory creation must retain its final validation for concrete shapes.
    fn unsupported_reason(
        &self,
        _node: &Node,
        _opset: u64,
        _input_shapes: &[Shape],
        _input_dtypes: &[DataType],
    ) -> Option<String> {
        None
    }

    /// Prepare immutable initializer state without constructing a runtime kernel.
    /// The provider selects this versioned factory using the graph's effective
    /// opset. Missing host bytes do not imply a mutable input. Keep all existing
    /// retention, memory-admission and owner-lifetime policy in this factory's
    /// implementation; the default creates no state and obtains no grants.
    fn prepare_static_constants(
        &self,
        _node: &Node,
        _constant_inputs: &[bool],
        _constants: &[Option<crate::KernelConstantInput<'_>>],
    ) -> Result<Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>> {
        Ok(None)
    }

    /// Construct the complete mutable semantic node owner before shape
    /// specialization. `None` certifies that this factory owns no semantic
    /// execution state: immutable derived caches and disposable workspace do
    /// not affect numerical continuation. A stateful factory must override
    /// this and bind the same type through `Kernel::bind_node_run_state`.
    /// The caller owns admission and must retain this owner across variants.
    fn create_node_run_state(&self, _node: &Node) -> Result<Option<Box<dyn crate::NodeRunState>>> {
        Ok(None)
    }

    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>>;
}

/// Maps `(op_type, domain, opset)` → kernel factory (§4.3).
#[derive(Default)]
pub struct OpRegistry {
    entries: HashMap<OpKey, (WorkspacePlanning, Box<dyn KernelFactory>)>,
    end_versions: HashMap<OpKey, u64>,
    native_only: std::collections::HashSet<OpKey>,
    /// Normalized domain → op type → sorted registered `since_version`s.
    by_op: HashMap<String, HashMap<String, Vec<u64>>>,
}

impl OpRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a factory under `key`.
    pub fn register(
        &mut self,
        key: OpKey,
        planning: WorkspacePlanning,
        factory: Box<dyn KernelFactory>,
    ) {
        self.register_through(key, u64::MAX, planning, factory);
    }

    /// Register a native-only schema revision that must not be advertised
    /// through the shipped ORT kernel-registry ABI.
    pub fn register_native_only(
        &mut self,
        mut key: OpKey,
        planning: WorkspacePlanning,
        factory: Box<dyn KernelFactory>,
    ) {
        key.domain = norm_domain(&key.domain).to_owned();
        self.native_only.insert(key.clone());
        self.register_through(key, u64::MAX, planning, factory);
    }

    /// Register a schema revision with an explicit inclusive upper opset bound.
    pub fn register_through(
        &mut self,
        mut key: OpKey,
        end_version: u64,
        planning: WorkspacePlanning,
        factory: Box<dyn KernelFactory>,
    ) {
        key.domain = norm_domain(&key.domain).to_owned();
        if end_version == u64::MAX {
            self.end_versions.remove(&key);
        } else {
            self.end_versions.insert(key.clone(), end_version);
        }
        let versions = self
            .by_op
            .entry(key.domain.clone())
            .or_default()
            .entry(key.op_type.clone())
            .or_default();
        if let Err(index) = versions.binary_search(&key.since_version) {
            versions.insert(index, key.since_version);
        }
        self.entries.insert(key, (planning, factory));
    }

    /// Look up the best matching factory: the highest `since_version` that is
    /// `<= opset` for the given `(op_type, domain)`.
    pub fn lookup(&self, op_type: &str, domain: &str, opset: u64) -> Option<&dyn KernelFactory> {
        self.lookup_entry(op_type, domain, opset)
            .map(|(_, factory)| factory.as_ref())
    }

    /// Capability of the exact versioned registration selected for compilation.
    pub fn workspace_planning(
        &self,
        op_type: &str,
        domain: &str,
        opset: u64,
    ) -> Option<WorkspacePlanning> {
        self.lookup_entry(op_type, domain, opset)
            .map(|(planning, _)| *planning)
    }

    fn lookup_entry(
        &self,
        op_type: &str,
        domain: &str,
        opset: u64,
    ) -> Option<&(WorkspacePlanning, Box<dyn KernelFactory>)> {
        let domain = norm_domain(domain);
        let versions = self.by_op.get(domain)?.get(op_type)?;
        let index = versions.partition_point(|&version| version <= opset);
        let since_version = *versions.get(index.checked_sub(1)?)?;
        let key = OpKey::new(op_type, domain, since_version);
        if opset > self.explicit_end_version(&key) {
            return None;
        }
        self.entries.get(&key)
    }

    /// Whether a factory covers this opset.
    pub fn supports(&self, op_type: &str, domain: &str, opset: u64) -> bool {
        self.lookup_entry(op_type, domain, opset).is_some()
    }

    /// Inclusive explicit upper bound for a normalized registration key.
    pub fn explicit_end_version(&self, key: &OpKey) -> u64 {
        self.end_versions.get(key).copied().unwrap_or(u64::MAX)
    }

    /// Earliest registered opset for `(op_type, domain)`, if the EP knows the
    /// operator at any version. Used only to make decline diagnostics actionable.
    pub fn earliest_since_version(&self, op_type: &str, domain: &str) -> Option<u64> {
        let domain = norm_domain(domain);
        self.by_op.get(domain)?.get(op_type)?.first().copied()
    }

    /// Iterate over every registered key `(op_type, domain, since_version)`.
    ///
    /// Domains are already normalized (`"ai.onnx"` collapsed to `""`) at
    /// registration time, so the returned keys carry the exact domain a plugin
    /// EP should advertise to ORT. Used to derive kernel-registry entries from
    /// the real registry rather than a hand-maintained parallel list.
    pub fn keys(&self) -> impl Iterator<Item = &OpKey> {
        self.entries.keys()
    }

    /// Registrations eligible for the shipped ORT plugin ABI.
    pub fn plugin_keys(&self) -> impl Iterator<Item = &OpKey> {
        self.entries
            .keys()
            .filter(|key| !self.native_only.contains(*key))
    }

    /// Number of registered entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyFactory(u64);

    impl KernelFactory for DummyFactory {
        fn create(&self, _node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
            let _ = self.0;
            unreachable!("registry tests do not create kernels")
        }
    }

    #[test]
    fn indexed_queries_match_linear_reference() {
        let mut registry = OpRegistry::new();
        let mut state = 0x9e37_79b9_u64;
        let ops = ["Add", "Mul", "Gemm", "Attention"];
        let domains = ["", "ai.onnx", "com.microsoft", "pkg.nxrt._private"];

        for factory_id in 0..256 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let op_type = ops[(state as usize) % ops.len()];
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let domain = domains[(state as usize) % domains.len()];
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let since_version = state % 25;
            registry.register(
                OpKey::new(op_type, domain, since_version),
                WorkspacePlanning::None,
                Box::new(DummyFactory(factory_id)),
            );
        }

        for _ in 0..512 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let op_type = ops[(state as usize) % ops.len()];
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let domain = domains[(state as usize) % domains.len()];
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let opset = state % 30;
            let domain = norm_domain(domain);

            let linear_lookup = registry
                .entries
                .iter()
                .filter(|(key, _)| {
                    key.op_type == op_type && key.domain == domain && key.since_version <= opset
                })
                .max_by_key(|(key, _)| key.since_version)
                .map(|(_, (_, factory))| factory.as_ref());
            match (registry.lookup(op_type, domain, opset), linear_lookup) {
                (Some(indexed), Some(linear)) => assert!(std::ptr::eq(indexed, linear)),
                (None, None) => {}
                _ => panic!("indexed lookup differed from linear reference"),
            }

            let linear_supports = registry.entries.keys().any(|key| {
                key.op_type == op_type && key.domain == domain && key.since_version <= opset
            });
            assert_eq!(registry.supports(op_type, domain, opset), linear_supports);

            let linear_earliest = registry
                .entries
                .keys()
                .filter(|key| key.op_type == op_type && key.domain == domain)
                .map(|key| key.since_version)
                .min();
            assert_eq!(
                registry.earliest_since_version(op_type, domain),
                linear_earliest
            );
        }
    }

    #[test]
    fn schema_resolution_selects_latest_registered_since_version() {
        let mut registry = OpRegistry::new();
        registry.register(
            OpKey::new("DsaIndexSelect", "pkg.nxrt._private", 1),
            WorkspacePlanning::None,
            Box::new(DummyFactory(1)),
        );
        registry.register(
            OpKey::new("DsaIndexSelect", "pkg.nxrt._private", 3),
            WorkspacePlanning::Metadata,
            Box::new(DummyFactory(3)),
        );

        let resolved_v1 = registry
            .lookup("DsaIndexSelect", "pkg.nxrt._private", 1)
            .expect("opset 1 resolves schema v1");
        let resolved_v2 = registry
            .lookup("DsaIndexSelect", "pkg.nxrt._private", 2)
            .expect("opset 2 still resolves schema v1");
        let resolved_v3 = registry
            .lookup("DsaIndexSelect", "pkg.nxrt._private", 3)
            .expect("opset 3 resolves the newly registered schema");
        let resolved_v4 = registry
            .lookup("DsaIndexSelect", "pkg.nxrt._private", 4)
            .expect("opset 4 keeps using the newest schema");

        assert!(std::ptr::eq(resolved_v1, resolved_v2));
        assert!(!std::ptr::eq(resolved_v1, resolved_v3));
        assert!(std::ptr::eq(resolved_v3, resolved_v4));
        assert!(
            registry
                .lookup("DsaIndexSelect", "pkg.nxrt._private", 0)
                .is_none()
        );
        assert_eq!(
            registry.workspace_planning("DsaIndexSelect", "pkg.nxrt._private", 0),
            None
        );
        assert_eq!(
            registry.workspace_planning("DsaIndexSelect", "pkg.nxrt._private", 2),
            Some(WorkspacePlanning::None)
        );
        assert_eq!(
            registry.workspace_planning("DsaIndexSelect", "pkg.nxrt._private", 3),
            Some(WorkspacePlanning::Metadata)
        );
    }

    #[test]
    fn native_only_revisions_dispatch_without_entering_plugin_advertisement() {
        let mut registry = OpRegistry::new();
        registry.register(
            OpKey::new("Cast", "ai.onnx", 1),
            WorkspacePlanning::None,
            Box::new(DummyFactory(1)),
        );
        registry.register_native_only(
            OpKey::new("Cast", "ai.onnx", 21),
            WorkspacePlanning::None,
            Box::new(DummyFactory(21)),
        );

        assert!(registry.supports("Cast", "", 21));
        assert_eq!(
            registry
                .keys()
                .map(|key| key.since_version)
                .collect::<std::collections::BTreeSet<_>>(),
            [1, 21].into_iter().collect()
        );
        assert_eq!(
            registry
                .plugin_keys()
                .map(|key| key.since_version)
                .collect::<Vec<_>>(),
            vec![1]
        );
    }
}

/// Ordered set of execution providers with a priority list (§4.6).
#[derive(Default)]
pub struct EpRegistry {
    eps: Vec<Box<dyn ExecutionProvider>>,
    /// Priority order as indices into `eps` (front = highest priority).
    priority: Vec<EpId>,
}

impl EpRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an EP, returning its [`EpId`]. Appended to the priority list.
    pub fn register(&mut self, ep: Box<dyn ExecutionProvider>) -> EpId {
        let id = EpId(self.eps.len() as u32);
        self.eps.push(ep);
        self.priority.push(id);
        id
    }

    /// Load a legacy ORT plugin EP from a shared library.
    ///
    /// The loaded provider remains in this registry (and keeps its dynamic
    /// library handle alive). Legacy EPs negotiate graph-level subgraphs through
    /// [`crate::PluginExecutionPlan`], rather than claiming individual nodes.
    #[cfg(feature = "ort-bridge")]
    pub fn load_legacy(&mut self, path: &Path, config: &EpConfig) -> Result<EpId> {
        Ok(self.register(Box::new(LegacyOrtEp::load(path, config)?)))
    }

    /// Override the priority order.
    pub fn set_priority(&mut self, order: Vec<EpId>) {
        self.priority = order;
    }

    /// Borrow an EP by id.
    pub fn get(&self, id: EpId) -> Option<&dyn ExecutionProvider> {
        self.eps.get(id.0 as usize).map(|b| b.as_ref())
    }

    /// The priority order.
    pub fn priority(&self) -> &[EpId] {
        &self.priority
    }

    /// All EPs (in priority order) that can handle `op`, with their match info.
    pub fn candidates_for_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Vec<(EpId, KernelMatch)> {
        let mut out = Vec::new();
        for &id in &self.priority {
            if let Some(ep) = self.get(id) {
                let m = ep.supports_op(op, opset, shapes, input_dtypes, layouts);
                if m.is_supported() {
                    out.push((id, m));
                }
            }
        }
        out
    }
}

#[cfg(all(test, target_os = "linux", feature = "ort-bridge"))]
mod legacy_loader_tests {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use super::*;

    fn build_fixture(name: &str) -> PathBuf {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = manifest.join("tests/fixtures").join(format!("{name}.c"));
        let output_dir = manifest.join("target/legacy-plugin-fixtures");
        std::fs::create_dir_all(&output_dir).expect("create fixture output directory");
        let output = output_dir.join(format!("lib{name}.so"));
        let status = Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(&source)
            .args(["-o"])
            .arg(&output)
            .status()
            .expect("invoke C compiler for legacy plugin fixture");
        assert!(status.success(), "compile legacy plugin fixture");
        output
    }

    #[test]
    fn load_legacy_resolves_and_invokes_plugin_factory() {
        let path = build_fixture("legacy_plugin_stub");
        let mut registry = EpRegistry::new();
        let mut config = EpConfig::default();
        config.options.insert(
            "legacy.registration_name".into(),
            "synthetic-registration".into(),
        );

        let id = registry.load_legacy(&path, &config).expect("load plugin");

        assert_eq!(id, EpId(0));
        assert_eq!(
            registry.get(id).map(ExecutionProvider::name),
            Some("synthetic_legacy_ep")
        );
    }

    #[test]
    fn load_legacy_reports_missing_factory_symbol() {
        let path = build_fixture("missing_create_ep_factories");
        let error = EpRegistry::new()
            .load_legacy(&path, &EpConfig::default())
            .expect_err("missing CreateEpFactories must fail cleanly");

        assert!(matches!(
            error,
            crate::EpError::EpLoadFailed { ref reason, .. }
                if reason.contains("CreateEpFactories symbol was not found")
        ));
    }

    #[test]
    fn load_legacy_rejects_an_incompatible_plugin_abi() {
        let path = build_fixture("incompatible_api_plugin");
        let error = EpRegistry::new()
            .load_legacy(&path, &EpConfig::default())
            .expect_err("newer plugin ABI must fail cleanly");

        assert!(matches!(
            error,
            crate::EpError::EpLoadFailed { ref reason, .. }
                if reason.contains("requires ORT API version")
        ));
    }
}
