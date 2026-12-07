//! External fixed backing ownership. This is not a complete model Host profile:
//! inline/IR-owned payloads and early planning loads remain separate work.

use std::{path::Path, sync::Arc};

use onnx_runtime_ep_api::{resources::ResourceDomain, sources::ResourceMappingAdmission};
use onnx_runtime_memory_api::DeviceKey;
use onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission;
use onnx_runtime_memory_governor::{MemoryGovernor, ProcessMemoryManager};

/// A best-effort planning result keeps the canonical store while predictions
/// borrow its graph. Unsupported graph analysis remains nonfatal; external
/// admission refusal is mandatory and can never fall back to an unfunded load.
pub(super) struct CpuPlanningGraph {
    loaded: Result<
        (
            onnx_runtime_ir::Graph,
            Arc<onnx_runtime_loader::WeightStore>,
        ),
        onnx_runtime_loader::LoaderError,
    >,
}
impl CpuPlanningGraph {
    pub(super) fn load(
        path: &Path,
        files: &[onnx_runtime_loader::KeyedWeightFile],
        admission: Arc<dyn ExternalMappingAdmission>,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> Result<Self, onnx_runtime_loader::LoaderError> {
        let loaded = onnx_runtime_loader::read_model_binary(path, limits).and_then(|bytes| {
            onnx_runtime_loader::load_model_bytes_with_keyed_weights_filtered(
                &bytes,
                path.parent().unwrap_or_else(|| Path::new(".")),
                files,
                &|_, _, _, _, _| false,
                Some(admission),
                limits,
            )
        });
        Self::from_loaded(loaded)
    }

    /// Resolve a programmatically built graph against its original admitted
    /// containers without publishing or reopening an ONNX artifact.
    pub(super) fn from_keyed_graph(
        graph: onnx_runtime_ir::Graph,
        files: &[onnx_runtime_loader::KeyedWeightFile],
        admission: Arc<dyn ExternalMappingAdmission>,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> Result<Self, onnx_runtime_loader::LoaderError> {
        Self::from_loaded(onnx_runtime_loader::bind_graph_keyed_weights(
            graph,
            files,
            Some(admission),
            limits,
        ))
    }

    fn from_loaded(
        loaded: Result<
            (
                onnx_runtime_ir::Graph,
                Arc<onnx_runtime_loader::WeightStore>,
            ),
            onnx_runtime_loader::LoaderError,
        >,
    ) -> Result<Self, onnx_runtime_loader::LoaderError> {
        match loaded {
            Err(
                error @ (onnx_runtime_loader::LoaderError::LoadLimit { .. }
                | onnx_runtime_loader::LoaderError::ExternalMappingAdmission { .. }
                | onnx_runtime_loader::LoaderError::OpenedSourceValidation { .. }
                | onnx_runtime_loader::LoaderError::OpenedSourceControl { .. }),
            ) => Err(error),
            loaded => Ok(Self { loaded }),
        }
    }
    pub(super) fn graph(
        &self,
    ) -> Result<&onnx_runtime_ir::Graph, &onnx_runtime_loader::LoaderError> {
        self.loaded.as_ref().map(|(graph, _weights)| graph)
    }
}

/// Original model Host source identity, created before any file mapping.
/// Clones share both the domain and the exact loader policy allocation.
/// A shared live mapping retains its one original capacity owner; certification
/// never charges it again. Planning may drop its mapping before execution loads
/// a new actual mapping, which must be admitted anew for that new lifetime.
#[derive(Clone)]
pub(crate) struct NativeHostSources {
    domain: ResourceDomain,
    admission: Arc<ResourceMappingAdmission>,
}
impl NativeHostSources {
    pub(crate) fn new(
        manager: &ProcessMemoryManager,
        governor: Arc<dyn MemoryGovernor + Send + Sync>,
    ) -> anyhow::Result<Self> {
        let authority = manager.register_authority(
            DeviceKey::HOST,
            "Native fixed Host mappings",
            Arc::new(()),
            governor,
        )?;
        let domain = ResourceDomain::new(manager);
        let funding = domain.register_funding(authority, "external weight mappings")?;
        let admission = Arc::new(ResourceMappingAdmission::new(funding)?);
        Ok(Self { domain, admission })
    }
    pub(crate) fn domain(&self) -> &ResourceDomain {
        &self.domain
    }
    pub(crate) fn mapping_admission(&self) -> Arc<dyn ExternalMappingAdmission> {
        self.admission.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_loader::WeightStore;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryLimits};

    #[test]
    fn cpu_planning_retains_real_graph_error_for_final_ep_validation() -> anyhow::Result<()> {
        use onnx_runtime_loader::proto::onnx;
        use prost::Message;
        let root = tempfile::tempdir()?;
        let input = onnx::ValueInfoProto {
            name: "x".into(),
            r#type: Some(onnx::TypeProto {
                value: Some(onnx::type_proto::Value::TensorType(
                    onnx::type_proto::Tensor {
                        elem_type: 1,
                        shape: Some(onnx::TensorShapeProto {
                            dim: vec![onnx::tensor_shape_proto::Dimension {
                                value: Some(onnx::tensor_shape_proto::dimension::Value::DimValue(
                                    1,
                                )),
                                ..Default::default()
                            }],
                        }),
                    },
                )),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut output = input.clone();
        output.name = "y".into();
        let model = onnx::ModelProto {
            ir_version: 9,
            graph: Some(onnx::GraphProto {
                name: "best effort planning error".into(),
                input: vec![input],
                output: vec![output],
                node: vec![onnx::NodeProto {
                    op_type: "Identity".into(),
                    domain: "missing.test.domain".into(),
                    input: vec!["x".into()],
                    output: vec!["y".into()],
                    ..Default::default()
                }],
                ..Default::default()
            }),
            // The node domain lacks an import, despite a valid IR import list. Planning
            // preserves this evidence; final EP loading still rejects the model.
            opset_import: vec![onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 21,
            }],
            ..Default::default()
        };
        let path = root.path().join("model.onnx");
        std::fs::write(&path, model.encode_to_vec())?;
        let baseline =
            onnx_runtime_loader::load_model(&path, &onnx_runtime_loader::OnnxLoadLimits::default())
                .expect_err("canonical loader must reject missing node domain import");
        assert!(
            matches!(
                &baseline,
                onnx_runtime_loader::LoaderError::MissingOpsetImport { .. }
            ),
            "{baseline}"
        );
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            8,
            0,
        )));
        let planning = CpuPlanningGraph::load(
            &path,
            &[],
            NativeHostSources::new(&manager, books.clone())?.mapping_admission(),
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )?;
        assert!(
            matches!(
                planning.graph(),
                Err(onnx_runtime_loader::LoaderError::MissingOpsetImport { .. })
            ),
            "ordinary planning failure must remain evidence for final EP validation, not become a new early refusal"
        );
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot()?.external_capacities.is_empty());
        Ok(())
    }

    #[test]
    fn external_fixed_mapping_uses_actual_host_quota_and_shared_store_lifetime() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("payload.bin");
        std::fs::write(&path, [7_u8; 16]).unwrap();
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            16,
            0,
        )));
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 15,
            ..ProcessMemoryLimits::UNLIMITED
        })
        .unwrap();
        let policy = NativeHostSources::new(&manager, governor.clone())
            .unwrap()
            .mapping_admission();
        let mut store = WeightStore::with_mapping_admission(policy);
        let error = store.map_external(&path).unwrap_err();
        assert!(matches!(
            error,
            onnx_runtime_loader::LoaderError::ExternalMappingAdmission { .. }
        ));
        assert_eq!(governor.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(store.checked_mapped_external_bytes().unwrap(), 0);
        manager.set_process_limit(Tier::Host, 16).unwrap();
        store.map_external(&path).unwrap();
        store
            .map_external(root.path().join(".").join("payload.bin"))
            .unwrap();
        let store = Arc::new(store);
        let worker = Arc::clone(&store);
        assert_eq!(governor.used(Tier::Host), 16);
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
        drop(store);
        assert_eq!(governor.used(Tier::Host), 16);
        assert_eq!(worker.checked_mapped_external_bytes().unwrap(), 16);
        drop(worker);
        assert_eq!(governor.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
    }
}

#[cfg(test)]
mod worker_tests {
    use super::*;
    use onnx_runtime_ep_cpu::{CpuExecutionProvider, CpuMemoryResources, DerivedWeightMemory};
    use onnx_runtime_loader::proto::onnx;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor};
    use onnx_runtime_session::{InferenceSession, Tensor};
    use prost::Message;

    #[test]
    fn fixed_mapping_grant_survives_source_drop_and_real_cpu_worker_execution() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("weights.bin");
        let payload = [2_f32, 0.0, 0.0, 3.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        std::fs::write(&path, payload).unwrap();
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024 * 1024,
            0,
        )));
        let manager = ProcessMemoryManager::new().unwrap();
        let policy = NativeHostSources::new(&manager, governor.clone())
            .unwrap()
            .mapping_admission();
        let value_info = |name: &str, dims: &[i64]| onnx::ValueInfoProto {
            name: name.into(),
            r#type: Some(onnx::TypeProto {
                value: Some(onnx::type_proto::Value::TensorType(
                    onnx::type_proto::Tensor {
                        elem_type: 1,
                        shape: Some(onnx::TensorShapeProto {
                            dim: dims
                                .iter()
                                .map(|&n| onnx::tensor_shape_proto::Dimension {
                                    value: Some(
                                        onnx::tensor_shape_proto::dimension::Value::DimValue(n),
                                    ),
                                    ..Default::default()
                                })
                                .collect(),
                        }),
                    },
                )),
                ..Default::default()
            }),
            ..Default::default()
        };
        let model = onnx::ModelProto {
            ir_version: 9,
            opset_import: vec![onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            }],
            graph: Some(onnx::GraphProto {
                name: "governed external MatMul".into(),
                input: vec![value_info("x", &[1, 2])],
                output: vec![value_info("y", &[1, 2])],
                node: vec![onnx::NodeProto {
                    op_type: "MatMul".into(),
                    input: vec!["x".into(), "w".into()],
                    output: vec!["y".into()],
                    ..Default::default()
                }],
                initializer: vec![onnx::TensorProto {
                    name: "w".into(),
                    data_type: 1,
                    dims: vec![2, 2],
                    data_location: onnx::tensor_proto::DataLocation::External as i32,
                    external_data: [
                        ("location", "weights.bin"),
                        ("offset", "0"),
                        ("length", "16"),
                    ]
                    .into_iter()
                    .map(|(key, value)| onnx::StringStringEntryProto {
                        key: key.into(),
                        value: value.into(),
                    })
                    .collect(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let model_path = root.path().join("model.onnx");
        std::fs::write(&model_path, model.encode_to_vec()).unwrap();
        let provider =
            Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
        let source = InferenceSession::builder()
            .model(model_path)
            .external_weight_mapping_admission(policy)
            .execution_provider(provider)
            .build()
            .unwrap();
        let plan = source.cpu_worker_plan().unwrap();
        let pool = HostWorkspacePool::governed(&manager, governor.clone()).unwrap();
        let resources = CpuMemoryResources::new(
            DerivedWeightMemory::governed(governor.as_ref(), HolderId::new(943)).unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool)
        .unwrap();
        let mut worker = plan.build_worker(resources.clone()).unwrap();
        let mut second = plan.build_worker(resources.clone()).unwrap();
        drop(source);
        drop(plan);
        let input = Tensor::from_f32(&[1, 2], &[4.0, 5.0]).unwrap();
        for session in [&mut worker, &mut second] {
            let output = session.run(&[("x", &input)]).unwrap();
            assert_eq!(output[0].try_as_slice_f32().unwrap(), &[8.0, 15.0]);
            let snapshot = manager.snapshot().unwrap();
            assert_eq!(snapshot.external_capacities.len(), 1);
            assert_eq!(snapshot.external_capacities[0].bytes, 16);
        }
        drop(worker);
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
        drop(second);
        drop(resources);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
        assert_eq!(governor.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}
