//! Original mapping-domain propagation through early planning and real file Run.
use super::*;
use onnx_runtime_ep_api::{
    DeviceBuffer, EpConfig, ExecutionProvider, Kernel, KernelMatch, TensorMut, TensorView,
    resources::{ExecutionResources, KernelExecutionContext, ResourceDomain},
};
use onnx_runtime_ir::{DataType, DeviceId, DeviceType, Node, Shape};

use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_session::{InferenceSession, Tensor};
use prost::Message;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Probe {
    inner: Arc<onnx_runtime_ep_cpu::CpuExecutionProvider>,
    identity: Arc<AtomicUsize>,
    certified: bool,
}
struct ProbeKernel {
    inner: Box<dyn Kernel>,
    identity: Arc<AtomicUsize>,
    certified: bool,
}
impl Kernel for ProbeKernel {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> onnx_runtime_ep_api::Result<()> {
        panic!("source witness needs actual execution context")
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: KernelExecutionContext<'_>,
    ) -> onnx_runtime_ep_api::Result<()> {
        let source = context.input_source(&inputs[1])?;
        assert_eq!(source.is_some(), self.certified);
        if let Some(source) = source {
            assert_eq!(source.offset(), 64);
            assert_eq!(source.len(), 8);
            self.identity.store(source.identity(), Ordering::Relaxed);
        }
        self.inner.execute_in_context(inputs, outputs, context)
    }
}
impl ExecutionProvider for Probe {
    fn name(&self) -> &str {
        "early mapped source witness"
    }
    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }
    fn device_id(&self) -> DeviceId {
        DeviceId::cpu()
    }
    fn initialize(&mut self, _: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
    fn resource_domain(&self) -> Option<&ResourceDomain> {
        self.inner.resource_domain()
    }
    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[onnx_runtime_ir::TensorLayout],
    ) -> KernelMatch {
        self.inner.supports_op(node, opset, shapes, dtypes, layouts)
    }
    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        Ok(Box::new(ProbeKernel {
            inner: self.inner.get_kernel(node, shapes, opset)?,
            identity: self.identity.clone(),
            certified: self.certified,
        }))
    }
    fn allocate(&self, size: usize, alignment: usize) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
        self.inner.allocate(size, alignment)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
        self.inner.deallocate(buffer)
    }
    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::Fence> {
        self.inner.copy_async(src, dst, size)
    }
    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        self.inner.sync()
    }
    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.inner.copy(src, dst, size)
    }
}
#[derive(Debug)]
struct CustomReceipt;
impl ExternalMappingAdmission for CustomReceipt {
    fn reserve(
        &self,
        _: &std::path::Path,
        _: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(()))
    }
}
#[test]
fn early_mapping_domain_reaches_final_provider_and_real_external_file_run() -> anyhow::Result<()> {
    use onnx_runtime_ir::{Dim, Graph, NodeId, TensorData, WeightRef};
    let root = tempfile::tempdir()?;
    let mut bytes = vec![0u8; 64];
    bytes.extend(2_f32.to_le_bytes());
    bytes.extend(3_f32.to_le_bytes());
    std::fs::write(root.path().join("weights.bin"), bytes)?;
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(2)]);
    let w = graph.create_named_value("w", DataType::Float32, vec![Dim::Static(2)]);
    let y = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(2)]);
    graph.add_input(x);
    graph.add_output(y);
    graph.initializers.insert(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![2],
            [2_f32.to_le_bytes(), 3_f32.to_le_bytes()].concat(),
        ))),
    );
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![y]));
    let mut model =
        onnx_runtime_loader::encode_model_proto(&onnx_runtime_loader::Model::new(&graph))?;
    let initializer = &mut model.graph.as_mut().unwrap().initializer[0];
    initializer.raw_data.clear();
    initializer.data_location = 1;
    initializer.external_data = [
        ("location", "weights.bin"),
        ("offset", "64"),
        ("length", "8"),
    ]
    .into_iter()
    .map(
        |(key, value)| onnx_runtime_loader::proto::onnx::StringStringEntryProto {
            key: key.into(),
            value: value.into(),
        },
    )
    .collect();
    let path = root.path().join("model.onnx");
    std::fs::write(&path, model.encode_to_vec())?;
    let limits = ResourceLimits {
        host_ram_limit: ResourceLimit::Bytes(1 << 20),
        vram_limit: ResourceLimit::Bytes(1024),
        ..Default::default()
    };
    let planning = HostPlanningDomain::resolve(&limits, None, None)?;
    let domain = planning.host_sources.domain().clone();
    let policy = planning.mapping_admission();
    assert!(
        Arc::ptr_eq(&policy, &planning.mapping_admission()),
        "early calls preserve exact policy allocation"
    );
    let early = super::super::fixed_weights::CpuPlanningGraph::load(
        &path,
        &[],
        policy.clone(),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )?;
    assert!(early.graph().is_ok());
    drop(early); // Release the planning map before final load.
    let governor = EngineResourceGovernor::new_with_authority_and_reservation(
        limits,
        false,
        ModelKvConfig::known(1, 1),
        0,
        0,
        None,
        None,
        Some(&DeviceCompatibilityDomain::Host),
        Some(planning),
    )?;
    assert!(Arc::ptr_eq(&policy, &governor.mapping_admission()));
    let inner = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
            governor.cpu_memory_resources(Default::default()),
        )?,
    );
    assert!(domain.is_same_domain(inner.resource_domain().unwrap()));
    // Final CPU clones and managed auxiliaries must retain the original domain.
    let managed = onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
        governor.managed_cpu_memory_resources(Default::default())?,
    )?;
    assert!(domain.is_same_domain(managed.resource_domain().unwrap()));
    let identity = Arc::new(AtomicUsize::new(0));
    for certified in [true, false] {
        let admission = if certified {
            policy.clone()
        } else {
            Arc::new(CustomReceipt) as Arc<dyn ExternalMappingAdmission>
        };
        let provider = Arc::new(Probe {
            inner: inner.clone(),
            identity: identity.clone(),
            certified,
        });
        let mut session = InferenceSession::builder()
            .model(&path)
            .execution_provider(provider)
            .external_weight_mapping_admission(admission)
            .execution_resources(Arc::new(ExecutionResources::new(domain.clone(), vec![])?))
            .option("optimization", "none")
            .build()?;
        let x = Tensor::from_f32(&[2], &[1., 1.])?;
        assert_eq!(session.run(&[("x", &x)])?[0].to_vec_f32(), vec![3., 4.]);
        if certified {
            let mappings: Vec<_> = session
                .initializer_store()
                .retained_external_mappings()
                .collect();
            assert_eq!(mappings.len(), 1);
            assert_eq!(identity.load(Ordering::Relaxed), mappings[0].identity());
        }
        let x = Tensor::from_f32(&[2], &[5., 6.])?;
        assert_eq!(session.run(&[("x", &x)])?[0].to_vec_f32(), vec![7., 9.]);
    }
    Ok(())
}

#[test]
fn scoped_plugin_admits_external_sources_before_loading_its_library() -> anyhow::Result<()> {
    use crate::{
        Engine, EngineConfig, EngineDecodeBackend, NativeDecodeDevice,
        NativePluginHostArenaCapacities, ResourceLimit,
    };
    use onnx_runtime_loader::proto::onnx;
    let root = tempfile::tempdir()?;
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let mut model = onnx_runtime_loader::proto::decode_model(
        &onnx_runtime_loader::read_model_binary(
            fixture.join("model.onnx.textproto"),
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )?,
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )?;
    const SOURCE_BYTES: u64 = 32 << 20;
    // A valid unused initializer is still a real original file mapping, not
    // merely a predicted tensor size. A sparse file avoids a test payload Vec.
    let weights_path = root.path().join("weights.bin");
    std::fs::File::create(&weights_path)?.set_len(SOURCE_BYTES)?;
    model
        .graph
        .as_mut()
        .unwrap()
        .initializer
        .push(onnx::TensorProto {
            name: "cold_source_admission_weight".into(),
            data_type: 1,
            dims: vec![(SOURCE_BYTES / 4) as i64],
            data_location: 1,
            external_data: [
                ("location", "weights.bin".to_owned()),
                ("offset", "0".to_owned()),
                ("length", SOURCE_BYTES.to_string()),
            ]
            .into_iter()
            .map(|(key, value)| onnx::StringStringEntryProto {
                key: key.into(),
                value,
            })
            .collect(),
            ..Default::default()
        });
    std::fs::write(root.path().join("decoder.onnx"), model.encode_to_vec())?;
    let metadata = std::fs::read_to_string(fixture.join("inference_metadata.yaml"))?
        .replace("artifact: model.onnx.textproto", "artifact: decoder.onnx");
    std::fs::write(root.path().join("inference_metadata.yaml"), metadata)?;
    std::fs::copy(
        fixture.join("tokenizer.json"),
        root.path().join("tokenizer.json"),
    )?;
    // Device configuration validates existence before source planning. This
    // existing invalid image can only fail when actual plugin loading is reached.
    let library = root.path().join("invalid-native-plugin.image");
    std::fs::write(&library, b"not a native dynamic library")?;
    // The loader reports canonical source paths (including the Windows
    // verbatim prefix). Compare file identity using the same canonical form,
    // rather than weakening the typed admission or exact-byte assertions.
    let canonical_weights_path = std::fs::canonicalize(&weights_path)?;
    use crate::NativePluginHostResources::{Arenas, MappedWeights};
    let arenas = Arenas(NativePluginHostArenaCapacities {
        weights: onnx_runtime_ep_api::CapacityRange::exact(64 << 10),
        session_workspace: onnx_runtime_ep_api::CapacityRange::exact(64 << 10),
        step_workspace: onnx_runtime_ep_api::CapacityRange::exact(64 << 10),
    });
    for (resources, host_bytes, expect_source_refusal) in [
        (Some(arenas), 8 << 20, true),
        (Some(arenas), 96 << 20, false),
        (Some(MappedWeights), 8 << 20, true),
        (Some(MappedWeights), 96 << 20, false),
        (None, 8 << 20, false),
    ] {
        let result = Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Plugin {
                    library: library.clone(),
                    registration_name: None,
                    session_options: Default::default(),
                    provider_name: "cold-source-admission-test".into(),
                    require_full_graph: false,
                    dimension_overrides: Vec::new(),
                    plugin_host_resources: resources,
                }),
                limits: ResourceLimits {
                    host_ram_limit: ResourceLimit::Bytes(host_bytes),
                    vram_limit: ResourceLimit::Bytes(128 << 20),
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("invalid library must not load"),
        };
        let refused_source = matches!(error.downcast_ref::<onnx_runtime_loader::LoaderError>(),
            Some(onnx_runtime_loader::LoaderError::ExternalMappingAdmission { path, bytes, .. })
                if path == &canonical_weights_path && *bytes == SOURCE_BYTES);
        if expect_source_refusal {
            assert!(
                refused_source,
                "scoped source must refuse before plugin loading: {error:#}"
            );
            assert!(!format!("{error:#}").contains("initialize native plugin execution provider"));
        } else {
            assert!(
                !refused_source,
                "sufficient scoped headroom or unscoped loading must pass source admission: {error:#}"
            );
            let message = format!("{error:#}");
            let library_boundary = if matches!(resources, Some(Arenas(_))) {
                "load native arena factory from plugin"
            } else {
                "failed to open plugin dynamic library"
            };
            assert!(
                message.contains(library_boundary)
                    && message.contains(&library.display().to_string()),
                "{message}"
            );
        }
    }
    Ok(())
}
