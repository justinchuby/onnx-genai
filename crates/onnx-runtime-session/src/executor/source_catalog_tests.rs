//! Loader-to-kernel certification through the common cold executor boundary.
use super::*;
use onnx_runtime_ep_api::{EpConfig, KernelMatch, resources::*, sources::ResourceMappingAdmission};
use onnx_runtime_ir::DeviceId;
use onnx_runtime_memory_api::DeviceKey;
use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
use prost::Message;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Probe {
    inner: Arc<onnx_runtime_ep_cpu::CpuExecutionProvider>,
    original: Arc<ExecutionResources>,
    prior: onnx_runtime_loader::RetainedExternalMapping,
    certified: bool,
    calls: Arc<AtomicUsize>,
}
struct ProbeKernel {
    inner: Box<dyn Kernel>,
    original: Arc<ExecutionResources>,
    prior: onnx_runtime_loader::RetainedExternalMapping,
    certified: bool,
    calls: Arc<AtomicUsize>,
}
impl Kernel for ProbeKernel {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> onnx_runtime_ep_api::Result<()> {
        panic!("source probe requires runtime context")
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
            assert!(
                self.original.input_source(&inputs[1])?.is_none(),
                "cold preparation must not mutate caller's Arc"
            );
        }
        let shape = [1];
        let strides = [1];
        let prior = TensorView::new(
            DevicePtr(self.prior.bytes().as_ptr().cast()),
            DataType::Uint8,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_backing(TensorBacking::ExternalMmap(ExternalMmapRegion {
            mapping_id: self.prior.identity(),
            offset: 0,
            len: 1,
        }));
        assert!(
            context.input_source(&prior)?.is_some(),
            "preexisting catalog must survive merge"
        );
        assert!(self.original.input_source(&prior)?.is_some());
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.execute_in_context(inputs, outputs, context)
    }
}
impl ExecutionProvider for Probe {
    fn name(&self) -> &str {
        "loaded source probe"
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
    fn synchronous_host_workspace(
        &self,
    ) -> Option<&dyn onnx_runtime_ep_api::SynchronousHostWorkspace> {
        self.inner.synchronous_host_workspace()
    }
    fn supports_overridable_initializer_inputs(&self) -> bool {
        true
    }
    fn host_payload_funding(&self) -> Option<onnx_runtime_ep_api::HostPayloadFunding> {
        self.inner.host_payload_funding()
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
            original: self.original.clone(),
            prior: self.prior.clone(),
            certified: self.certified,
            calls: self.calls.clone(),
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
struct Files(std::path::PathBuf);
impl Files {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "nxrt-loaded-catalog-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn model(&self, overridable: bool) -> std::path::PathBuf {
        self.model_at_offset(overridable, 64)
    }
    fn model_at_offset(&self, overridable: bool, offset: usize) -> std::path::PathBuf {
        let weights = self.0.join("weights.bin");
        let mut bytes = vec![0; offset];
        bytes.extend(2_f32.to_le_bytes());
        bytes.extend(3_f32.to_le_bytes());
        std::fs::write(&weights, bytes).unwrap();
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 17);
        let x = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(2)]);
        let w = graph.create_named_value("w", DataType::Float32, vec![Dim::Static(2)]);
        let y = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(2)]);
        graph.add_input(x);
        if overridable {
            graph.add_input(w);
        }
        graph.initializers.insert(
            w,
            WeightRef::Inline(Arc::new(onnx_runtime_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [2_f32.to_le_bytes(), 3_f32.to_le_bytes()].concat(),
            ))),
        );
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![y]));
        graph.add_output(y);
        let path = self.0.join("model.onnx");
        let mut model =
            onnx_runtime_loader::encode_model_proto(&onnx_runtime_loader::Model::new(&graph))
                .unwrap();
        let initializer = &mut model.graph.as_mut().unwrap().initializer[0];
        initializer.raw_data.clear();
        initializer.data_location = 1; // ONNX TensorProto.DataLocation.EXTERNAL.
        let offset = offset.to_string();
        initializer.external_data = [
            ("location", "weights.bin"),
            ("offset", offset.as_str()),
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
        std::fs::write(&path, model.encode_to_vec()).unwrap();
        path
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn cpu(manager: &ProcessMemoryManager) -> Arc<onnx_runtime_ep_cpu::CpuExecutionProvider> {
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(manager, books).unwrap();
    Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
            onnx_runtime_ep_cpu::CpuMemoryResources::default()
                .with_buffer_memory(memory)
                .unwrap(),
        )
        .unwrap(),
    )
}
#[test]
fn serialized_external_model_merges_sources_and_never_certifies_mutable_overrides() {
    for overridable in [false, true] {
        let files = Files::new();
        let path = files.model(overridable);
        let manager = ProcessMemoryManager::new().unwrap();
        let inner = cpu(&manager);
        let domain = inner.resource_domain().unwrap().clone();
        let admission = Arc::new(
            ResourceMappingAdmission::new(domain.funding(DeviceKey::HOST).unwrap()).unwrap(),
        );
        let prior_path = files.0.join("prior.bin");
        std::fs::write(&prior_path, [7_u8; 8]).unwrap();
        let mut store = WeightStore::with_mapping_admission(admission.clone());
        store.map_external(&prior_path).unwrap();
        let prior = store.retained_external_mappings().next().unwrap();
        let original = Arc::new(
            ExecutionResources::new(domain, vec![])
                .unwrap()
                .with_initializer_sources(store.retained_external_mappings())
                .unwrap(),
        );
        drop(store);
        let calls = Arc::new(AtomicUsize::new(0));
        let provider = Arc::new(Probe {
            inner,
            original: original.clone(),
            prior,
            certified: !overridable,
            calls: calls.clone(),
        });
        let mut session = crate::InferenceSession::builder()
            .model(&path)
            .execution_provider(provider.clone())
            .execution_resources(original.clone())
            .external_weight_mapping_admission(admission)
            .option("optimization", "none")
            .build()
            .unwrap();
        let x = Tensor::from_f32(&[2], &[1., 1.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            vec![3., 4.]
        );
        let x2 = Tensor::from_f32(&[2], &[2., 2.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x2)]).unwrap()[0].to_vec_f32(),
            vec![4., 5.]
        );
        if overridable {
            let w = Tensor::from_f32(&[2], &[9., 10.]).unwrap();
            assert_eq!(
                session.run(&[("x", &x), ("w", &w)]).unwrap()[0].to_vec_f32(),
                vec![10., 11.]
            );
        }
        assert_eq!(
            calls.load(Ordering::Relaxed),
            if overridable { 3 } else { 2 }
        );
        let foreign = cpu(&manager);
        let foreign_admission = Arc::new(
            ResourceMappingAdmission::new(
                foreign
                    .resource_domain()
                    .unwrap()
                    .funding(DeviceKey::HOST)
                    .unwrap(),
            )
            .unwrap(),
        );
        let failed = crate::InferenceSession::builder()
            .model(&path)
            .execution_provider(provider)
            .execution_resources(original)
            .external_weight_mapping_admission(foreign_admission)
            .option("optimization", "none")
            .build();
        let Err(error) = failed else {
            panic!("foreign mapping domain must fail at cold preparation");
        };
        let error = error.to_string();
        assert!(
            error.contains("another model domain") && error.contains("ResourceMappingAdmission"),
            "{error}"
        );
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            vec![3., 4.]
        );
    }
}

#[test]
fn temporary_arena_certifies_only_original_mapped_initializer_aliases() {
    for offset in [64, 65] {
        let files = Files::new();
        let path = files.model_at_offset(false, offset);
        let manager = ProcessMemoryManager::new().unwrap();
        let inner = cpu(&manager);
        let domain = inner.resource_domain().unwrap().clone();
        let funding = domain.funding(DeviceKey::HOST).unwrap();
        let admission = Arc::new(ResourceMappingAdmission::new(funding.clone()).unwrap());
        let prior_path = files.0.join("prior.bin");
        std::fs::write(&prior_path, [7_u8; 8]).unwrap();
        let mut store = WeightStore::with_mapping_admission(admission.clone());
        store.map_external(&prior_path).unwrap();
        let prior = store.retained_external_mappings().next().unwrap();
        let original = Arc::new(
            ExecutionResources::new(domain, vec![])
                .unwrap()
                .with_initializer_sources(store.retained_external_mappings())
                .unwrap(),
        );
        drop(store);
        let calls = Arc::new(AtomicUsize::new(0));
        let provider = Arc::new(Probe {
            inner,
            original: original.clone(),
            prior,
            certified: offset == 64,
            calls: calls.clone(),
        });
        let mut session = crate::InferenceSession::builder()
            .model(&path)
            .execution_provider(provider)
            .execution_resources(original)
            .external_weight_mapping_admission(admission)
            .option("optimization", "none")
            .build()
            .unwrap();
        let w = *session
            .exec
            .graph
            .initializers
            .keys()
            .find(|&&value| session.exec.graph.value(value).name.as_deref() == Some("w"))
            .unwrap();
        let original_bytes = session
            .exec
            .weights
            .bytes(&session.exec.graph.initializers[&w])
            .unwrap();
        let mapped_pointer = original_bytes.as_ptr() as usize;
        let initial_pointer = session.exec.buffers[&w].as_ptr() as usize;
        assert_eq!(
            session.exec.buffers[&w].is_borrowed(),
            offset == 64,
            "unaligned f32 source requires an actual owned copy"
        );
        assert_eq!(initial_pointer == mapped_pointer, offset == 64);
        let x = Tensor::from_f32(&[2], &[1., 1.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            vec![3., 4.]
        );
        let ticket = session.begin_temporary_host_arena(&funding, 1).unwrap();
        assert!(
            session.exec.buffers[&w].is_borrowed(),
            "temporary storage aliases even an owned copy"
        );
        assert_eq!(session.exec.buffers[&w].as_ptr() as usize, initial_pointer);
        let x = Tensor::from_f32(&[2], &[4., 5.]).unwrap();
        let input = crate::HostTensorRef::new(DataType::Float32, &[2], x.as_bytes()).unwrap();
        let output = session
            .run_in_temporary_host_arena(&ticket, &[("x", input)])
            .unwrap();
        assert_eq!(output[0].to_vec_f32(), vec![6., 8.]);
        drop(output);
        session.finish_temporary_host_arena(ticket).unwrap();
        assert_eq!(session.exec.buffers[&w].as_ptr() as usize, initial_pointer);
        assert_eq!(session.exec.buffers[&w].is_borrowed(), offset == 64);
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            vec![6., 8.]
        );
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }
}
