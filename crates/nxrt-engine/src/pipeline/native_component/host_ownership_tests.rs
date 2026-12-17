use super::*;
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{
    LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};

const LIMIT: u64 = 1024 * 1024;
fn loaded() -> anyhow::Result<(
    NativeComponentSet,
    ProcessMemoryManager,
    Arc<LedgerGovernor>,
    tempfile::TempDir,
)> {
    let (set, manager, books, root, _) = loaded_with_memory()?;
    Ok((set, manager, books, root))
}
fn loaded_with_memory() -> anyhow::Result<(
    NativeComponentSet,
    ProcessMemoryManager,
    Arc<LedgerGovernor>,
    tempfile::TempDir,
    CpuBufferMemory,
)> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("opaque.onnx.textproto");
    std::fs::write(
        &path,
        r#"
ir_version: 9
opset_import { domain: "" version: 19 }
graph {
 name: "host_owner"
 node { op_type: "Identity" input: "source" output: "retained" }
 input { name: "source" type { tensor_type { elem_type: 1 shape { dim { dim_param: "width" } } } } }
 output { name: "retained" type { tensor_type { elem_type: 1 shape { dim { dim_param: "width" } } } } }
}
"#,
    )?;
    let manager = ProcessMemoryManager::new()?;
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        LIMIT,
        0,
    )));
    let memory = CpuBufferMemory::governed(&manager, books.clone())?;
    let resources = CpuMemoryResources::default().with_buffer_memory(memory.clone())?;
    let set = NativeComponentSet::load(
        crate::pipeline::native_component::NativeComponentSources::Files {
            models: &BTreeMap::from([("opaque".into(), path)]),
            weights: &crate::keyed_weights::GraphWeightFiles::default(),
        },
        &NativeDecodeDevice::Cpu,
        resources,
        None,
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )?;
    Ok((set, manager, books, root, memory))
}
fn run(set: &mut NativeComponentSet) -> anyhow::Result<Value> {
    let source = Value::from_f32_slice_as(&[3., 5., 7.], &[3], DataType::Float32)?;
    let outputs = set.run_component(
        "opaque",
        &[("source", &source)],
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
        NativeHostInvocationStorage::CompletedReusable,
    )?;
    outputs
        .into_iter()
        .find(|(name, _)| name == "retained")
        .map(|(_, value)| value)
        .context("tiny graph omitted retained output")
}

#[test]
fn ordinary_host_loans_observe_alias_refills_and_detach_retained_outputs() -> anyhow::Result<()> {
    let (mut set, _manager, _books, _root) = loaded()?;
    let source = run(&mut set)?;
    let source_alias = source
        .try_alias_clone()
        .context("Host source must support an owning alias")??;
    let pointer = source.as_raw_bytes()?.as_ptr();
    let copied_inputs = std::rc::Rc::new(std::cell::Cell::new(0));
    let _observer = observe_host_allocations({
        let copied_inputs = copied_inputs.clone();
        move |event| {
            if event.phase == "copied-input" {
                copied_inputs.set(copied_inputs.get() + 1);
            }
        }
    })?;
    let mut execute = |value: &Value| -> anyhow::Result<Value> {
        set.run_component(
            "opaque",
            &[("source", value)],
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
            NativeHostInvocationStorage::CompletedReusable,
        )?
        .into_iter()
        .find(|(name, _)| name == "retained")
        .map(|(_, value)| value)
        .context("tiny graph omitted retained output")
    };
    let previous = execute(&source)?;
    let replacement = Value::from_f32_slice_as(&[11., 13., 17.], &[3], DataType::Float32)?;
    source_alias.copy_from_host(&replacement)?;
    assert_eq!(source.as_raw_bytes()?.as_ptr(), pointer);
    let current = execute(&source)?;
    assert_eq!(
        copied_inputs.get(),
        0,
        "ordinary bridge must not copy inputs"
    );
    assert_eq!(previous.to_vec_f32_lossy()?, [3., 5., 7.]);
    assert_eq!(current.to_vec_f32_lossy()?, [11., 13., 17.]);
    let replacement = Value::from_f32_slice_as(&[19., 23., 29.], &[3], DataType::Float32)?;
    previous.copy_from_host(&replacement)?;
    assert_eq!(source.to_vec_f32_lossy()?, [11., 13., 17.]);
    assert_eq!(current.to_vec_f32_lossy()?, [11., 13., 17.]);
    drop(source_alias);
    drop(source);
    drop(set);
    assert_eq!(previous.to_vec_f32_lossy()?, [19., 23., 29.]);
    assert_eq!(current.to_vec_f32_lossy()?, [11., 13., 17.]);
    Ok(())
}

#[test]
fn private_host_invocations_keep_owned_input_staging() -> anyhow::Result<()> {
    let (mut set, _manager, _books, _root) = loaded()?;
    let source = Value::from_f32_slice_as(&[3., 5., 7.], &[3], DataType::Float32)?;
    let copied_inputs = std::rc::Rc::new(std::cell::Cell::new(0));
    let _observer = observe_host_allocations({
        let copied_inputs = copied_inputs.clone();
        move |event| {
            if event.phase == "copied-input" {
                copied_inputs.set(copied_inputs.get() + 1);
            }
        }
    })?;
    let outputs = set.run_component(
        "opaque",
        &[("source", &source)],
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
        NativeHostInvocationStorage::PrivateScratch,
    )?;
    assert_eq!(copied_inputs.get(), 1);
    assert_eq!(outputs[0].1.to_vec_f32_lossy()?, [3., 5., 7.]);
    Ok(())
}

#[test]
fn real_host_output_keeps_original_provider_funding_after_executor_and_alias_drop()
-> anyhow::Result<()> {
    let (mut set, manager, books, root, memory) = loaded_with_memory()?;
    let output = run(&mut set)?;
    assert_eq!(output.to_vec_f32_lossy()?, [3., 5., 7.]);
    assert_eq!(set.run_count, 1);
    let alias = output
        .try_alias_clone()
        .context("external owning Host output must support a zero-copy alias")??;
    let used = books.used(Tier::Host);
    assert!(used >= 12);
    assert_eq!(manager.process_used(Tier::Host), used);
    drop(output);
    drop(set);
    drop(root);
    assert_eq!(alias.to_vec_f32_lossy()?, [3., 5., 7.]);
    let idle = memory.retained_bytes();
    assert_eq!(books.used(Tier::Host), 12 + idle);
    assert_eq!(manager.process_used(Tier::Host), 12 + idle);
    assert_eq!(memory.trim_idle(u64::MAX)?, idle);
    assert_eq!(alias.to_vec_f32_lossy()?, [3., 5., 7.]);
    assert_eq!(books.used(Tier::Host), 12);
    assert_eq!(manager.process_used(Tier::Host), 12);
    drop(alias);
    assert_eq!(books.used(Tier::Host), 12);
    assert_eq!(manager.process_used(Tier::Host), 12);
    assert_eq!(memory.retained_bytes(), 12);
    assert_eq!(memory.trim_idle(u64::MAX)?, 12);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot()?.allocations.is_empty());
    Ok(())
}

#[test]
fn host_allocation_refusal_reports_admission_cause_and_retries_same_executor() -> anyhow::Result<()>
{
    let (mut set, manager, books, _root) = loaded()?;
    let allocator = set.components["opaque"].session.host_tensor_allocator()?;
    let blocker = allocator.array::<u8>(usize::try_from(books.available(Tier::Host))?)?;
    let error = run(&mut set)
        .err()
        .expect("exhausted Host allocation must fail");
    let message = format!("{error:#}");
    assert!(
        message.contains("native workflow component 'opaque' failed to run"),
        "{message}"
    );
    assert!(
        message.contains("cannot reserve")
            && message.contains("already leased")
            && message.contains("raise the"),
        "allocation refusal must retain its resource/admission cause and remedy: {message}"
    );
    assert_eq!(
        set.run_count, 0,
        "a failed invocation must not be counted as completed"
    );
    drop(blocker);
    let output = run(&mut set)?;
    assert_eq!(output.to_vec_f32_lossy()?, [3., 5., 7.]);
    assert_eq!(set.run_count, 1);
    drop(output);
    drop(allocator);
    drop(set);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot()?.allocations.is_empty());
    Ok(())
}

#[test]
fn host_strided_output_gathers_through_its_original_allocator_and_retains_it() -> anyhow::Result<()>
{
    let (set, manager, books, _root, memory) = loaded_with_memory()?;
    let allocator = set.components["opaque"].session.host_tensor_allocator()?;
    let mut tensor = allocator.from_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.])?;
    tensor.layout = onnx_runtime_ir::TensorLayout::strided(vec![1, 2]);
    let output = native_tensor_to_value("opaque", "strided", tensor)?;
    assert_eq!(output.to_vec_f32_lossy()?, [1., 3., 5., 2., 4., 6.]);
    drop(allocator);
    drop(set);
    assert_eq!(books.used(Tier::Host), 48);
    assert_eq!(manager.process_used(Tier::Host), 48);
    assert_eq!(memory.retained_bytes(), 24);
    assert_eq!(memory.trim_idle(u64::MAX)?, 24);
    assert_eq!(output.to_vec_f32_lossy()?, [1., 3., 5., 2., 4., 6.]);
    assert_eq!(books.used(Tier::Host), 24);
    assert_eq!(manager.process_used(Tier::Host), 24);
    drop(output);
    assert_eq!(books.used(Tier::Host), 24);
    assert_eq!(manager.process_used(Tier::Host), 24);
    assert_eq!(memory.retained_bytes(), 24);
    assert_eq!(memory.trim_idle(u64::MAX)?, 24);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot()?.allocations.is_empty());
    Ok(())
}

#[test]
fn host_output_rejects_noncanonical_bool_bits_before_exposing_a_typed_value() -> anyhow::Result<()>
{
    let (set, manager, books, _root) = loaded()?;
    let allocator = set.components["opaque"].session.host_tensor_allocator()?;
    let tensor = allocator.from_raw(IrDataType::Bool, vec![1], &[2])?;
    let error = native_tensor_to_value("opaque", "invalid.bool", tensor)
        .err()
        .expect("noncanonical Bool output must fail");
    assert!(format!("{error:#}").contains("output 'invalid.bool' has invalid Bool bits"));
    drop(allocator);
    drop(set);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot()?.allocations.is_empty());
    Ok(())
}

#[test]
fn readonly_import_output_is_copied_before_value_refill_and_keeps_actual_funding()
-> anyhow::Result<()> {
    let (set, manager, books, _root) = loaded()?;
    let memory = CpuBufferMemory::governed(&manager, books.clone())?;
    let cpu: Arc<dyn onnx_runtime_ep_api::ExecutionProvider> = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default().with_buffer_memory(memory)?,
        )?,
    );
    let source = Arc::new(vec![3.0f32, 5.0, 7.0]);
    // SAFETY: the Arc guard owns these initialized aligned f32 values for the
    // borrowed tensor's entire lifetime. The borrowed buffer is read-only.
    let buffer = unsafe {
        onnx_runtime_ep_api::DeviceBuffer::from_borrowed_parts(
            source.as_ptr().cast_mut().cast(),
            cpu.device_id(),
            12,
            std::mem::align_of::<f32>(),
        )
    };
    let tensor = Tensor::from_borrowed_parts_with_guard(
        cpu,
        IrDataType::Float32,
        vec![3],
        onnx_runtime_ir::TensorLayout::default(),
        buffer,
        Box::new(source.clone()),
    );
    let output = native_tensor_to_value("opaque", "readonly", tensor)?;
    assert_eq!(books.used(Tier::Host), 12);
    let replacement = Value::from_f32_slice_as(&[11., 13., 17.], &[3], DataType::Float32)?;
    output.copy_from_host(&replacement)?;
    assert_eq!(
        source.as_slice(),
        &[3., 5., 7.],
        "Value refill cannot write through a readonly Tensor import"
    );
    assert_eq!(output.to_vec_f32_lossy()?, [11., 13., 17.]);
    drop(source);
    drop(replacement);
    drop(set);
    assert_eq!(books.used(Tier::Host), 12);
    assert_eq!(manager.process_used(Tier::Host), 12);
    drop(output);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot()?.allocations.is_empty());
    Ok(())
}
