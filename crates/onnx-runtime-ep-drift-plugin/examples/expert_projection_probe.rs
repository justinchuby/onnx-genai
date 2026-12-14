use std::{io::Write, path::PathBuf, sync::Arc, time::Instant};

use anyhow::Context as _;
use onnx_runtime_ep_api::{
    ExecutionProvider as _, resources::ExecutionResources, sources::ResourceMappingAdmission,
};
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, WeightRef, static_shape};
use onnx_runtime_memory_api::DeviceKey;
use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};

fn main() -> anyhow::Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [model, offset, plugin, output] = args.as_slice() else {
        anyhow::bail!("usage: expert_projection_probe GGUF BANK_OFFSET PLUGIN OUTPUT");
    };
    let path = PathBuf::from(model);
    let offset: usize = offset.parse().context("parse GGUF bank offset")?;
    let (k, columns, experts, selections) = (2048, 512, 256, 8);
    let length = k * columns * experts / 256 * 144;
    let manager = ProcessMemoryManager::new()?;
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        32_u64 << 30,
        0,
    )));
    let memory = CpuBufferMemory::governed(&manager, books)?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        CpuMemoryResources::default().with_buffer_memory(memory)?,
    )?);
    let domain = cpu.resource_domain().context("governed Host domain")?;
    let mapping = Arc::new(ResourceMappingAdmission::new(
        domain.funding(DeviceKey::HOST)?,
    )?);
    let mut store = onnx_runtime_loader::WeightStore::with_mapping_admission(mapping);
    store.map_external(&path)?;

    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, k]));
    let weights = graph.create_named_value("weights", DataType::Uint8, static_shape([length]));
    graph.set_initializer(
        weights,
        WeightRef::External {
            path,
            offset,
            length,
            dtype: DataType::Uint8,
            dims: vec![length],
        },
    );
    let ids = graph.create_named_value("ids", DataType::Int64, static_shape([1, selections]));
    let decoded = graph.create_value(DataType::Float32, static_shape([experts, columns, k]));
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        static_shape([1, selections, columns]),
    );
    graph.add_input(x);
    graph.add_input(ids);
    graph.add_output(y);
    let mut decode = Node::new(
        NodeId(0),
        "DequantizePacked",
        vec![Some(weights)],
        vec![decoded],
    );
    decode
        .attributes
        .insert("format".into(), Attribute::String(b"gguf:q4_k".to_vec()));
    decode.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![experts as i64, columns as i64, k as i64]),
    );
    graph.insert_node(decode);
    let mut projection = Node::new(
        NodeId(0),
        "GroupedMatMul",
        vec![Some(x), Some(decoded), Some(ids)],
        vec![y],
    );
    projection
        .attributes
        .insert("transB".into(), Attribute::Int(1));
    graph.insert_node(projection);
    let provider = Arc::new(PluginExecutionProvider::new(
        onnx_runtime_session::plugin_interop::NativePluginSpec::host(
            PathBuf::from(plugin),
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            onnx_runtime_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        cpu.clone(),
    )?);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(store))
        .execution_provider(provider)
        .execution_resources(Arc::new(ExecutionResources::new(domain.clone(), vec![])?))
        .build()?;
    anyhow::ensure!(
        session.graph().nodes.len() == 1
            && session
                .graph()
                .nodes
                .values()
                .all(onnx_runtime_session::plugin_interop::is_plugin_fused_node),
        "projection did not compile as one Drift partition"
    );
    let activation = (0..k)
        .map(|i| (((i * 131) % 257) as f32 - 128.) / 256.)
        .collect::<Vec<_>>();
    let routes = [1_i64, 23, 41, 67, 101, 137, 193, 251]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect::<Vec<_>>();
    let x = Tensor::from_f32(&[1, k], &activation)?;
    let ids = Tensor::from_raw(DataType::Int64, vec![1, selections], &routes)?;
    let inputs = [("x", &x), ("ids", &ids)];
    let mut elapsed = Vec::with_capacity(100);
    let mut values = Vec::new();
    for iteration in 0..110 {
        let start = Instant::now();
        let result = session.run(&inputs)?;
        let micros = start.elapsed().as_secs_f64() * 1e6;
        if iteration >= 10 {
            elapsed.push(micros);
        }
        if iteration == 109 {
            values = result[0].to_vec_f32();
        }
    }
    anyhow::ensure!(
        values.len() == selections * columns && values.iter().all(|v| v.is_finite()),
        "unexpected output geometry or nonfinite projection"
    );
    let mut file = std::io::BufWriter::new(std::fs::File::create(output)?);
    file.write_all(
        &values
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    file.flush()?;
    elapsed.sort_unstable_by(f64::total_cmp);
    println!(
        "synchronized_us p10={:.3} p50={:.3} p90={:.3}",
        elapsed[10], elapsed[50], elapsed[90]
    );
    Ok(())
}
