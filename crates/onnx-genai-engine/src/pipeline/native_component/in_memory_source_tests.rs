//! Actual Native component execution from IR plus original keyed weights.
use super::*;
use onnx_runtime_ir::{Graph, Node, NodeId, WeightRef, static_shape};

fn graph(shape: [usize; 2]) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert("".into(), 21);
    let x = graph.create_named_value("x", IrDataType::Float32, static_shape([1, 3]));
    let w = graph.create_named_value("w", IrDataType::Float32, static_shape(shape));
    let y = graph.create_named_value("y", IrDataType::Float32, static_shape([1, 2]));
    graph.add_input(x);
    graph.set_initializer(
        w,
        WeightRef::Unresolved {
            dtype: IrDataType::Float32,
            dims: shape.to_vec(),
        },
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    graph.add_output(y);
    graph
}
fn weights(path: &Path) -> anyhow::Result<onnx_runtime_session::KeyedWeightFile> {
    let mut header = br#"{"source":{"dtype":"F32","shape":[3,2],"data_offsets":[0,24]}}"#.to_vec();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut data = (header.len() as u64).to_le_bytes().to_vec();
    data.extend(header);
    data.extend((1..=6).flat_map(|n| (n as f32).to_le_bytes()));
    std::fs::write(path, data)?;
    Ok(onnx_runtime_session::KeyedWeightFile::safetensors(path).rename("source", "w"))
}
fn load(models: &BTreeMap<String, NativeComponentGraph>) -> anyhow::Result<NativeComponentSet> {
    NativeComponentSet::load(
        NativeComponentSources::KeyedGraphs(models),
        &NativeDecodeDevice::Cpu,
        onnx_runtime_ep_cpu::CpuMemoryResources::default(),
        None,
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )
}
#[test]
fn keyed_component_runs_without_onnx_and_recovers_after_bad_source_geometry() -> anyhow::Result<()>
{
    let root = tempfile::tempdir()?;
    let source = weights(&root.path().join("weights.safetensors"))?;
    let wrong = BTreeMap::from([(
        "projection".into(),
        NativeComponentGraph {
            graph: graph([2, 3]),
            weights: vec![source.clone()],
        },
    )]);
    let error = load(&wrong)
        .err()
        .context("wrong keyed source dimensions must be rejected")?;
    assert!(format!("{error:#}").contains("projection"), "{error:#}");
    let models = BTreeMap::from([(
        "projection".into(),
        NativeComponentGraph {
            graph: graph([3, 2]),
            weights: vec![source],
        },
    )]);
    let mut set = load(&models)?;
    for (input, expected) in [([1., 2., 3.], [22., 28.]), ([3., 2., 1.], [14., 20.])] {
        let input = Value::from_f32_slice_as(&input, &[1, 3], DataType::Float32)?;
        let output = set.run_component(
            "projection",
            &[("x", &input)],
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
            NativeHostInvocationStorage::CompletedReusable,
        )?;
        let output = output
            .into_iter()
            .find(|(name, _)| name == "y")
            .context("actual Native projection omitted y")?
            .1;
        assert_eq!(output.to_vec_f32_lossy()?, expected);
    }
    assert_eq!(set.run_count(), 2);
    assert!(!root.path().join("model.onnx").exists());
    Ok(())
}

impl NativeComponentSet {
    pub(crate) fn inspect_sessions(
        &self,
        inspect: &mut dyn FnMut(&str, &onnx_runtime_session::InferenceSession),
    ) {
        for (name, component) in &self.components {
            inspect(name, &component.session);
        }
    }
}
