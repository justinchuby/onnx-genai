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
    let (trace, collector) = onnx_runtime_tracer::TraceContext::in_memory();
    for component in set.components.values_mut() {
        component.session.set_trace_context(trace.clone());
        component.trace = Some(trace.clone());
    }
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
    let events = collector.events();
    let component_events = events
        .iter()
        .filter(|event| event.name == "native.component")
        .collect::<Vec<_>>();
    assert_eq!(component_events.len(), 2);
    assert_eq!(
        component_events[0].args.as_ref().unwrap()["component_session"],
        component_events[1].args.as_ref().unwrap()["component_session"]
    );
    for name in [
        "native.input_bridge",
        "native.session",
        "native.output_bridge",
        "MatMul",
    ] {
        assert_eq!(
            events.iter().filter(|event| event.name == name).count(),
            2,
            "both actual component invocations must record {name}"
        );
    }
    let mut run_start = 0;
    for (index, component) in events
        .iter()
        .enumerate()
        .filter(|(_, event)| event.name == "native.component")
    {
        assert_eq!(component.args.as_ref().unwrap()["component"], "projection");
        let end = component.ts + component.dur.unwrap();
        let phases = events[run_start..index]
            .iter()
            .filter(|event| {
                matches!(
                    event.name.as_str(),
                    "native.input_bridge" | "native.session" | "native.output_bridge"
                )
            })
            .collect::<Vec<_>>();
        run_start = index + 1;
        assert_eq!(phases.len(), 3);
        assert_eq!(phases[0].name, "native.input_bridge");
        assert_eq!(phases[1].name, "native.session");
        assert_eq!(phases[2].name, "native.output_bridge");
        assert!(phases[0].ts >= component.ts);
        for pair in phases.windows(2) {
            // Trace timestamps/durations are independently rounded to microseconds.
            assert!(pair[0].ts + pair[0].dur.unwrap() <= pair[1].ts + 1);
        }
        assert!(phases[2].ts + phases[2].dur.unwrap() <= end + 1);
    }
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
