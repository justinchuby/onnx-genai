use super::*;
use nxrt_ir::{Attribute, Dim, Graph, Node, NodeId};
use nxrt_loader::WeightStore;
use std::sync::Arc;

#[cfg(feature = "cuda")]
#[test]
#[cfg_attr(not(feature = "gpu-tests"), ignore = "requires a CUDA device")]
fn cuda_verify_sibling_preserves_logical_narrow_attention() {
    use nxrt_ir::{Shape, static_shape};

    const WIDTH: usize = 64;

    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let past = graph.intern_symbol("past");
        let total = graph.intern_symbol("total");
        let shape = |time| vec![Dim::Static(1), Dim::Static(1), time, Dim::Static(WIDTH)];
        let one = shape(Dim::Static(1));
        let q = graph.create_named_value("q", DataType::Float32, one.clone());
        graph.add_input(q);
        let mask = graph.create_named_value("mask", DataType::Bool, vec![Dim::from(total)]);
        graph.add_input(mask);
        let cast = |graph: &mut Graph, input, output| {
            let mut node = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
            node.attributes.insert(
                "to".into(),
                Attribute::Int(graph.value(output).dtype() as i64),
            );
            graph.insert_node(node);
        };
        let widen = |graph: &mut Graph, name, dims: Shape| {
            let input = graph.create_named_value(name, dtype, dims.clone());
            graph.add_input(input);
            let wide = graph.create_value(DataType::Float32, dims);
            cast(graph, input, wide);
            wide
        };
        let k = widen(&mut graph, "k", one.clone());
        let v = widen(&mut graph, "v", one.clone());
        let pk = widen(&mut graph, "pk", shape(Dim::from(past)));
        let pv = widen(&mut graph, "pv", shape(Dim::from(past)));
        let y = graph.create_named_value("y", DataType::Float32, one);
        let present = shape(Dim::from(total));
        let wide_k = graph.create_value(DataType::Float32, present.clone());
        let wide_v = graph.create_value(DataType::Float32, present.clone());
        graph.insert_node(Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v), Some(mask), Some(pk), Some(pv)],
            vec![y, wide_k, wide_v],
        ));
        graph.add_output(y);
        for (name, wide) in [("present_k", wide_k), ("present_v", wide_v)] {
            let narrow = graph.create_named_value(name, dtype, present.clone());
            cast(&mut graph, wide, narrow);
            graph.add_output(narrow);
        }
        let mut observed = graph.clone();
        let extent = observed.create_named_value("extent", DataType::Int64, static_shape([4]));
        observed.insert_node(Node::new(
            NodeId(0),
            "Shape",
            vec![Some(wide_v)],
            vec![extent],
        ));
        observed.add_output(extent);
        let size = observed.create_named_value("size", DataType::Int64, static_shape([]));
        observed.insert_node(Node::new(NodeId(0), "Size", vec![Some(wide_v)], vec![size]));
        observed.add_output(size);

        let provider =
            Arc::new(nxrt_ep_cuda::CudaExecutionProvider::new(0).expect("initialize CUDA"));
        let build = |graph| {
            session_build::build(
                graph,
                Arc::new(WeightStore::new()),
                provider.clone(),
                None,
                None,
                &Default::default(),
            )
            .unwrap()
        };
        let primary = crate::session_plan::SessionPlan::Selected(build(graph));
        let uses_storage_attention = |graph: &Graph| {
            graph.nodes().iter().any(|(_, node)| {
                node.domain() == nxrt_ir::RUNTIME_DOMAIN
                    && node.op_type == nxrt_ir::storage_attention::OP
            })
        };
        assert!(uses_storage_attention(primary.graph()));
        let mut sibling =
            session_build::build_verify_sibling(&primary, Default::default(), None).unwrap();
        assert!(uses_storage_attention(sibling.graph()));
        let mut observed = build(observed);
        assert!(!uses_storage_attention(observed.graph()));

        let narrow = |rows: &[f32]| {
            let bytes: Vec<_> = rows
                .iter()
                .flat_map(|&value| {
                    let bits = if dtype == DataType::Float16 {
                        half::f16::from_f32(value).to_bits()
                    } else {
                        half::bf16::from_f32(value).to_bits()
                    };
                    std::iter::repeat_n(bits.to_ne_bytes(), WIDTH).flatten()
                })
                .collect();
            Tensor::from_raw(dtype, vec![1, 1, rows.len(), WIDTH], &bytes).unwrap()
        };
        let q = Tensor::from_f32(&[1, 1, 1, WIDTH], &[0.; WIDTH]).unwrap();
        let mask = Tensor::from_raw(DataType::Bool, vec![3], &[1, 0, 1]).unwrap();
        let k = narrow(&[3.]);
        let v = narrow(&[6.]);
        let pk = narrow(&[1., 2.]);
        let pv = narrow(&[2., 100.]);
        let expected = [(1, narrow(&[1., 2., 3.])), (2, narrow(&[2., 100., 6.]))];
        let inputs = [
            ("q", &q),
            ("mask", &mask),
            ("k", &k),
            ("v", &v),
            ("pk", &pk),
            ("pv", &pv),
        ];
        let out = sibling.run(&inputs).unwrap();
        assert_eq!(out[0].to_vec_f32(), vec![4.; WIDTH]);
        for (index, tensor) in &expected {
            assert_eq!(out[*index].shape, tensor.shape);
            assert_eq!(out[*index].as_bytes(), tensor.as_bytes());
        }

        let mut bound = observed
            .allocate_device_output_binding(
                "present_v".into(),
                dtype,
                vec![1, 1, 8, WIDTH],
                vec![1, 1, 3, WIDTH],
            )
            .unwrap();
        let poison = narrow(&[f32::NAN; 8]);
        bound.write_bytes(0, poison.as_bytes()).unwrap();
        let bound_out = observed
            .run_with_device_bindings(&inputs, std::slice::from_mut(&mut bound))
            .unwrap();
        assert_eq!(bound_out[0].as_ref().unwrap().as_bytes(), out[0].as_bytes());
        assert_eq!(bound_out[1].as_ref().unwrap().as_bytes(), out[1].as_bytes());
        assert!(bound_out[2].is_none());
        let valid_bytes = out[2].as_bytes();
        let actual = bound.read_bytes().unwrap();
        assert_eq!(&actual[..valid_bytes.len()], valid_bytes);
        assert_eq!(
            &actual[valid_bytes.len()..],
            &poison.as_bytes()[valid_bytes.len()..]
        );
        assert_eq!(
            bound_out[3].as_ref().unwrap().to_vec_i64(),
            vec![1, 1, 3, WIDTH as i64]
        );
        assert_eq!(
            bound_out[4].as_ref().unwrap().to_vec_i64(),
            vec![3 * WIDTH as i64]
        );
    }
}

fn recurrent_state_graph() -> Graph {
    use nxrt_ir::{Dim, static_shape};
    const W: usize = 3;

    let mut body = Graph::new();
    body.set_opset_import(String::new(), 17);
    let state = body.create_named_value("state", DataType::Float32, static_shape([W]));
    let scan_in = body.create_named_value("scan_in", DataType::Float32, static_shape([W]));
    body.add_input(state);
    body.add_input(scan_in);
    let present = body.create_named_value("present", DataType::Float32, static_shape([W]));
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(state), Some(scan_in)],
        vec![present],
    ));
    let y = body.create_named_value("y", DataType::Float32, static_shape([W]));
    body.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(present), Some(scan_in)],
        vec![y],
    ));
    body.add_output(present);
    body.add_output(y);

    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let seq = g.intern_symbol("seq");
    let past_state = g.create_named_value("past_state", DataType::Float32, static_shape([W]));
    g.add_input(past_state);
    let x = g.create_named_value("x", DataType::Float32, vec![Dim::from(seq), Dim::Static(W)]);
    g.add_input(x);
    let present_state = g.create_named_value("present_state", DataType::Float32, static_shape([W]));
    let scan_out = g.create_named_value(
        "scan_out",
        DataType::Float32,
        vec![Dim::from(seq), Dim::Static(W)],
    );
    let mut scan = Node::new(
        NodeId(0),
        "Scan",
        vec![Some(past_state), Some(x)],
        vec![present_state, scan_out],
    );
    scan.attributes
        .insert("num_scan_inputs".to_string(), Attribute::Int(1));
    let scan_id = g.insert_node(scan);
    g.set_subgraph(scan_id, "body", body);
    g.add_output(present_state);
    g.add_output(scan_out);
    g
}

fn build_main_exec(graph: Graph) -> crate::session_plan::SessionPlan {
    crate::session_plan::SessionPlan::Selected(
        crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            session_build::auto_detect_cpu_ep().unwrap(),
            None,
            None,
            &Default::default(),
        )
        .unwrap(),
    )
}

/// Guard #1: N single-token decode steps through the Scan child-session plan
/// vs. the decode-inline plan produce byte-identical per-token outputs AND an
/// identical final recurrent state — the primary semantics-preservation proof.
#[test]
fn decode_inline_sibling_is_byte_exact_with_scan_and_preserves_state() {
    const W: usize = 3;
    let mut main = build_main_exec(recurrent_state_graph());
    let mut sib = session_build::build_decode_inline_sibling(&main, Default::default(), None)
        .unwrap()
        .expect("recurrent single-trip Scan must yield a decode-inline sibling");

    // The sibling is a distinct plan with the Scan lowered away.
    assert!(
        !sib.graph().nodes().iter().any(|(_, n)| n.op_type == "Scan"),
        "decode-inline sibling must have no Scan node"
    );

    let mut state_main = vec![0f32; W];
    let mut state_sib = vec![0f32; W];
    for step in 0..6usize {
        let xk: Vec<f32> = (0..W).map(|i| (step * W + i) as f32 + 1.0).collect();
        let x = Tensor::from_f32(&[1, W], &xk).unwrap();

        let past_m = Tensor::from_f32(&[W], &state_main).unwrap();
        let out_m = main.run(&[("past_state", &past_m), ("x", &x)]).unwrap();
        let past_s = Tensor::from_f32(&[W], &state_sib).unwrap();
        let out_s = sib.run(&[("past_state", &past_s), ("x", &x)]).unwrap();

        assert_eq!(out_m.len(), out_s.len());
        for (idx, (tm, ts)) in out_m.iter().zip(&out_s).enumerate() {
            assert_eq!(
                tm.as_bytes(),
                ts.as_bytes(),
                "output #{idx} diverged at decode step {step}"
            );
        }
        state_main = out_m[0].to_vec_f32();
        state_sib = out_s[0].to_vec_f32();
    }
    assert_eq!(
        state_main, state_sib,
        "final recurrent state must be identical across the two plans"
    );
}

/// Guard #3: the decode-inline exec binds the identical persistent state device
/// buffer the main exec wrote at the prefill→decode hand-off. A multi-token
/// prefill runs on the main (Scan) exec into an in-place `past_state ==
/// present_state` device binding; single-token decode steps then run on the
/// decode-inline sibling against that same binding. The result must match an
/// all-main-exec reference bit-for-bit, proving continuity (design §3).
#[test]
fn decode_inline_sibling_preserves_persistent_state_across_prefill_handoff() {
    const W: usize = 3;
    let prefill: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 tokens × W
    let decode_steps: [[f32; W]; 4] = [
        [0.5, 1.5, 2.5],
        [1.0, 1.0, 1.0],
        [2.0, 0.0, -1.0],
        [3.5, 2.5, 1.5],
    ];

    // Reference: every step on the main (Scan) exec, in-place device state.
    let reference_states = {
        let mut main = build_main_exec(recurrent_state_graph());
        let mut binding = main
            .allocate_device_binding(
                "past_state".into(),
                Some("present_state".into()),
                DataType::Float32,
                vec![W],
                vec![W],
            )
            .unwrap();
        binding.write_bytes(0, &[0u8; W * 4]).unwrap();
        let x0 = Tensor::from_f32(&[prefill.len() / W, W], &prefill).unwrap();
        main.run_with_device_bindings(&[("x", &x0)], std::slice::from_mut(&mut binding))
            .unwrap();
        let mut states = Vec::new();
        for step in &decode_steps {
            let x = Tensor::from_f32(&[1, W], step).unwrap();
            main.run_with_device_bindings(&[("x", &x)], std::slice::from_mut(&mut binding))
                .unwrap();
            states.push(binding.read_bytes().unwrap());
        }
        states
    };

    // Handoff: prefill on main, decode on the sibling — same persistent buffer.
    let mut main = build_main_exec(recurrent_state_graph());
    let mut sib = session_build::build_decode_inline_sibling(&main, Default::default(), None)
        .unwrap()
        .unwrap();
    let mut binding = main
        .allocate_device_binding(
            "past_state".into(),
            Some("present_state".into()),
            DataType::Float32,
            vec![W],
            vec![W],
        )
        .unwrap();
    binding.write_bytes(0, &[0u8; W * 4]).unwrap();
    let ptr_before = binding.device_ptr();
    let x0 = Tensor::from_f32(&[prefill.len() / W, W], &prefill).unwrap();
    main.run_with_device_bindings(&[("x", &x0)], std::slice::from_mut(&mut binding))
        .unwrap();

    for (step, expected) in decode_steps.iter().zip(&reference_states) {
        let x = Tensor::from_f32(&[1, W], step).unwrap();
        sib.run_with_device_bindings(&[("x", &x)], std::slice::from_mut(&mut binding))
            .unwrap();
        assert_eq!(
            &binding.read_bytes().unwrap(),
            expected,
            "decode-inline step state diverged from the all-main reference — state buffer continuity broken"
        );
    }
    assert_eq!(
        binding.device_ptr(),
        ptr_before,
        "the persistent state buffer must be the identical allocation across the handoff"
    );
}

/// Guard #4: the sibling preserves graph-output order (the first `num_state`
/// outputs remain the present-state values in `state_pairs` order) and its
/// inlined interior shapes resolve under Permissive inference (the build itself
/// runs that inference, so a converged build is the proof).
#[test]
fn decode_inline_sibling_preserves_state_output_order_and_resolves_shapes() {
    let main = build_main_exec(recurrent_state_graph());
    let sib = session_build::build_decode_inline_sibling(&main, Default::default(), None)
        .unwrap()
        .unwrap();

    let main_out_names: Vec<_> = main
        .graph()
        .outputs()
        .iter()
        .map(|&v| main.graph().value(v).name.clone())
        .collect();
    let sib_out_names: Vec<_> = sib
        .graph()
        .outputs()
        .iter()
        .map(|&v| sib.graph().value(v).name.clone())
        .collect();
    assert_eq!(
        main_out_names, sib_out_names,
        "decode-inline sibling must preserve graph-output identity + order (present-state first)"
    );
    assert_eq!(
        sib_out_names.first().unwrap().as_deref(),
        Some("present_state"),
        "the first output must be the present recurrent state"
    );

    // The present-state output resolves to a concrete static shape after the
    // Permissive re-inference the sibling build performed.
    let present = sib.graph().outputs()[0];
    let dims: Option<Vec<usize>> = sib
        .graph()
        .value(present)
        .shape()
        .iter()
        .map(|d| match d {
            Dim::Static(n) => Some(*n),
            Dim::Symbolic(_) => None,
        })
        .collect();
    assert_eq!(dims, Some(vec![3]), "present-state shape must resolve");
}

/// A dense (Scan-free) decoder yields no decode-inline sibling — the feature is
/// a strict no-op off the hybrid single-trip path.
#[test]
fn decode_inline_sibling_none_for_dense_graph() {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let y = g.create_named_value("y", DataType::Float32, static_shape([2, 4]));
    g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    g.add_output(y);

    let main = build_main_exec(g);
    assert!(
        session_build::build_decode_inline_sibling(&main, Default::default(), None)
            .unwrap()
            .is_none(),
        "a dense decoder must not build a decode-inline sibling"
    );
}
