use std::{ffi::c_void, path::Path, ptr, rc::Rc, sync::Arc};

use onnx_genai_ort_sys as ort;
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, ValueId, checked_expected_bytes, static_shape,
};

use super::{
    ort_api,
    resident_append_fixture::{AppendPlan, paired_scatter_graph, recognize},
    tests::interval_fixture_provider,
};
use crate::abi::{
    PluginCompiledKernel, PluginExecutionPlan, PluginLibrary,
    device::{
        IntervalFixtureInput, IntervalFixtureUnbind, fixture_is_quarantined,
        fp16_fixture_same_device, fp16_prefix_reader_rows, kernel_error,
        read_interval_fixture_inputs, with_fp16_prefix_producer,
    },
};
use crate::error::Result;

const SYMBOL: &[u8] = b"nxrt_mlx_fp16_prefix_fixture_v1\0";

#[repr(C)]
struct Api {
    create: unsafe extern "C" fn(i32, i32, i32) -> *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
    append: unsafe extern "C" fn(
        *mut c_void,
        i32,
        i32,
        *const ort::OrtApi,
        *const ort::OrtValue,
        *const ort::OrtValue,
        bool,
    ) -> i32,
    acquire: unsafe extern "C" fn(*mut c_void, i32, *mut *mut c_void) -> i32,
    release_read: unsafe extern "C" fn(*mut c_void),
    bind_read: unsafe extern "C" fn(*const c_void, *mut c_void) -> i32,
    unbind_read: extern "C" fn(),
}

type Query = unsafe extern "C" fn() -> *const Api;

struct Prefix<'a> {
    pair: *mut c_void,
    api: &'a Api,
    // Anchor the opt-in provider image and registered memory identity.
    attention: &'a PluginCompiledKernel,
    physical: [i32; 3],
    committed: Option<i32>,
}

struct GraphUpdates {
    plan: AppendPlan,
    producers: [PluginCompiledKernel; 2],
}

impl GraphUpdates {
    fn compile(graph: &Graph, library: &PluginLibrary) -> Result<Self> {
        let plan = recognize(graph, DataType::Float16).ok_or_else(|| {
            kernel_error(
                "bind a terminal FP16 ScatterElements pair with shared canonical positions",
            )
        })?;
        let compile = |update: &Graph| {
            PluginExecutionPlan::compile_tensor_body(
                update,
                None,
                library,
                None,
                "FP16 resident update producer",
                interval_fixture_provider(),
            )
            .map(|(_, kernel)| kernel)
        };
        let producers = [compile(&plan.updates[0])?, compile(&plan.updates[1])?];
        Ok(Self { plan, producers })
    }
}

impl Drop for Prefix<'_> {
    fn drop(&mut self) {
        unsafe { (self.api.destroy)(self.pair) };
    }
}

struct Lease {
    ptr: *mut c_void,
    release: unsafe extern "C" fn(*mut c_void),
    _image: Arc<crate::abi::code::NativeCodeImage>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        unsafe { (self.release)(self.ptr) };
    }
}

impl Prefix<'_> {
    fn open(attention: &PluginCompiledKernel, physical: [i32; 3]) -> Result<Option<Prefix<'_>>> {
        let runtime = &attention.shared.runtime;
        if runtime.device.is_none() {
            return Ok(None);
        }
        // Only this explicitly selected runtime image supplies the opt-in test ABI.
        let Ok(query) = (unsafe { runtime.lib.library().get::<Query>(SYMBOL) }) else {
            return Ok(None);
        };
        let api = unsafe { query().as_ref() }
            .ok_or_else(|| kernel_error("the resident FP16 capability returned a null table"))?;
        fp16_prefix_reader_rows(&attention.shared, physical)?;
        let [heads, capacity, width] = physical;
        let pair = unsafe { (api.create)(heads, capacity, width) };
        if pair.is_null() {
            return Err(kernel_error(format!(
                "FP16 resident pair needs positive BNSH extents and four-byte aligned rows; got {physical:?}"
            )));
        }
        Ok(Some(Prefix {
            pair,
            api,
            attention,
            physical,
            committed: Some(0),
        }))
    }

    fn append(
        &mut self,
        graph: &GraphUpdates,
        position: (ValueId, &[i64]),
        sources: [(ValueId, &[u8]); 2],
        fault: bool,
    ) -> Result<bool> {
        let committed = self
            .committed
            .ok_or_else(|| kernel_error("the FP16 resident pair is quarantined"))?;
        let [heads, capacity, width] = self.physical;
        let plan = &graph.plan;
        if plan.shape != [1, heads as usize, capacity as usize, width as usize]
            || sources.each_ref().map(|source| source.0) != plan.sources
            || graph
                .producers
                .iter()
                .any(|producer| !fp16_fixture_same_device(&self.attention.shared, &producer.shared))
        {
            return Err(kernel_error(
                "bind the exact compiled FP16 update ports and the prefix owner's registered device geometry",
            ));
        }
        let rows = i32::try_from(plan.rows)
            .ok()
            .filter(|&rows| rows > 0 && rows <= capacity - committed)
            .ok_or_else(|| kernel_error("the FP16 append exceeds the reserved prefix capacity"))?;
        let end = committed + rows;
        if position.0 != plan.position
            || position.1.len() != plan.rows
            || !position
                .1
                .iter()
                .copied()
                .eq((committed..end).map(i64::from))
        {
            return Err(kernel_error(
                "bind the shared graph position port with every contiguous position at the committed cursor",
            ));
        }
        let shape = [1, heads as usize, plan.rows, width as usize];
        let len = checked_expected_bytes(DataType::Float16, &shape)
            .ok_or_else(|| kernel_error("the FP16 update extent exceeds addressable storage"))?;
        if sources.iter().any(|(_, bytes)| bytes.len() != len) {
            return Err(kernel_error(format!(
                "bind both complete FP16 update sources: expected {len} bytes each for {shape:?}"
            )));
        }
        let [key, value] = &graph.producers;
        let mut status = None;
        let produced = with_fp16_prefix_producer(&key.shared, shape, sources[0].1, |key| {
            with_fp16_prefix_producer(&value.shared, shape, sources[1].1, |value| {
                let result = unsafe {
                    (self.api.append)(
                        self.pair,
                        committed,
                        rows,
                        ort_api(),
                        ptr::from_ref(key).cast(),
                        ptr::from_ref(value).cast(),
                        fault,
                    )
                };
                status = Some(result);
                match result {
                    0 | 1 => Ok(()),
                    _ => Err(kernel_error(format!(
                        "FP16 paired commit status {result} cannot prove the append; both owners are quarantined"
                    ))),
                }
            })
        });
        if status.is_some_and(|result| !matches!(result, 0 | 1)) {
            self.committed = None;
        }
        produced?;
        match status {
            Some(0) => Ok(false),
            Some(1) => {
                self.committed = Some(end);
                Ok(true)
            }
            _ => Err(kernel_error(
                "the compiled FP16 producers did not finish the paired append",
            )),
        }
    }

    fn acquire(&self, rows: i32) -> Result<[Lease; 2]> {
        if self.committed != Some(rows) || rows <= 0 {
            return Err(kernel_error("bind exactly the committed whole FP16 prefix"));
        }
        let mut handles = [ptr::null_mut(); 2];
        if unsafe { (self.api.acquire)(self.pair, rows, handles.as_mut_ptr()) } != 0
            || handles.iter().any(|handle| handle.is_null())
        {
            return Err(kernel_error(
                "provider refused the committed FP16 K/V leases",
            ));
        }
        Ok(handles.map(|ptr| Lease {
            ptr,
            release: self.api.release_read,
            _image: Arc::clone(&self.attention.shared.runtime.lib),
        }))
    }

    fn attend(
        &mut self,
        attention: &PluginCompiledKernel,
        mask: &[u8],
        query: &[u8],
    ) -> Result<Vec<u8>> {
        let rows = i32::try_from(mask.len())
            .map_err(|_| kernel_error("bind a visibility mask fitting the committed prefix"))?;
        let leases = self.acquire(rows)?.map(Rc::new);
        self.read_leased(attention, (mask, query), leases, false)
    }

    fn read_leased(
        &mut self,
        attention: &PluginCompiledKernel,
        (mask, query): (&[u8], &[u8]),
        leases: [Rc<Lease>; 2],
        lose_readback: bool,
    ) -> Result<Vec<u8>> {
        if !fp16_fixture_same_device(&self.attention.shared, &attention.shared)
            || usize::try_from(fp16_prefix_reader_rows(&attention.shared, self.physical)?)
                != Ok(mask.len())
        {
            return Err(kernel_error(format!(
                "bind a compiled Attention reader for {} visible positions on the prefix owner's registered device",
                mask.len(),
            )));
        }
        let bind = self.api.bind_read;
        let unbind = self.api.unbind_read;
        let bindings = leases.map(|lease| {
            IntervalFixtureInput::Device(Box::new(move |token| {
                if unsafe { bind(token, lease.ptr) } != 0 {
                    return Err(kernel_error(
                        "could not bind the FP16 prefix to the compiled K/V port",
                    ));
                }
                Ok(IntervalFixtureUnbind(
                    Box::new(move || unbind()),
                    Some(Box::new(lease)),
                ))
            }))
        });
        let [key, value] = bindings;
        let inputs = vec![
            key,
            value,
            IntervalFixtureInput::Host(mask),
            IntervalFixtureInput::Host(query),
        ];
        let result = read_interval_fixture_inputs(&attention.shared, inputs, || {
            if lose_readback {
                return Err(kernel_error("injected FP16 reader failure before readback"));
            }
            Ok(())
        });
        if result.is_err() && fixture_is_quarantined(&attention.shared) {
            self.committed = None;
        }
        result
    }
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH, device tensors and real Metal"]
fn mlx_native_fp16_whole_prefix_attention() {
    const HEADS: usize = 2;
    const QUERY_HEADS: usize = 4;
    const WIDTH: usize = 128;
    const PHYSICAL: [i32; 3] = [HEADS as i32, 4, WIDTH as i32];
    let path =
        std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set the FP16 prefix MLX fixture path");
    let library = unsafe {
        PluginLibrary::open(Path::new(&path))
            .unwrap()
            .with_device_execution()
    };
    let first_reader = attention_reader(&library, [HEADS, 1, WIDTH]);
    let second_reader = attention_reader(&library, [HEADS, 2, WIDTH]);
    let mut graph = paired_scatter_graph(DataType::Float16, [HEADS, 4, WIDTH]);
    let complete = GraphUpdates::compile(&graph, &library).unwrap();
    let key_shape = graph.node(NodeId(3)).inputs[1];
    graph.replace_input(NodeId(7), 1, key_shape);
    assert!(GraphUpdates::compile(&graph, &library).is_err());
    let (position, ports) = (complete.plan.position, complete.plan.sources);
    assert!(Prefix::open(&second_reader, [PHYSICAL[0], 4, PHYSICAL[2] - 1]).is_err());
    assert!(Prefix::open(&second_reader, [1, 4, PHYSICAL[2]]).is_err());
    assert!(Prefix::open(&second_reader, [PHYSICAL[0], 1, PHYSICAL[2]]).is_err());
    let mut prefix = Prefix::open(&second_reader, PHYSICAL)
        .unwrap()
        .expect("use an opt-in FP16 pair fixture");
    let fp16_heads = |words: [u16; 2]| {
        words
            .into_iter()
            .flat_map(|bits| std::iter::repeat_n(bits.to_ne_bytes(), WIDTH))
            .flatten()
            .collect::<Vec<_>>()
    };
    let zero = fp16_heads([0, 0]);
    let query = [1.0_f32; QUERY_HEADS * WIDTH]
        .map(f32::to_ne_bytes)
        .concat();
    let mut second_key = zero.clone();
    second_key[..2].copy_from_slice(&0x3800_u16.to_ne_bytes());
    second_key[WIDTH * 2..WIDTH * 2 + 2].copy_from_slice(&0xb800_u16.to_ne_bytes());
    let first = fp16_heads([0x3c00, 0x4500]); // 1, 5 before Add
    let second = fp16_heads([0x4200, 0x4700]); // 3, 7 before Add
    let first_sources = [(ports[0], zero.as_slice()), (ports[1], first.as_slice())];
    let second_sources = [
        (ports[0], second_key.as_slice()),
        (ports[1], second.as_slice()),
    ];
    let reject_provider_scope = |prefix: &Prefix<'_>, rows| {
        let mut handles = [ptr::null_mut(); 2];
        assert_ne!(
            unsafe { (prefix.api.acquire)(prefix.pair, rows, handles.as_mut_ptr()) },
            0
        );
        assert!(handles.iter().all(|handle| handle.is_null()));
    };
    let check_replay = |prefix: &mut Prefix<'_>, reader, mask: &[u8]| {
        let bytes = prefix.attend(reader, mask, &query).unwrap();
        assert_eq!(bytes.len(), QUERY_HEADS * WIDTH * 4);
        let read_f32 = |bytes: &[u8], lane: usize| {
            f32::from_ne_bytes(bytes[4 * lane..4 * lane + 4].try_into().unwrap())
        };
        let decode = |bytes: &[u8], lane: usize| {
            let bits = u16::from_ne_bytes(bytes[2 * lane..2 * lane + 2].try_into().unwrap());
            let exponent = i32::from((bits >> 10) & 31);
            assert_ne!(exponent, 31, "nonfinite FP16 at lane {lane}");
            let fraction = f64::from(bits & 1023) / 1024.0;
            let magnitude = if exponent == 0 {
                fraction * 2.0_f64.powi(-14)
            } else {
                (1.0 + fraction) * 2.0_f64.powi(exponent - 15)
            };
            if bits >> 15 == 0 {
                magnitude
            } else {
                -magnitude
            }
        };
        let rows = mask.len();
        // Independently replay the full-width replacements from the original
        // inputs using the fixture's Add(x, x), then attend over the live rows.
        let mut dense = [[[[0.0; WIDTH]; 4]; HEADS]; 2];
        for (row, sources) in [first_sources, second_sources]
            .iter()
            .take(rows)
            .enumerate()
        {
            for (plane, source) in dense.iter_mut().zip(sources) {
                for (head, history) in plane.iter_mut().enumerate() {
                    for (lane, dst) in history[row].iter_mut().enumerate() {
                        let value = decode(source.1, head * WIDTH + lane);
                        *dst = value + value;
                    }
                }
            }
        }
        let [keys, values] = dense;
        for head in 0..QUERY_HEADS {
            let kv_head = head / (QUERY_HEADS / HEADS);
            let weights = keys[kv_head][..rows]
                .iter()
                .zip(mask)
                .map(|(key, &visible)| {
                    if visible == 0 {
                        return 0.0;
                    }
                    key.iter()
                        .enumerate()
                        .map(|(lane, key)| f64::from(read_f32(&query, head * WIDTH + lane)) * key)
                        .sum::<f64>()
                        .exp()
                })
                .collect::<Vec<_>>();
            let normalizer = weights.iter().sum::<f64>();
            for lane in 0..WIDTH {
                let expected = if normalizer == 0.0 {
                    0.0
                } else {
                    weights
                        .iter()
                        .zip(&values[kv_head])
                        .map(|(weight, value)| weight * value[lane] / normalizer)
                        .sum::<f64>()
                };
                let actual = f64::from(read_f32(&bytes, head * WIDTH + lane));
                assert!(
                    (actual - expected).abs() <= 2e-5,
                    "FP32 head {head} lane {lane} with visibility {mask:?}: {actual}, replay {expected}"
                );
            }
        }
    };

    assert!(prefix.acquire(0).is_err());
    assert!(
        prefix
            .append(&complete, (position, &[1]), first_sources, false)
            .is_err()
    );
    assert!(
        prefix
            .append(
                &complete,
                (position, &[0]),
                [first_sources[1], first_sources[0]],
                false
            )
            .is_err()
    );
    assert!(
        prefix
            .append(&complete, (position, &[0]), first_sources, false)
            .unwrap()
    );
    check_replay(&mut prefix, &first_reader, &[1]);
    reject_provider_scope(&prefix, 2);
    {
        let _pinned = prefix.acquire(1).unwrap();
        assert!(
            !prefix
                .append(&complete, (position, &[1]), second_sources, false)
                .unwrap()
        );
        assert_eq!(prefix.committed, Some(1));
    }
    let short = [second_sources[0], (ports[1], &second[..8])];
    assert!(
        prefix
            .append(&complete, (position, &[1]), short, false)
            .is_err()
    );
    check_replay(&mut prefix, &first_reader, &[1]);
    assert!(
        prefix
            .append(&complete, (position, &[1]), second_sources, false)
            .unwrap()
    );
    reject_provider_scope(&prefix, 1);
    reject_provider_scope(&prefix, 4);
    for mask in [[1, 1], [1, 0], [0, 1], [0, 0], [1, 1]] {
        check_replay(&mut prefix, &second_reader, &mask);
    }

    let mut read_fault_pair = Prefix::open(&first_reader, PHYSICAL).unwrap().unwrap();
    assert!(
        read_fault_pair
            .append(&complete, (position, &[0]), first_sources, false)
            .unwrap()
    );
    let leases = read_fault_pair.acquire(1).unwrap().map(Rc::new);
    let pinned = leases.each_ref().map(Rc::downgrade);
    let failed_reader = attention_reader(&library, [HEADS, 1, WIDTH]);
    assert!(
        read_fault_pair
            .read_leased(&failed_reader, (&[1], &query), leases, true)
            .unwrap_err()
            .to_string()
            .contains("before readback")
    );
    assert!(pinned.iter().all(|lease| lease.strong_count() == 1));
    assert!(read_fault_pair.attend(&first_reader, &[1], &query).is_err());
    assert!(
        read_fault_pair
            .append(&complete, (position, &[1]), second_sources, false)
            .is_err()
    );
    drop(read_fault_pair);
    assert!(pinned.iter().all(|lease| lease.strong_count() == 1));
    assert!(
        prefix
            .append(&complete, (position, &[2]), second_sources, true)
            .unwrap_err()
            .to_string()
            .contains("quarantined")
    );
    assert!(prefix.acquire(2).is_err());
    reject_provider_scope(&prefix, 2);
    assert!(
        prefix
            .append(&complete, (position, &[2]), second_sources, false)
            .is_err()
    );
}

fn attention_reader(
    library: &PluginLibrary,
    [heads, rows, width]: [usize; 3],
) -> PluginCompiledKernel {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 25);
    let kv_shape = static_shape([1, heads, rows, width]);
    let query_shape = static_shape([1, 2 * heads, 1, width]);
    let mask_shape = static_shape([1, 1, 1, rows]);
    let k = graph.create_named_value("k", DataType::Float16, kv_shape.clone());
    let v = graph.create_named_value("v", DataType::Float16, kv_shape.clone());
    let raw_mask = graph.create_named_value("visibility", DataType::Uint8, mask_shape.clone());
    let q = graph.create_named_value("q", DataType::Float32, query_shape.clone());
    let y = graph.create_named_value("y", DataType::Float32, query_shape);
    for port in [k, v, raw_mask, q] {
        graph.add_input(port);
    }
    graph.add_output(y);
    let k32 = graph.create_named_value("k32", DataType::Float32, kv_shape.clone());
    let v32 = graph.create_named_value("v32", DataType::Float32, kv_shape);
    let mask = graph.create_named_value("mask", DataType::Bool, mask_shape);
    // Native's numeric device boundary carries the visibility bytes; the
    // ONNX Attention input is Bool, not an additive numeric mask.
    for (id, input, output, to) in [(0, k, k32, 1), (1, v, v32, 1), (2, raw_mask, mask, 9)] {
        let mut cast = Node::new(NodeId(id), "Cast", vec![Some(input)], vec![output]);
        cast.attributes.insert("to".into(), Attribute::Int(to));
        graph.insert_node(cast);
    }
    let mut attention = Node::new(
        NodeId(3),
        "Attention",
        vec![Some(q), Some(k32), Some(v32), Some(mask)],
        vec![y],
    );
    attention
        .attributes
        .insert("scale".into(), Attribute::Float(1.0));
    attention
        .attributes
        .insert("softmax_precision".into(), Attribute::Int(1));
    graph.insert_node(attention);
    let compile = |graph: &Graph| {
        PluginExecutionPlan::compile_tensor_body(
            graph,
            None,
            library,
            None,
            "FP16 whole prefix ONNX Attention v25",
            interval_fixture_provider(),
        )
    };
    if rows == 2 {
        let mut causal = graph.clone();
        causal
            .node_mut(NodeId(3))
            .attributes
            .insert("is_causal".into(), Attribute::Int(1));
        assert!(matches!(compile(&causal), Err(error)
            if error.to_string().contains("no stateless semantic audit")));

        let mut diagnostic = graph.clone();
        let logits = diagnostic.create_named_value(
            "logits",
            DataType::Float32,
            static_shape([1, 2 * heads, 1, rows]),
        );
        let mut node = diagnostic.node(NodeId(3)).clone();
        node.outputs.extend([None, None, Some(logits)]);
        diagnostic.remove_node(NodeId(3));
        diagnostic.insert_node(node);
        diagnostic.add_output(logits);
        assert!(compile(&diagnostic).is_err());

        let mut with_past = graph.clone();
        let past = ["past_k", "past_v"].map(|name| {
            let port = with_past.create_named_value(
                name,
                DataType::Float32,
                static_shape([1, heads, 1, width]),
            );
            with_past.add_input(port);
            Some(port)
        });
        let mut node = with_past.node(NodeId(3)).clone();
        node.inputs.extend(past);
        with_past.remove_node(NodeId(3));
        with_past.insert_node(node);
        assert!(compile(&with_past).is_err());

        let mut wrong_k_dtype = graph.clone();
        wrong_k_dtype.remove_node(NodeId(0));
        wrong_k_dtype.replace_input(NodeId(3), 1, Some(k));
        assert!(compile(&wrong_k_dtype).is_err());
    }
    let (claim, attention) = compile(&graph).unwrap();
    assert_eq!(claim.node_ids, [NodeId(0), NodeId(1), NodeId(2), NodeId(3)]);
    assert_eq!(claim.input_values, [k, v, raw_mask, q]);
    attention
}
