use std::{ffi::c_void, path::Path, ptr, sync::Arc};

use onnx_genai_ort_sys as ort;
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};

use super::{ort_api, tests::interval_fixture_provider};
use crate::abi::{
    PluginCompiledKernel, PluginExecutionPlan, PluginLibrary,
    device::{
        IntervalFixtureInput, IntervalFixtureUnbind, PrefixAppend, fp16_prefix_reader_rows,
        kernel_error, read_interval_fixture_inputs, with_fp16_prefix_updates,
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
    // All uploads and prefix consumption use this exact allocated runtime.
    attention: &'a PluginCompiledKernel,
    physical: [i32; 3],
    attention_rows: i32,
    committed: Option<i32>,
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
        let attention_rows = fp16_prefix_reader_rows(&attention.shared, physical)?;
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
            attention_rows,
            committed: Some(0),
        }))
    }

    fn append(&mut self, start: i32, rows: i32, updates: [&[u8]; 2], fault: bool) -> Result<bool> {
        let committed = self
            .committed
            .ok_or_else(|| kernel_error("the FP16 resident pair is quarantined"))?;
        let [heads, capacity, width] = self.physical;
        if start != committed || rows <= 0 || rows > capacity - start {
            return Ok(false);
        }
        let shape = [1, heads as usize, rows as usize, width as usize];
        match with_fp16_prefix_updates(&self.attention.shared, shape, updates, |values| unsafe {
            (self.api.append)(
                self.pair,
                start,
                rows,
                ort_api(),
                ptr::from_ref(values[0]).cast(),
                ptr::from_ref(values[1]).cast(),
                fault,
            )
        })? {
            PrefixAppend::Rejected => Ok(false),
            PrefixAppend::Committed => {
                self.committed = Some(start + rows);
                Ok(true)
            }
            PrefixAppend::Quarantined(error) => {
                self.committed = None;
                Err(error)
            }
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

    fn attend(&self, rows: i32, query: &[u8]) -> Result<Vec<u8>> {
        if rows != self.attention_rows {
            return Err(kernel_error(format!(
                "the compiled Attention K/V binding expects {} rows, not {rows}",
                self.attention_rows
            )));
        }
        let bind = self.api.bind_read;
        let unbind = self.api.unbind_read;
        let bindings = self.acquire(rows)?.map(|lease| {
            IntervalFixtureInput::Device(Box::new(move |token| {
                if unsafe { bind(token, lease.ptr) } != 0 {
                    return Err(kernel_error(
                        "could not bind the FP16 prefix to the compiled K/V port",
                    ));
                }
                Ok(IntervalFixtureUnbind(Box::new(move || {
                    let _keep_alive_through_unbind = &lease;
                    unbind();
                })))
            }))
        });
        let [key, value] = bindings;
        let inputs = vec![key, IntervalFixtureInput::Host(query), value];
        read_interval_fixture_inputs(&self.attention.shared, inputs)
    }
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH, device tensors and real Metal"]
fn mlx_native_fp16_whole_prefix_attention() {
    const HEADS: usize = 2;
    const WIDTH: usize = 32;
    let path =
        std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set the FP16 prefix MLX fixture path");
    let library = unsafe {
        PluginLibrary::open(Path::new(&path))
            .unwrap()
            .with_device_execution()
    };
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 25);
    let q = graph.create_named_value("q", DataType::Float16, static_shape([1, HEADS, 1, WIDTH]));
    let k = graph.create_named_value("k", DataType::Float16, static_shape([1, HEADS, 2, WIDTH]));
    let v = graph.create_named_value("v", DataType::Float16, static_shape([1, HEADS, 2, WIDTH]));
    let y = graph.create_named_value("y", DataType::Float16, static_shape([1, HEADS, 1, WIDTH]));
    for port in [k, q, v] {
        graph.add_input(port);
    }
    graph.add_output(y);
    // The MLX semantic inventory has not audited the monolithic Attention
    // op. Compile the equivalent scale-1 attention from audited stateless ops.
    let kt = graph.create_named_value("kt", DataType::Float16, static_shape([1, HEADS, WIDTH, 2]));
    let scores =
        graph.create_named_value("scores", DataType::Float16, static_shape([1, HEADS, 1, 2]));
    let weights =
        graph.create_named_value("weights", DataType::Float16, static_shape([1, HEADS, 1, 2]));
    let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(k)], vec![kt]);
    transpose
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 1, 3, 2]));
    graph.insert_node(transpose);
    graph.insert_node(Node::new(
        NodeId(1),
        "MatMul",
        vec![Some(q), Some(kt)],
        vec![scores],
    ));
    graph.insert_node(Node::new(
        NodeId(2),
        "Softmax",
        vec![Some(scores)],
        vec![weights],
    ));
    graph.insert_node(Node::new(
        NodeId(3),
        "MatMul",
        vec![Some(weights), Some(v)],
        vec![y],
    ));
    let (claim, attention) = PluginExecutionPlan::compile_tensor_body(
        &graph,
        None,
        &library,
        None,
        "FP16 whole resident prefix Attention",
        interval_fixture_provider(),
    )
    .unwrap();
    assert_eq!(claim.node_ids, [NodeId(0), NodeId(1), NodeId(2), NodeId(3)]);
    assert_eq!(claim.input_values, [k, q, v]);
    assert!(Prefix::open(&attention, [2, 4, 31]).is_err());
    assert!(Prefix::open(&attention, [1, 4, 32]).is_err());
    assert!(Prefix::open(&attention, [2, 1, 32]).is_err());
    let mut prefix = Prefix::open(&attention, [2, 4, 32])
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
    let query = fp16_heads([0x3c00; 2]);
    let mut second_key = zero.clone();
    second_key[..2].copy_from_slice(&0x3c00_u16.to_ne_bytes());
    second_key[WIDTH * 2..WIDTH * 2 + 2].copy_from_slice(&0xbc00_u16.to_ne_bytes());
    let first = fp16_heads([0x4000, 0x4900]); // 2, 10
    let second = fp16_heads([0x4600, 0x4b00]); // 6, 14
    assert!(prefix.acquire(0).is_err());
    assert!(!prefix.append(1, 1, [&zero, &first], false).unwrap());
    assert!(prefix.append(0, 1, [&zero, &first], false).unwrap());
    assert!(prefix.acquire(2).is_err());
    let reject_provider_scope = |prefix: &Prefix<'_>, rows| {
        let mut handles = [ptr::null_mut(); 2];
        assert_ne!(
            unsafe { (prefix.api.acquire)(prefix.pair, rows, handles.as_mut_ptr()) },
            0
        );
        assert!(handles.iter().all(|handle| handle.is_null()));
    };
    reject_provider_scope(&prefix, 2);
    {
        let _pinned = prefix.acquire(1).unwrap();
        assert!(!prefix.append(1, 1, [&second_key, &second], false).unwrap());
        assert_eq!(prefix.committed, Some(1));
    }
    assert!(prefix.append(1, 1, [&zero, &second[..8]], false).is_err());
    assert_eq!(prefix.committed, Some(1));
    assert!(prefix.append(1, 1, [&second_key, &second], false).unwrap());
    assert!(prefix.acquire(1).is_err());
    reject_provider_scope(&prefix, 1);
    reject_provider_scope(&prefix, 4);
    // Scores are [0, 1] and [0, -1]; the two FP16 reference values are
    // round((v0 + exp(score) * v1) / (1 + exp(score))). Both K and V matter.
    let bytes = prefix.attend(2, &query).unwrap();
    assert_eq!(bytes.len(), HEADS * WIDTH * 2);
    for (lane, actual) in bytes.chunks_exact(2).enumerate() {
        let actual = u16::from_ne_bytes(actual.try_into().unwrap());
        let expected = [0x44ed, 0x498a][lane / WIDTH];
        assert!(
            actual.abs_diff(expected) <= 2,
            "FP16 lane {lane}: {actual:#06x}, expected {expected:#06x}"
        );
    }
    assert!(
        prefix
            .append(2, 1, [&zero, &second], true)
            .unwrap_err()
            .to_string()
            .contains("quarantined")
    );
    assert!(prefix.acquire(2).is_err());
    reject_provider_scope(&prefix, 2);
    assert!(prefix.append(2, 1, [&zero, &second], false).is_err());
}
