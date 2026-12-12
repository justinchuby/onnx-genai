use std::{ffi::c_void, mem::size_of, ptr, rc::Rc, sync::Arc};

use onnx_runtime_ir::{DataType, Graph, ValueId, checked_expected_bytes};

use super::{
    ort_api,
    resident_append_fixture::{AppendPlan, recognize},
};
use crate::abi::{
    PluginCompiledKernel, PluginExecutionPlan, PluginLibrary,
    device::{
        IntervalFixtureInput, IntervalFixtureUnbind, fixture_is_quarantined,
        fp16_fixture_same_device, fp16_prefix_reader_rows, kernel_error,
        read_interval_fixture_inputs, with_fp16_prefix_producer,
    },
    resident_kv::{self, Api, Binding, Reader},
};
use crate::{error::Result, provider::ExecutionProvider};

/// An opt-in, thread-confined FP16 K/V pair bound to exact compiled graphs.
pub struct PluginResidentKv {
    pair: *mut c_void,
    api: Api,
    graph: GraphUpdates,
    readers: Vec<PluginCompiledKernel>,
    physical: [i32; 3],
    committed: Option<i32>,
}

#[derive(Clone)]
struct GraphUpdates {
    plan: AppendPlan,
    producers: [PluginCompiledKernel; 2],
}

impl GraphUpdates {
    fn compile(
        plan: AppendPlan,
        library: &PluginLibrary,
        host: Arc<dyn ExecutionProvider>,
    ) -> Result<Self> {
        let compile = |update: &Graph| {
            PluginExecutionPlan::compile_tensor_body(
                update,
                None,
                library,
                None,
                "FP16 resident update producer",
                Arc::clone(&host),
            )
            .map(|(_, kernel)| kernel)
        };
        let producers = [compile(&plan.updates[0])?, compile(&plan.updates[1])?];
        Ok(Self { plan, producers })
    }
}

impl Drop for PluginResidentKv {
    fn drop(&mut self) {
        unsafe { (self.api.close)(self.pair) };
    }
}

struct Lease {
    ptr: *mut c_void,
    release: unsafe extern "C" fn(*mut c_void),
    _reader: PluginCompiledKernel,
}

impl Drop for Lease {
    fn drop(&mut self) {
        unsafe { (self.release)(self.ptr) };
    }
}

impl PluginResidentKv {
    /// Binds a canonical terminal paired append and one reader per supported
    /// prefix shape. `None` leaves ordinary plugin dispatch available.
    pub fn compile(
        append: &Graph,
        readers: &[&Graph],
        library: &PluginLibrary,
        host: Arc<dyn ExecutionProvider>,
    ) -> Result<Option<Self>> {
        if !library.device_execution || readers.is_empty() {
            return Ok(None);
        }
        let Some(api) = resident_kv::load(&library.image)? else {
            return Ok(None);
        };
        let Some(plan) = recognize(append, DataType::Float16) else {
            return Ok(None);
        };
        let graph = GraphUpdates::compile(plan, library, Arc::clone(&host))?;
        let [_, heads, capacity, width] = graph.plan.shape;
        let physical = [heads, capacity, width].map(i32::try_from);
        let [Ok(heads), Ok(capacity), Ok(width)] = physical else {
            return Err(kernel_error(
                "resident KV geometry exceeds the v1 descriptor limits; use ordinary buffers",
            ));
        };
        let mut compiled_readers = Vec::with_capacity(readers.len());
        for reader in readers {
            let Some((_, kernel)) = PluginExecutionPlan::compile_resident_reader(
                reader,
                library,
                Arc::clone(&host),
                api,
            )?
            else {
                return Ok(None);
            };
            compiled_readers.push(kernel);
        }
        Self::open(
            &graph,
            &compiled_readers.iter().collect::<Vec<_>>(),
            [heads, capacity, width],
        )
    }

    /// Runs the original bound producers and commits both K/V updates or neither.
    /// `Ok(false)` means the provider did not submit a write.
    pub fn append(
        &mut self,
        position: (ValueId, &[i64]),
        sources: [(ValueId, &[u8]); 2],
    ) -> Result<bool> {
        self.append_with(position, sources, || Ok(()))
    }

    /// Runs a bound reader over exactly the committed prefix, returning only Y.
    pub fn read(&mut self, reader_index: usize, mask: &[u8], query: &[u8]) -> Result<Vec<u8>> {
        let reader = self.readers.get(reader_index).cloned().ok_or_else(|| {
            kernel_error(format!(
                "resident KV reader index {reader_index} is not registered"
            ))
        })?;
        self.attend(&reader, mask, query)
    }

    fn open(
        graph: &GraphUpdates,
        readers: &[&PluginCompiledKernel],
        physical: [i32; 3],
    ) -> Result<Option<Self>> {
        let Some(attention) = readers.first() else {
            return Ok(None);
        };
        let runtime = &attention.shared.runtime;
        let Some(device) = &runtime.device else {
            return Ok(None);
        };
        let Some(api) = resident_kv::load(&runtime.lib)? else {
            return Ok(None);
        };
        let [heads, capacity, width] = physical;
        if graph.plan.shape != [1, heads as usize, capacity as usize, width as usize] {
            return Err(kernel_error(
                "resident KV producer geometry must match the requested physical pair",
            ));
        }
        if graph
            .producers
            .iter()
            .chain(readers.iter().copied())
            .any(|kernel| !fp16_fixture_same_device(&attention.shared, &kernel.shared))
        {
            return Ok(None);
        }
        let specs = readers
            .iter()
            .map(|reader| {
                fp16_prefix_reader_rows(&reader.shared, physical)
                    .map(|rows| Reader::prefix(reader.shared.info, rows))
            })
            .collect::<Result<Vec<_>>>()?;
        let binding = Binding {
            struct_size: size_of::<Binding>() as u32,
            memory: device.info,
            key_producer: graph.producers[0].shared.info,
            value_producer: graph.producers[1].shared.info,
            key_output: 0,
            value_output: 0,
            heads,
            capacity,
            width,
            append_rows: i32::try_from(graph.plan.rows)
                .map_err(|_| kernel_error("append exceeds supported row count"))?,
            readers: specs.as_ptr(),
            reader_count: specs.len(),
        };
        let mut pair = ptr::null_mut();
        match unsafe { (api.open)(&binding, &mut pair) } {
            0 if pair.is_null() => Ok(None),
            1 if !pair.is_null() => Ok(Some(Self {
                pair,
                api,
                graph: graph.clone(),
                readers: readers.iter().map(|r| (*r).clone()).collect(),
                physical,
                committed: Some(0),
            })),
            status => Err(kernel_error(format!(
                "resident KV SDK rejected allocation or returned an invalid pair (status {status}); use ordinary buffers"
            ))),
        }
    }

    fn append_with(
        &mut self,
        position: (ValueId, &[i64]),
        sources: [(ValueId, &[u8]); 2],
        before_append: impl FnOnce() -> Result<()>,
    ) -> Result<bool> {
        let committed = self
            .committed
            .ok_or_else(|| kernel_error("the FP16 resident pair is quarantined"))?;
        let [heads, capacity, width] = self.physical;
        let plan = &self.graph.plan;
        if sources.each_ref().map(|source| source.0) != plan.sources {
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
        let [key, value] = &self.graph.producers;
        let mut status = None;
        let produced = with_fp16_prefix_producer(&key.shared, shape, sources[0].1, |key| {
            with_fp16_prefix_producer(&value.shared, shape, sources[1].1, |value| {
                before_append()?;
                let result = unsafe {
                    (self.api.append)(
                        self.pair,
                        committed,
                        ort_api(),
                        ptr::from_ref(key).cast(),
                        ptr::from_ref(value).cast(),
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

    fn acquire(&self, reader: &PluginCompiledKernel, rows: i32) -> Result<[Lease; 2]> {
        if self.committed != Some(rows) || rows <= 0 {
            return Err(kernel_error("bind exactly the committed whole FP16 prefix"));
        }
        let mut handles = [ptr::null_mut(); 2];
        let status = unsafe {
            (self.api.acquire)(self.pair, reader.shared.info, rows, handles.as_mut_ptr())
        };
        if status != 0 || handles[0] == handles[1] || handles.iter().any(|handle| handle.is_null())
        {
            if !handles[0].is_null() {
                unsafe { (self.api.release)(handles[0]) };
            }
            if !handles[1].is_null() && handles[1] != handles[0] {
                unsafe { (self.api.release)(handles[1]) };
            }
            return Err(kernel_error(
                "provider refused the committed FP16 K/V leases",
            ));
        }
        Ok(handles.map(|ptr| Lease {
            ptr,
            release: self.api.release,
            _reader: reader.clone(),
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
        let leases = self.acquire(attention, rows)?.map(Rc::new);
        self.read_leased(attention, (mask, query), leases, false)
    }

    fn read_leased(
        &mut self,
        attention: &PluginCompiledKernel,
        (mask, query): (&[u8], &[u8]),
        leases: [Rc<Lease>; 2],
        lose_readback: bool,
    ) -> Result<Vec<u8>> {
        if !self
            .readers
            .iter()
            .any(|reader| std::sync::Arc::ptr_eq(&reader.shared, &attention.shared))
            || usize::try_from(fp16_prefix_reader_rows(&attention.shared, self.physical)?)
                != Ok(mask.len())
        {
            return Err(kernel_error(format!(
                "bind a compiled Attention reader for {} visible positions on the prefix owner's registered device",
                mask.len(),
            )));
        }
        let bind = self.api.bind;
        let unbind = self.api.unbind;
        let info = attention.shared.info;
        let make_binding = |lease: Rc<Lease>, index| {
            IntervalFixtureInput::Device(Box::new(move |token| {
                if unsafe { bind(lease.ptr, info, index, token) } != 0 {
                    return Err(kernel_error(
                        "could not bind the FP16 prefix to the compiled K/V port",
                    ));
                }
                Ok(IntervalFixtureUnbind(
                    Box::new(move || unsafe { unbind() }),
                    Some(Box::new(lease)),
                ))
            }))
        };
        let [key, value] = leases;
        let inputs = vec![
            make_binding(key, 0),
            make_binding(value, 1),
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

#[cfg(test)]
mod tests {
    use super::*;
    type Prefix = PluginResidentKv;
    use crate::abi::host::{
        resident_append_fixture::paired_scatter_graph, tests::interval_fixture_provider,
    };
    use onnx_runtime_ir::{Attribute, Node, NodeId, static_shape};
    use std::path::Path;

    #[test]
    #[ignore = "requires NXRT_MLX_PLUGIN_PATH, device tensors and real Metal"]
    fn mlx_native_fp16_whole_prefix_attention() {
        registered_metal_lifecycle(false);
    }

    #[test]
    #[ignore = "requires NXRT_MLX_PLUGIN_PATH built with completion-test-probe and real Metal"]
    fn mlx_native_fp16_whole_prefix_quarantine() {
        registered_metal_lifecycle(true);
    }

    #[test]
    #[ignore = "requires NXRT_MLX_PLUGIN_PATH for an older plugin without the SDK"]
    fn mlx_native_fp16_absent_capability_declines() {
        let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set the older plugin path");
        let library = unsafe {
            PluginLibrary::open(Path::new(&path))
                .unwrap()
                .with_device_execution()
        };
        assert!(resident_kv::load(&library.image).unwrap().is_none());
        let graph = paired_scatter_graph(DataType::Float16, [2, 4, 128]);
        assert!(
            Prefix::compile(&graph, &[&graph], &library, interval_fixture_provider())
                .unwrap()
                .is_none()
        );
    }

    fn registered_metal_lifecycle(inject_faults: bool) {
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
        let (reader_one, _) = attention_reader(&library, [HEADS, 1, WIDTH]);
        let (reader_two, _) = attention_reader(&library, [HEADS, 2, WIDTH]);
        let readers = [&reader_one, &reader_two];
        let mut graph = paired_scatter_graph(DataType::Float16, [HEADS, 4, WIDTH]);
        let mut prefix = Prefix::compile(&graph, &readers, &library, interval_fixture_provider())
            .unwrap()
            .expect("use an opt-in registered FP16 pair");
        let complete = prefix.graph.clone();
        let first_reader = prefix.readers[0].clone();
        let second_reader = prefix.readers[1].clone();
        let key_shape = graph.node(NodeId(3)).inputs[1];
        graph.replace_input(NodeId(7), 1, key_shape);
        assert!(
            Prefix::compile(&graph, &readers, &library, interval_fixture_provider())
                .unwrap()
                .is_none()
        );
        let (position, ports) = (complete.plan.position, complete.plan.sources);
        let compiled_readers = [&first_reader, &second_reader];
        assert!(
            Prefix::open(
                &complete,
                &compiled_readers,
                [PHYSICAL[0], 4, PHYSICAL[2] - 1]
            )
            .is_err()
        );
        assert!(Prefix::open(&complete, &compiled_readers, [1, 4, PHYSICAL[2]]).is_err());
        assert!(Prefix::open(&complete, &compiled_readers, [PHYSICAL[0], 1, PHYSICAL[2]]).is_err());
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
        let reject_provider_scope = |prefix: &Prefix, rows| {
            let mut handles = [ptr::null_mut(); 2];
            assert_ne!(
                unsafe {
                    (prefix.api.acquire)(
                        prefix.pair,
                        second_reader.shared.info,
                        rows,
                        handles.as_mut_ptr(),
                    )
                },
                0
            );
            assert!(handles.iter().all(|handle| handle.is_null()));
        };
        let check_replay = |prefix: &mut Prefix, reader_index, mask: &[u8]| {
            let bytes = prefix.read(reader_index, mask, &query).unwrap();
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
                            .map(|(lane, key)| {
                                f64::from(read_f32(&query, head * WIDTH + lane)) * key
                            })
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

        assert!(prefix.acquire(&first_reader, 0).is_err());
        assert!(prefix.append((position, &[1]), first_sources).is_err());
        assert!(
            prefix
                .append((position, &[0]), [first_sources[1], first_sources[0]])
                .is_err()
        );
        assert!(prefix.append((position, &[0]), first_sources).unwrap());
        check_replay(&mut prefix, 0, &[1]);
        reject_provider_scope(&prefix, 2);
        {
            let pinned = prefix.acquire(&first_reader, 1).unwrap();
            let unrelated_token = std::ptr::dangling::<u8>().cast();
            assert_ne!(
                unsafe {
                    (prefix.api.bind)(pinned[0].ptr, first_reader.shared.info, 1, unrelated_token)
                },
                0
            );
            assert!(!prefix.append((position, &[1]), second_sources).unwrap());
            assert_eq!(prefix.committed, Some(1));
        }
        let short = [second_sources[0], (ports[1], &second[..8])];
        assert!(prefix.append((position, &[1]), short).is_err());
        check_replay(&mut prefix, 0, &[1]);
        assert!(prefix.append((position, &[1]), second_sources).unwrap());
        reject_provider_scope(&prefix, 1);
        reject_provider_scope(&prefix, 4);
        for mask in [[1, 1], [1, 0], [0, 1], [0, 0], [1, 1]] {
            check_replay(&mut prefix, 1, &mask);
        }

        let (_, foreign_reader) = attention_reader(&library, [HEADS, 2, WIDTH]);
        assert!(prefix.acquire(&foreign_reader, 2).is_err());
        if !inject_faults {
            return;
        }
        let (_, failed_reader) = attention_reader(&library, [HEADS, 1, WIDTH]);
        let fault_readers = [&first_reader, &failed_reader];
        let mut read_fault_pair = Prefix::open(&complete, &fault_readers, PHYSICAL)
            .unwrap()
            .unwrap();
        assert!(
            read_fault_pair
                .append((position, &[0]), first_sources)
                .unwrap()
        );
        let leases = read_fault_pair
            .acquire(&failed_reader, 1)
            .unwrap()
            .map(Rc::new);
        let pinned = leases.each_ref().map(Rc::downgrade);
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
                .append((position, &[1]), second_sources)
                .is_err()
        );
        drop(read_fault_pair);
        assert!(pinned.iter().all(|lease| lease.strong_count() == 1));
        assert!(
            prefix
                .append_with((position, &[2]), second_sources, || {
                    let lose = unsafe {
                        library.image.library().get::<extern "C" fn()>(
                            b"nxrt_mlx_lose_next_registered_resident_commit_for_test\0",
                        )
                    }
                    .expect("build the registered plugin with completion-test-probe");
                    lose();
                    Ok(())
                })
                .unwrap_err()
                .to_string()
                .contains("quarantined")
        );
        assert!(prefix.acquire(&second_reader, 2).is_err());
        reject_provider_scope(&prefix, 2);
        assert!(prefix.append((position, &[2]), second_sources).is_err());
    }

    fn attention_reader(
        library: &PluginLibrary,
        [heads, rows, width]: [usize; 3],
    ) -> (Graph, PluginCompiledKernel) {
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
            PluginExecutionPlan::compile_resident_reader(
                graph,
                library,
                interval_fixture_provider(),
                resident_kv::load(&library.image).unwrap().unwrap(),
            )
        };
        if rows == 2 {
            let mut causal = graph.clone();
            causal
                .node_mut(NodeId(3))
                .attributes
                .insert("is_causal".into(), Attribute::Int(1));
            assert!(compile(&causal).unwrap().is_none());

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
            assert!(!matches!(compile(&diagnostic), Ok(Some(_))));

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
            assert!(!matches!(compile(&with_past), Ok(Some(_))));

            let mut wrong_k_dtype = graph.clone();
            wrong_k_dtype.remove_node(NodeId(0));
            wrong_k_dtype.replace_input(NodeId(3), 1, Some(k));
            assert!(!matches!(compile(&wrong_k_dtype), Ok(Some(_))));
        }
        let (claim, attention) = compile(&graph).unwrap().unwrap();
        assert_eq!(claim.node_ids, [NodeId(0), NodeId(1), NodeId(2), NodeId(3)]);
        assert_eq!(claim.input_values, [k, v, raw_mask, q]);
        (graph, attention)
    }
}
