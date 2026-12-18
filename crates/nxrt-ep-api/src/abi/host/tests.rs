use std::collections::{HashMap, HashSet};
use std::ffi::CStr;
use std::path::Path;

use nxrt_ir::{Attribute, NodeId};

use super::c_api::*;
use super::graph_view::*;
use super::*;
use crate::EpId;
use crate::abi::SubgraphClaim;
use crate::abi::weights::host_ort_value_for_weight;
use nxrt_ir::{Node, static_shape};

#[test]
fn host_dims_inline_and_heap_roundtrip() {
    let empty = HostDims::from_usize_slice(&[]).unwrap();
    assert_eq!(&*empty, &[] as &[i64]);
    assert!(matches!(empty, HostDims::Inline { len: 0, .. }));

    let rank8 = HostDims::from_usize_slice(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    assert_eq!(&*rank8, &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(matches!(rank8, HostDims::Inline { len: 8, .. }));

    let rank9 = HostDims::from_usize_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
    assert_eq!(&*rank9, &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert!(matches!(rank9, HostDims::Heap(_)));

    let from_i64 = HostDims::from_slice(&[-1, 4, 8, 16, 32, 64, 128, 256, 512]);
    assert_eq!(&*from_i64, &[-1, 4, 8, 16, 32, 64, 128, 256, 512]);
    assert!(matches!(from_i64, HostDims::Heap(_)));
}

#[test]
fn compute_status_preserves_raw_failure_without_classifying_capacity() {
    let path = Path::new("/test/provider.dylib");
    assert!(check_compute_status(path, 7, ptr::null_mut()).is_ok());
    for code in [ort::ORT_INVALID_ARGUMENT, ort::ORT_ENGINE_ERROR, 12345] {
        let message =
            CString::new("out of memory: backend detail, not a replay guarantee").unwrap();
        // SAFETY: callback borrows a live NUL-terminated message and returns
        // a host-owned status consumed exactly once below.
        let status = unsafe { host_create_status(code, message.as_ptr()) };
        let error = check_compute_status(path, 7, status).unwrap_err();
        let rendered = error.to_string();
        match error {
            EpError::PluginExecutionFailed {
                path: actual_path,
                fusion_index,
                code: actual_code,
                message: actual_message,
            } => {
                assert_eq!(actual_path, path);
                assert_eq!(fusion_index, 7);
                #[allow(
                    clippy::unnecessary_cast,
                    reason = "OrtErrorCode is u32 on Unix and i32 on Windows MSVC"
                )]
                let expected_code = code as u32;
                assert_eq!(actual_code, expected_code);
                assert_eq!(actual_message, message.to_str().unwrap());
            }
            other => panic!("raw plugin execution status lost: {other}"),
        }
        assert!(rendered.contains("/test/provider.dylib"));
        assert!(rendered.contains("subgraph 7"));
        assert!(rendered.contains(&format!("ORT error code {code}")));
        assert!(rendered.contains("backend device diagnostics"));
    }
}

// The same C callbacks must describe a CPU tensor in either host. Each
// handle stays within the API table that created it.
fn assert_cpu_memory_descriptor(api: &ort::OrtApi, value: *const ort::OrtValue) {
    unsafe {
        let ep_api = &*api.GetEpApi.unwrap()();
        let mut info = ptr::null();
        assert!(api.GetTensorMemoryInfo.unwrap()(value, &mut info).is_null());
        assert!(!info.is_null());
        let device = ep_api.Value_GetMemoryDevice.unwrap()(value);
        let info_device = ep_api.MemoryInfo_GetMemoryDevice.unwrap()(info);
        assert!(!device.is_null() && !info_device.is_null());
        assert!(ep_api.MemoryDevice_AreEqual.unwrap()(device, info_device));
        assert_eq!(
            ep_api.MemoryDevice_GetDeviceType.unwrap()(device),
            ort::OrtMemoryInfoDeviceType_CPU
        );
        assert_eq!(
            ep_api.MemoryDevice_GetMemoryType.unwrap()(device),
            ort::OrtDeviceMemoryType_DEFAULT
        );
        assert_eq!(ep_api.MemoryDevice_GetDeviceId.unwrap()(device), 0);
        assert_eq!(ep_api.MemoryDevice_GetVendorId.unwrap()(device), 0);
    }
}

#[test]
fn host_ort_ep_memory_queries_match_tensor_memory_info() {
    let value = tensor_size_value(HostOrtValueStorage::Owned(vec![]));
    let api = unsafe { &*ort_api() };
    assert_cpu_memory_descriptor(api, ptr::from_ref(&value).cast());
    let ep_api = unsafe { &*api.GetEpApi.unwrap()() };
    unsafe {
        assert!(ep_api.Value_GetMemoryDevice.unwrap()(ptr::null()).is_null());
        assert!(ep_api.MemoryInfo_GetMemoryDevice.unwrap()(ptr::null()).is_null());
        assert!(!ep_api.MemoryDevice_AreEqual.unwrap()(
            ptr::null(),
            ptr::null()
        ));
    }
}

fn tensor_size_value(storage: HostOrtValueStorage) -> HostOrtValue {
    HostOrtValue {
        // Deliberately different geometry: the size callback must expose
        // actual storage so its caller can detect a short/malformed tensor.
        tensor: HostTensorTypeAndShapeInfo::concrete(DataType::Uint8, &[100]).unwrap(),
        storage,
    }
}
fn tensor_size(value: &HostOrtValue) -> usize {
    let mut size = usize::MAX;
    let api = unsafe { &*ort_api() };
    let status = unsafe {
        api.GetTensorSizeInBytes.unwrap()((value as *const HostOrtValue).cast(), &mut size)
    };
    assert!(status.is_null());
    size
}

#[test]
fn tensor_size_uses_owned_borrowed_and_retained_view_extents() {
    let mut owned = Vec::with_capacity(64);
    owned.extend([1, 2, 3, 4, 5]);
    assert_eq!(
        tensor_size(&tensor_size_value(HostOrtValueStorage::Owned(owned))),
        5
    );
    // A size query must not read the payload, even for a borrowed view.
    assert_eq!(
        tensor_size(&tensor_size_value(HostOrtValueStorage::Borrowed {
            ptr: std::ptr::dangling_mut::<u8>().cast(),
            len: 9,
        })),
        9
    );
    #[derive(Debug)]
    struct Span {
        owner: Arc<Vec<u8>>,
        range: std::ops::Range<usize>,
    }
    impl nxrt_ir::TensorByteStorage for Span {
        fn as_bytes(&self) -> &[u8] {
            &self.owner[self.range.clone()]
        }
    }
    let original = Arc::new(vec![0; 64]);
    let bytes = nxrt_ir::TensorBytes::from_storage(Span {
        owner: original.clone(),
        range: 13..19,
    });
    assert_eq!(
        tensor_size(&tensor_size_value(HostOrtValueStorage::Retained(bytes))),
        6
    );
    assert_eq!(original.len(), 64);
    let packed = HostOrtValue {
        tensor: HostTensorTypeAndShapeInfo::concrete(DataType::Int4, &[7]).unwrap(),
        storage: HostOrtValueStorage::Owned(vec![0; 4]),
    };
    assert_eq!(tensor_size(&packed), 4);
    for storage in [
        HostOrtValueStorage::Owned(Vec::new()),
        HostOrtValueStorage::Borrowed {
            ptr: ptr::null_mut(),
            len: 0,
        },
        HostOrtValueStorage::Retained(Vec::<u8>::new().into()),
    ] {
        assert_eq!(tensor_size(&tensor_size_value(storage)), 0);
    }
}

#[test]
fn tensor_size_is_available_on_actual_compute_input_subviews_before_data() {
    let source = [11u8, 22, 33, 44, 55, 66];
    let shape = [2usize];
    let stride = [1i64];
    let inputs = [TensorView::new(
        crate::DevicePtr(source.as_ptr().cast()),
        DataType::Uint8,
        &shape,
        &stride,
        nxrt_ir::DeviceId::cpu(),
    )
    .with_byte_offset(3)];
    let mut outputs: [TensorMut<'_>; 0] = [];
    let context = HostKernelContext::new(&inputs, &mut outputs).unwrap();
    let api = unsafe { &*ort_api() };
    let raw = (&context as *const HostKernelContext).cast();
    let mut input = ptr::null();
    let mut size = usize::MAX;
    unsafe {
        assert!(api.KernelContext_GetInput.unwrap()(raw, 0, &mut input).is_null());
        // Size first: neither GetTensorData nor a payload read is needed.
        assert!(api.GetTensorSizeInBytes.unwrap()(input, &mut size).is_null());
        assert_eq!(size, 2);
        let mut data = ptr::null();
        assert!(api.GetTensorData.unwrap()(input, &mut data).is_null());
        assert_eq!(data, source.as_ptr().add(3).cast());
    }
}

#[test]
fn tensor_size_rejects_null_arguments_and_strings_with_actionable_status() {
    let api = unsafe { &*ort_api() };
    let numeric = tensor_size_value(HostOrtValueStorage::Owned(vec![1]));
    let strings = tensor_size_value(HostOrtValueStorage::Strings(vec![b"abc".to_vec()]));
    let mut size = usize::MAX;
    // Reuse one raw pointer: creating a second exclusive reference while
    // building this case array would invalidate the first case's pointer.
    let output = &raw mut size;
    for (value, out, message) in [
        (ptr::null(), output, "tensor value is null"),
        (
            (&numeric as *const HostOrtValue).cast(),
            ptr::null_mut(),
            "output pointer is null",
        ),
        (
            (&strings as *const HostOrtValue).cast(),
            output,
            "does not support string tensors",
        ),
    ] {
        let status = unsafe { api.GetTensorSizeInBytes.unwrap()(value, out) };
        assert!(!status.is_null());
        let detail =
            unsafe { CStr::from_ptr(api.GetErrorMessage.unwrap()(status)) }.to_string_lossy();
        assert!(detail.contains(message), "{detail}");
        unsafe { api.ReleaseStatus.unwrap()(status) };
    }
    assert_eq!(size, 0);
}

#[test]
fn tensor_size_fences_storage_owner_panics() {
    #[derive(Debug)]
    struct PanickingStorage;
    impl nxrt_ir::TensorByteStorage for PanickingStorage {
        fn as_bytes(&self) -> &[u8] {
            panic!("injected retained byte owner query");
        }
    }
    let value = tensor_size_value(HostOrtValueStorage::Retained(
        nxrt_ir::TensorBytes::from_storage(PanickingStorage),
    ));
    let mut size = usize::MAX;
    let api = unsafe { &*ort_api() };
    let status = unsafe {
        api.GetTensorSizeInBytes.unwrap()((&value as *const HostOrtValue).cast(), &mut size)
    };
    assert!(!status.is_null());
    let detail = unsafe { CStr::from_ptr(api.GetErrorMessage.unwrap()(status)) }.to_string_lossy();
    assert!(
        detail.contains("GetTensorSizeInBytes") && detail.contains("panicked"),
        "{detail}"
    );
    assert_eq!(size, 0);
    unsafe { api.ReleaseStatus.unwrap()(status) };
}

#[test]
fn mapped_fixed_compute_slots_preserve_compile_order_readonly_storage_and_owner() {
    #[derive(Debug)]
    struct CandidateBytes {
        bytes: Vec<u8>,
        region: nxrt_ir::ExternalMmapRegion,
        dropped: Arc<AtomicUsize>,
    }
    impl nxrt_ir::TensorByteStorage for CandidateBytes {
        fn as_bytes(&self) -> &[u8] {
            &self.bytes
        }
        fn external_mmap_region(&self) -> Option<nxrt_ir::ExternalMmapRegion> {
            Some(self.region)
        }
    }
    impl Drop for CandidateBytes {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, Ordering::SeqCst);
        }
    }
    let inline = HostInitializer::numeric(
        HostTensorTypeAndShapeInfo::concrete(DataType::Uint8, &[4]).unwrap(),
        vec![1u8, 2, 3, 4].into(),
    );
    assert!(HostFixedInput::from_owner(inline).unwrap().is_none());
    let strings = HostInitializer::strings(
        HostTensorTypeAndShapeInfo::concrete(DataType::String, &[1]).unwrap(),
        vec![b"text".to_vec()],
    );
    assert!(HostFixedInput::from_owner(strings).unwrap().is_none());
    for (offset, len, shape) in [(64, 3, 4), (usize::MAX, 4, 4), (64, 4, 5)] {
        let owner = HostInitializer::numeric(
            HostTensorTypeAndShapeInfo::concrete(DataType::Uint8, &[shape]).unwrap(),
            nxrt_ir::TensorBytes::from_storage(CandidateBytes {
                bytes: vec![1, 2, 3, 4],
                region: nxrt_ir::ExternalMmapRegion {
                    mapping_id: 17,
                    offset,
                    len,
                },
                dropped: Arc::new(AtomicUsize::new(0)),
            }),
        );
        assert!(
            HostFixedInput::from_owner(owner).is_err(),
            "invalid region/shape {offset}/{len}/{shape}"
        );
    }
    for (shape, bytes) in [
        (vec![2], vec![1u8, 2, 99, 99]),
        (vec![i64::MAX as usize, 3, 0], Vec::new()),
    ] {
        let len = bytes.len();
        let owner = HostInitializer::numeric(
            HostTensorTypeAndShapeInfo::concrete(DataType::Uint8, &shape).unwrap(),
            nxrt_ir::TensorBytes::from_storage(CandidateBytes {
                bytes,
                region: nxrt_ir::ExternalMmapRegion {
                    mapping_id: 17,
                    offset: 64,
                    len,
                },
                dropped: Arc::new(AtomicUsize::new(0)),
            }),
        );
        let fixed = HostFixedInput::from_owner(owner)
            .unwrap()
            .expect("padding and empty logical views preserve mapped fixed binding");
        assert_eq!(fixed.view().shape, shape);
        assert!(fixed.view().byte_size() <= len);
        assert_eq!(fixed.region.len, len);
    }
    let dropped = Arc::new(AtomicUsize::new(0));
    // This descriptor tests only candidate transport. It grants no source
    // authority; actual SourceCatalog certification remains a separate API.
    let region = nxrt_ir::ExternalMmapRegion {
        mapping_id: 17,
        offset: 64,
        len: 4,
    };
    let bytes = nxrt_ir::TensorBytes::from_storage(CandidateBytes {
        bytes: 2f32.to_le_bytes().to_vec(),
        region,
        dropped: dropped.clone(),
    });
    let original = bytes.as_ptr();
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(1)]);
    let y = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(1)]);
    graph.add_input(x);
    graph.add_input(y);
    let w = graph.create_named_value("w", DataType::Float32, vec![Dim::Static(1)]);
    graph.set_initializer(
        w,
        nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
            name: None,
            dtype: DataType::Float32,
            dims: vec![1],
            data: bytes,
            strings: Arc::new(Vec::new()),
        })),
    );
    let inline = graph.create_named_value("inline", DataType::Float32, vec![Dim::Static(1)]);
    graph.set_initializer(
        inline,
        nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![1],
            4f32.to_le_bytes().to_vec(),
        ))),
    );
    let a = graph.create_value(DataType::Float32, vec![Dim::Static(1)]);
    let b = graph.create_value(DataType::Float32, vec![Dim::Static(1)]);
    let out = graph.create_value(DataType::Float32, vec![Dim::Static(1)]);
    let nodes = vec![
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![a])),
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(y)], vec![b])),
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(b), Some(inline)],
            vec![out],
        )),
    ];
    graph.add_output(out);
    let mut claim = SubgraphClaim {
        ep_id: EpId(0),
        node_ids: nodes,
        input_values: vec![x, inline, w, y],
        output_values: vec![out],
        meta_def: None,
    };
    let mut host = HostGraph::new_for_claim(&graph, &claim, None, None).unwrap();
    let (compiled, bindings) = host.bind_complete_claim(&graph, &mut claim).unwrap();
    assert_eq!(claim.input_values, vec![x, y]);
    assert_eq!(compiled.input_values, vec![x, w, y]);
    let fused = HostNode::fused(&graph, &compiled, 0).unwrap();
    assert_eq!(fused.inputs.len(), 3);
    let ComputeInputBinding::Fixed(fixed) = &bindings[1] else {
        panic!("fixed source slot lost")
    };
    let weak = Arc::downgrade(&fixed.owner);
    assert_eq!(fixed.view().data.0.cast::<u8>(), original);
    assert_eq!(fixed.view().byte_offset, 0);
    assert_eq!(
        fixed.view().backing,
        crate::TensorBacking::ExternalMmap(region)
    );
    drop(fused);
    drop(host);
    drop(graph);
    assert_eq!(dropped.load(Ordering::SeqCst), 0);
    let x = [1f32];
    let y = [3f32];
    let shape = [1];
    let strides = [1];
    let caller = [
        TensorView::new(
            crate::DevicePtr(x.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            nxrt_ir::DeviceId::cpu(),
        ),
        TensorView::new(
            crate::DevicePtr(y.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            nxrt_ir::DeviceId::cpu(),
        ),
    ];
    for dynamic in [false, true] {
        let context = if dynamic {
            HostKernelContext::dynamic_with_bindings(
                &caller,
                &[DataType::Float32],
                &[true],
                &bindings,
            )
            .unwrap()
        } else {
            HostKernelContext::new_with_bindings(&caller, &mut [], &bindings).unwrap()
        };
        assert_eq!(context.input_views.len(), 3);
        assert_eq!(
            context.inputs.len(),
            2,
            "fixed slots borrow cold OrtValues instead of adding per-Compute Host values"
        );
        assert_eq!(
            context.input_views.get(1).unwrap().data.0.cast::<u8>(),
            original
        );
        assert!(context.input_views.get(3).is_none());
        for (index, expected) in [1f32, 2f32, 3f32].into_iter().enumerate() {
            let mut input = ptr::null();
            assert!(
                unsafe {
                    host_kernel_context_get_input(
                        (&context as *const HostKernelContext).cast(),
                        index,
                        &mut input,
                    )
                }
                .is_null()
            );
            let value = ort_value_from_ptr(input);
            assert_eq!(
                unsafe { value.data_ptr().cast::<f32>().read_unaligned() },
                expected
            );
            if index == 1 {
                assert!(matches!(value.storage, HostOrtValueStorage::Retained(_)));
                let mut mutable = std::ptr::dangling_mut::<u8>().cast();
                let status =
                    unsafe { host_get_tensor_mutable_data(input.cast_mut(), &mut mutable) };
                assert!(!status.is_null());
                assert!(mutable.is_null());
                release_status(status);
            }
        }
        assert_eq!(dropped.load(Ordering::SeqCst), 0);
    }
    assert!(weak.upgrade().is_some());
    drop(bindings);
    assert!(weak.upgrade().is_none());
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
}

#[test]
fn bind_host_fixed_inputs_overlays_fixed_slots_and_falls_back_on_caller_mismatch() {
    #[derive(Debug)]
    struct MappedBytes {
        bytes: Vec<u8>,
        region: nxrt_ir::ExternalMmapRegion,
    }
    impl nxrt_ir::TensorByteStorage for MappedBytes {
        fn as_bytes(&self) -> &[u8] {
            &self.bytes
        }
        fn external_mmap_region(&self) -> Option<nxrt_ir::ExternalMmapRegion> {
            Some(self.region)
        }
    }
    let region = nxrt_ir::ExternalMmapRegion {
        mapping_id: 41,
        offset: 128,
        len: 4,
    };
    let bytes = nxrt_ir::TensorBytes::from_storage(MappedBytes {
        bytes: 7f32.to_le_bytes().to_vec(),
        region,
    });
    let weight_ptr = bytes.as_ptr();
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(1)]);
    graph.add_input(x);
    let w = graph.create_named_value("w", DataType::Float32, vec![Dim::Static(1)]);
    graph.set_initializer(
        w,
        nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
            name: None,
            dtype: DataType::Float32,
            dims: vec![1],
            data: bytes,
            strings: Arc::new(Vec::new()),
        })),
    );
    let out = graph.create_value(DataType::Float32, vec![Dim::Static(1)]);
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(w)],
        vec![out],
    ));
    graph.add_output(out);
    let claim = SubgraphClaim {
        ep_id: EpId(0),
        node_ids: vec![node],
        input_values: vec![x, w],
        output_values: vec![out],
        meta_def: None,
    };
    let host = HostGraph::new_for_claim(&graph, &claim, None, None).unwrap();
    let bindings = host.bind_host_fixed_inputs(&graph, &claim).unwrap();
    assert_eq!(
        claim.input_values,
        vec![x, w],
        "overlay must not mutate claim.input_values"
    );

    let x_val = [1.5f32];
    let alt_w = [9.0f32];
    let shape = [1usize];
    let strides = [1i64];
    let x_view = TensorView::new(
        crate::DevicePtr(x_val.as_ptr().cast()),
        DataType::Float32,
        &shape,
        &strides,
        nxrt_ir::DeviceId::cpu(),
    );
    let matching_w = TensorView::new(
        crate::DevicePtr(weight_ptr.cast()),
        DataType::Float32,
        &shape,
        &strides,
        nxrt_ir::DeviceId::cpu(),
    )
    .with_backing(crate::TensorBacking::ExternalMmap(region));
    let stripped_w = TensorView::new(
        crate::DevicePtr(weight_ptr.cast()),
        DataType::Float32,
        &shape,
        &strides,
        nxrt_ir::DeviceId::cpu(),
    );
    let substituted_w = TensorView::new(
        crate::DevicePtr(alt_w.as_ptr().cast()),
        DataType::Float32,
        &shape,
        &strides,
        nxrt_ir::DeviceId::cpu(),
    )
    .with_backing(crate::TensorBacking::ExternalMmap(region));

    // 1. Matching ExternalMmap caller view activates Fixed overlay with compacted inputs.
    let matching = [x_view, matching_w];
    let ctx_ok = HostKernelContext::new_with_compiled_bindings(
        &matching,
        &mut [],
        &bindings,
        HostContextScratch::default(),
    )
    .unwrap();
    assert_eq!(
        ctx_ok.inputs.len(),
        1,
        "only non-fixed caller slot should be materialized"
    );
    assert!(!ctx_ok.input_views.is_fixed(0));
    assert!(ctx_ok.input_views.is_fixed(1));

    // 2. Stripping ExternalMmap backing falls back to Borrowed (not Fixed).
    let stripped = [x_view, stripped_w];
    let ctx_stripped = HostKernelContext::new_with_compiled_bindings(
        &stripped,
        &mut [],
        &bindings,
        HostContextScratch::default(),
    )
    .unwrap();
    assert_eq!(ctx_stripped.inputs.len(), 2);
    assert!(!ctx_stripped.input_views.is_fixed(1));

    // 3. Substituting a different pointer falls back to Borrowed (not Fixed).
    let substituted = [x_view, substituted_w];
    let ctx_sub = HostKernelContext::new_with_compiled_bindings(
        &substituted,
        &mut [],
        &bindings,
        HostContextScratch::default(),
    )
    .unwrap();
    assert_eq!(ctx_sub.inputs.len(), 2);
    assert!(!ctx_sub.input_views.is_fixed(1));
    assert_eq!(
        ctx_sub.input_value(1).unwrap().data_ptr(),
        alt_w.as_ptr().cast()
    );
}

struct ColdResolver(
    Arc<nxrt_loader::WeightStore>,
    std::sync::atomic::AtomicUsize,
);
impl nxrt_ir::graph_rewrite::InitializerResolver for ColdResolver {
    fn bytes<'a>(&'a self, weight: &'a nxrt_ir::WeightRef) -> Option<&'a [u8]> {
        self.0.bytes(weight)
    }
    fn retained_bytes(&self, weight: &nxrt_ir::WeightRef) -> Option<nxrt_ir::TensorBytes> {
        self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.0.retained_bytes(weight)
    }
}
struct InitializerProbe {
    owner: std::sync::Weak<HostInitializer>,
    pointer: usize,
    valid: std::sync::atomic::AtomicBool,
    events: Mutex<Vec<&'static str>>,
}
impl InitializerProbe {
    fn record(&self, event: &'static str) {
        let valid = self.owner.upgrade().is_some_and(|value| {
            value.data_ptr() as usize == self.pointer
                && value.byte_len() == 4
                && unsafe { std::slice::from_raw_parts(value.data_ptr().cast::<u8>(), 4) }
                    == [1, 2, 3, 4]
        });
        self.valid.fetch_and(valid, Ordering::SeqCst);
        self.events.lock().unwrap().push(event);
    }
}
#[repr(C)]
struct InitializerFactory {
    base: ort::OrtEpFactory,
    probe: Arc<InitializerProbe>,
}
#[repr(C)]
struct InitializerEp {
    base: ort::OrtEp,
    probe: Arc<InitializerProbe>,
}
unsafe extern "C" fn initializer_release_factory(raw: *mut ort::OrtEpFactory) -> ort::OrtStatusPtr {
    let factory = unsafe { Box::from_raw(raw.cast::<InitializerFactory>()) };
    factory.probe.record("factory");
    ptr::null_mut()
}
unsafe extern "C" fn initializer_release_ep(_: *mut ort::OrtEpFactory, raw: *mut ort::OrtEp) {
    let ep = unsafe { Box::from_raw(raw.cast::<InitializerEp>()) };
    ep.probe.record("ep");
}
unsafe extern "C" fn initializer_release_infos(
    raw: *mut ort::OrtEp,
    infos: *mut *mut ort::OrtNodeComputeInfo,
    len: usize,
) {
    unsafe {
        (&*raw.cast::<InitializerEp>()).probe.record("infos");
        for &info in std::slice::from_raw_parts(infos, len) {
            drop(Box::from_raw(info));
        }
    }
}
unsafe extern "C" fn initializer_create_state(
    _: *mut ort::OrtNodeComputeInfo,
    context: *mut ort::OrtNodeComputeContext,
    _: *mut *mut c_void,
) -> ort::OrtStatusPtr {
    let ep = unsafe { &*ort_ep_api() };
    let name = unsafe { ep.NodeComputeContext_NodeName.unwrap()(context) };
    if name.is_null() || unsafe { CStr::from_ptr(name) } != c"native_plugin_fused_0" {
        status_error("CreateState fixture expected the compiled fused-node name")
    } else {
        ptr::null_mut()
    }
}
unsafe extern "C" fn initializer_compute(
    _: *mut ort::OrtNodeComputeInfo,
    _: *mut c_void,
    _: *mut ort::OrtKernelContext,
) -> ort::OrtStatusPtr {
    ptr::null_mut()
}
unsafe extern "C" fn initializer_release_state(
    _: *mut ort::OrtNodeComputeInfo,
    state: *mut c_void,
) {
    let probe = unsafe { Box::from_raw(state.cast::<Arc<InitializerProbe>>()) };
    probe.record("state");
}
#[test]
#[cfg_attr(
    miri,
    ignore = "requires OS file mappings or the native dynamic loader; exercised by native unit and callback tests"
)]
fn cold_initializer_owners_survive_model_projection_and_all_runtime_release_callbacks() {
    use crate::abi::runtime::{PluginKernelShared, PluginRuntime};
    use nxrt_ir::{TensorData, WeightRef};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager};
    for external in [false, true] {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024,
            0,
        )));
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "cold actual books",
                Arc::new(()),
                books.clone(),
            )
            .unwrap();
        let domain = crate::resources::ResourceDomain::new(&manager);
        let funding = domain
            .register_funding(authority, "cold original maps")
            .unwrap();
        let token = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("nxrt-cold-{}-{token}.bin", std::process::id()));
        let unused_path = path.with_extension("unused");
        std::fs::write(&path, [0, 0, 1u8, 2, 3, 4, 0, 0]).unwrap();
        std::fs::write(&unused_path, [9u8; 8]).unwrap();
        let mut store = nxrt_loader::WeightStore::with_mapping_admission(Arc::new(
            crate::sources::ResourceMappingAdmission::new(funding).unwrap(),
        ));
        store.map_external(&path).unwrap();
        store.map_external(&unused_path).unwrap();
        let weight = if external {
            WeightRef::External {
                path: path.clone(),
                offset: 2,
                length: 4,
                dtype: DataType::Uint8,
                dims: vec![4],
            }
        } else {
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Uint8,
                vec![4],
                vec![1, 2, 3, 4],
            )))
        };
        let pointer = store.retained_bytes(&weight).unwrap().as_ptr() as usize;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let x = graph.create_named_value("x", DataType::Uint8, static_shape([4]));
        graph.add_input(x);
        let w = graph.create_named_value("w", DataType::Uint8, static_shape([4]));
        graph.set_initializer(w, weight);
        let z = graph.create_named_value("z", DataType::Uint8, static_shape([4]));
        graph.add_output(z);
        let unused = graph.create_named_value("unused", DataType::Uint8, static_shape([4]));
        graph.set_initializer(
            unused,
            WeightRef::External {
                path: unused_path.clone(),
                offset: 0,
                length: 4,
                dtype: DataType::Uint8,
                dims: vec![4],
            },
        );
        let other = graph.create_named_value("other", DataType::Uint8, static_shape([4]));
        graph.add_output(other);
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![z]));
        graph.insert_node(Node::new(
            NodeId(1),
            "Add",
            vec![Some(x), Some(unused)],
            vec![other],
        ));
        let resolver = ColdResolver(Arc::new(store), Default::default());
        let host = HostGraph::new(&graph, Some(domain.clone()), Some(&resolver)).unwrap();
        let claim = SubgraphClaim {
            ep_id: EpId(0),
            node_ids: vec![NodeId(0)],
            input_values: vec![x],
            output_values: vec![z],
            meta_def: None,
        };
        let claimed =
            HostGraph::new_for_claim(&graph, &claim, Some(domain.clone()), Some(&resolver))
                .unwrap();
        let reads = || resolver.1.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(reads(), 0);
        let mut first = ptr::null();
        let mut second = ptr::null();
        let initializer = value_ptr(&claimed.values[&w]);
        assert!(
            unsafe { host_value_info_get_initializer_value(initializer, &mut first) }.is_null()
        );
        assert!(
            unsafe { host_value_info_get_initializer_value(initializer, &mut second) }.is_null()
        );
        assert!(!first.is_null());
        assert_eq!(first, second);
        assert_eq!(ort_value_from_ptr(first).data_ptr() as usize, pointer);
        assert_eq!(reads(), usize::from(external));
        if external {
            let missing = HostGraph::new_for_claim(&graph, &claim, None, None).unwrap();
            let initializer = value_ptr(&missing.values[&w]);
            let status = unsafe { host_value_info_get_initializer_value(initializer, &mut second) };
            assert!(!status.is_null());
            assert!(second.is_null());
            let error =
                check_status(std::path::Path::new("fixture"), "Compile", status).unwrap_err();
            assert!(
                error.to_string().contains("no retained original backing"),
                "{error}"
            );
        }
        let fixed = claimed.fixed_compute_input(w).unwrap();
        if external {
            let fixed = fixed.expect("original external initializer is a fixed compute input");
            let view = fixed.view();
            assert_eq!(view.data.0 as usize, pointer);
            assert_eq!(
                view.backing,
                crate::TensorBacking::ExternalMmap(fixed.region)
            );
            assert_eq!(fixed.region.offset, 2);
            assert_eq!(fixed.region.len, 4);
            let resources = crate::resources::ExecutionResources::new(domain, vec![])
                .unwrap()
                .with_initializer_sources(resolver.0.retained_external_mappings())
                .unwrap();
            let source = resources.input_source(&view).unwrap().unwrap();
            assert_eq!(source.offset(), 2);
            assert_eq!(source.len(), 4);
            assert_eq!(source.backing_bytes().len(), 8);
        } else {
            assert!(fixed.is_none());
        }
        let mut owners = Vec::new();
        claimed.retain_initializer_owners(&mut owners);
        assert_eq!(
            owners.len(),
            1,
            "unclaimed file owners must not escape compilation"
        );
        assert_eq!(
            owners[0].data_ptr() as usize,
            pointer,
            "projection must retain original bytes without copy or remap"
        );
        assert!(matches!(
            owners[0].storage,
            HostOrtValueStorage::Retained(_)
        ));
        let probe = Arc::new(InitializerProbe {
            owner: Arc::downgrade(&owners[0]),
            pointer,
            valid: std::sync::atomic::AtomicBool::new(true),
            events: Mutex::new(Vec::new()),
        });
        let mut factory = Box::new(InitializerFactory {
            base: unsafe { std::mem::zeroed() },
            probe: probe.clone(),
        });
        factory.base.ReleaseEp = Some(initializer_release_ep);
        let mut ep = Box::new(InitializerEp {
            base: unsafe { std::mem::zeroed() },
            probe: probe.clone(),
        });
        ep.base.ReleaseNodeComputeInfos = Some(initializer_release_infos);
        let infos: Vec<_> = (0..2)
            .map(|_| {
                Box::into_raw(Box::new(unsafe {
                    std::mem::zeroed::<ort::OrtNodeComputeInfo>()
                }))
            })
            .collect();
        let runtime = Arc::new(PluginRuntime {
            initializer_owners: owners,
            path: "cold-fixture".into(),
            lib: crate::abi::code::NativeCodeImage::current_process(),
            factory: Box::into_raw(factory).cast(),
            ep: Box::into_raw(ep).cast(),
            release_factory: Some(initializer_release_factory),
            compute_infos: infos.clone(),
            registered_device: None,
            device: None,
        });
        let (provider, _) = scratch_provider(1024);
        let kernels: Vec<_> = infos
            .into_iter()
            .enumerate()
            .map(|(index, info)| {
                Arc::new(PluginKernelShared {
                    runtime: runtime.clone(),
                    info,
                    semantic_state: crate::abi::semantic_state::Declaration::Unknown(
                        "test plugin has no semantic declaration".into(),
                    ),
                    create_state: initializer_create_state,
                    compute_context: HostNode::fused(&graph, &claim, index)
                        .unwrap()
                        .compute_context(),
                    compute: initializer_compute,
                    release_state: Some(initializer_release_state),
                    states: Mutex::new(HashMap::from([(
                        std::thread::current().id(),
                        Box::into_raw(Box::new(probe.clone())).cast(),
                    )])),
                    index,
                    calls: std::sync::atomic::AtomicU64::new(0),
                    device_label: Arc::from("fixture"),
                    dynamic_output_dtypes: None,
                    host_provider: provider.clone(),
                    resource_domain: None,
                    scratch_peak: Arc::new(AtomicUsize::new(0)),
                    input_bindings: CompiledInputBindings::default(),
                    context_scratch: Mutex::new(Vec::new()),
                    device_contract: None,
                })
            })
            .collect();
        let mut state = ptr::null_mut();
        check_status(
            Path::new("cold-fixture"),
            "CreateState",
            kernels[0].call_create_state(&mut state),
        )
        .unwrap();
        drop(host);
        drop(claimed);
        drop(graph);
        drop(resolver);
        drop(runtime);
        #[cfg(unix)]
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(&unused_path).unwrap();
        assert_eq!(
            books.used(Tier::Host),
            if external { 8 } else { 0 },
            "only the original claimed mapping remains"
        );
        let mut kernels = kernels.into_iter();
        drop(kernels.next().unwrap());
        assert!(
            probe.owner.upgrade().is_some(),
            "remaining compute info still borrows initializer storage"
        );
        drop(kernels.next().unwrap());
        drop(kernels);
        assert!(probe.owner.upgrade().is_none());
        assert!(probe.valid.load(Ordering::SeqCst));
        assert_eq!(
            *probe.events.lock().unwrap(),
            ["state", "state", "infos", "ep", "factory"]
        );
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        #[cfg(not(unix))]
        std::fs::remove_file(&path).unwrap();
    }
}
#[test]
fn external_initializer_projection_without_original_owner_fails_before_any_file_io() {
    let weight = nxrt_ir::WeightRef::External {
        path: "/definitely/missing/nxrt-original-source.bin".into(),
        offset: 0,
        length: 4,
        dtype: DataType::Uint8,
        dims: vec![4],
    };
    let reason = match host_ort_value_for_weight(&weight, None) {
        Ok(_) => panic!("unowned external bytes must not be remapped"),
        Err(reason) => reason,
    };
    assert!(reason.contains("retained original backing") && reason.contains("retained_bytes"));
}

#[test]
fn plugin_host_exposes_semver_version_kvp_logger_session_options_and_model_editor() {
    let base = unsafe { &*ort_api_base() };
    let version = unsafe { CStr::from_ptr(base.GetVersionString.unwrap()()) }
        .to_str()
        .unwrap();
    assert_eq!(version, ort::ORT_VERSION);
    assert!(version.starts_with("1."));

    let api = unsafe { &*ort_api() };
    let ep_api = unsafe { &*ort_ep_api() };

    // Logger + Experimental + EpContextConfig callbacks
    let logger = host_default_logger();
    assert!(!logger.is_null());
    let mut severity = ort::ORT_LOGGING_LEVEL_VERBOSE;
    assert!(
        unsafe { api.Logger_GetLoggingSeverityLevel.unwrap()(logger, &mut severity) }.is_null()
    );
    assert_eq!(severity, ort::ORT_LOGGING_LEVEL_WARNING);
    assert!(unsafe { api.GetExperimentalFunction.unwrap()(c"unknown".as_ptr()) }.is_none());

    // KeyValuePairs round-trip + GetEnvConfigEntries
    let mut kvp = ptr::null_mut();
    unsafe {
        api.CreateKeyValuePairs.unwrap()(&mut kvp);
        api.AddKeyValuePair.unwrap()(kvp, c"k1".as_ptr(), c"v1".as_ptr());
        api.AddKeyValuePair.unwrap()(kvp, c"k2".as_ptr(), c"v2".as_ptr());
        assert_eq!(
            CStr::from_ptr(api.GetKeyValue.unwrap()(kvp, c"k1".as_ptr())),
            c"v1"
        );
        let (mut keys, mut vals, mut count) = (ptr::null(), ptr::null(), 0usize);
        api.GetKeyValuePairs.unwrap()(kvp, &mut keys, &mut vals, &mut count);
        assert_eq!(count, 2);
        // Removing via a key pointer returned by GetKeyValuePairs must not UAF.
        let borrowed_k1 = *keys;
        api.RemoveKeyValuePair.unwrap()(kvp, borrowed_k1);
        assert!(api.GetKeyValue.unwrap()(kvp, c"k1".as_ptr()).is_null());
        assert_eq!(
            CStr::from_ptr(api.GetKeyValue.unwrap()(kvp, c"k2".as_ptr())),
            c"v2"
        );
        api.ReleaseKeyValuePairs.unwrap()(kvp);

        let mut env_kvp = ptr::null_mut();
        assert!(ep_api.GetEnvConfigEntries.unwrap()(&mut env_kvp).is_null());
        assert!(!env_kvp.is_null());
        api.ReleaseKeyValuePairs.unwrap()(env_kvp);
    }

    // SessionOptions Create/Add/Clone/GetEntries/Release
    let mut opts = ptr::null_mut();
    let mut cloned = ptr::null_mut();
    unsafe {
        assert!(api.CreateSessionOptions.unwrap()(&mut opts).is_null());
        assert!(
            api.AddSessionConfigEntry.unwrap()(opts, c"ep.test.k".as_ptr(), c"val".as_ptr())
                .is_null()
        );
        assert!(api.CloneSessionOptions.unwrap()(opts, &mut cloned).is_null());
        let mut entries = ptr::null_mut();
        assert!(api.GetSessionOptionsConfigEntries.unwrap()(cloned, &mut entries).is_null());
        assert_eq!(
            CStr::from_ptr(api.GetKeyValue.unwrap()(entries, c"ep.test.k".as_ptr())),
            c"val"
        );
        api.ReleaseKeyValuePairs.unwrap()(entries);
        api.ReleaseSessionOptions.unwrap()(cloned);
        api.ReleaseSessionOptions.unwrap()(opts);
    }

    // ModelEditorApi::CreateNode + CreateOpAttr ownership transfer -> HostNode::into_plugin_ep_context_node
    let editor = unsafe { &*api.GetModelEditorApi.unwrap()() };
    let mut attr = ptr::null_mut();
    let v: i64 = 1;
    let mut node_ptr = ptr::null_mut();
    let in_names = [c"X".as_ptr()];
    let out_names = [c"Y".as_ptr()];
    unsafe {
        assert!(
            api.CreateOpAttr.unwrap()(
                c"main_context".as_ptr(),
                (&v as *const i64).cast(),
                1,
                ort::ORT_OP_ATTR_INT,
                &mut attr
            )
            .is_null()
        );
        // Duplicate handles must be rejected without consuming any slot.
        let mut dup_attrs = [attr, attr];
        let dup_status = editor.CreateNode.unwrap()(
            c"EPContext".as_ptr(),
            c"com.microsoft".as_ptr(),
            c"ctx_dup".as_ptr(),
            in_names.as_ptr(),
            in_names.len(),
            out_names.as_ptr(),
            out_names.len(),
            dup_attrs.as_mut_ptr(),
            dup_attrs.len(),
            &mut node_ptr,
        );
        assert!(!dup_status.is_null());
        assert!(node_ptr.is_null());
        assert!(!dup_attrs[0].is_null());
        api.ReleaseStatus.unwrap()(dup_status);

        let mut attrs = [attr];
        assert!(
            editor.CreateNode.unwrap()(
                c"EPContext".as_ptr(),
                c"com.microsoft".as_ptr(),
                c"ctx_0".as_ptr(),
                in_names.as_ptr(),
                in_names.len(),
                out_names.as_ptr(),
                out_names.len(),
                attrs.as_mut_ptr(),
                attrs.len(),
                &mut node_ptr
            )
            .is_null()
        );
        // Consumed slots are nulled so caller cleanup cannot double-free.
        assert!(attrs[0].is_null());
        api.ReleaseOpAttr.unwrap()(attrs[0]);
        let owned = Box::from_raw(node_ptr.cast::<HostNode<'static>>());
        let ctx_node = owned.into_plugin_ep_context_node();
        assert_eq!(ctx_node.op_type, "EPContext");
        assert_eq!(ctx_node.domain, "com.microsoft");
        assert_eq!(ctx_node.inputs, vec!["X"]);
        assert_eq!(ctx_node.outputs, vec!["Y"]);
        assert_eq!(ctx_node.attributes.len(), 1);
    }
}

#[test]
fn graph_value_info_consumers_flags_and_node_ep_name_match_ort_contract() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 21);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
    graph.add_output(y);

    let host =
        HostGraph::new_with_model_path(&graph, None, None, Some(Path::new("/tmp/m.onnx"))).unwrap();
    let api = unsafe { &*ort_api() };
    let x_info = value_ptr(&host.values[&x]);
    let y_info = value_ptr(&host.values[&y]);
    let node_ptr = (&*host.nodes[0] as *const HostNode).cast::<ort::OrtNode>();

    unsafe {
        let mut num_consumers = 0usize;
        assert!(api.ValueInfo_GetValueNumConsumers.unwrap()(x_info, &mut num_consumers).is_null());
        assert_eq!(num_consumers, 2);
        let mut c_nodes = [ptr::null(); 2];
        let mut c_idxs = [0i64; 2];
        assert!(
            api.ValueInfo_GetValueConsumers.unwrap()(
                x_info,
                c_nodes.as_mut_ptr(),
                c_idxs.as_mut_ptr(),
                2
            )
            .is_null()
        );
        assert_eq!(c_nodes, [node_ptr, node_ptr]);
        assert_eq!(c_idxs, [0, 1]);

        let (mut is_req_in, mut is_out) = (false, false);
        assert!(api.ValueInfo_IsRequiredGraphInput.unwrap()(x_info, &mut is_req_in).is_null());
        assert!(api.ValueInfo_IsGraphOutput.unwrap()(y_info, &mut is_out).is_null());
        assert!(is_req_in && is_out);

        let mut ep_name = ptr::null();
        assert!(api.Node_GetEpName.unwrap()(node_ptr, &mut ep_name).is_null());
        assert!(!ep_name.is_null());
        assert_eq!(CStr::from_ptr(ep_name), c"");
    }

    // Implicit subgraph capture is also reported with input index -1.
    let mut g2 = Graph::new();
    g2.set_opset_import(String::new(), 21);
    let cond = g2.create_named_value("cond", DataType::Bool, static_shape([1]));
    let cap = g2.create_named_value("cap", DataType::Float32, static_shape([2]));
    g2.add_input(cond);
    g2.add_input(cap);
    let out = g2.create_named_value("out", DataType::Float32, static_shape([2]));
    let if_id = g2.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![out]));
    let make_branch = || {
        let mut b = Graph::new();
        b.set_opset_import(String::new(), 21);
        let c_ref = b.create_named_value("cap", DataType::Float32, static_shape([2]));
        let b_out = b.create_named_value("b_out", DataType::Float32, static_shape([2]));
        b.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(c_ref)],
            vec![b_out],
        ));
        b.add_output(b_out);
        b
    };
    g2.set_subgraph(if_id, "then_branch", make_branch());
    g2.set_subgraph(if_id, "else_branch", make_branch());
    g2.add_output(out);
    let h2 = HostGraph::new(&g2, None, None).unwrap();
    let cap_info = value_ptr(&h2.values[&cap]);
    let if_ptr = (&*h2.nodes[0] as *const HostNode).cast::<ort::OrtNode>();
    unsafe {
        let mut n = 0usize;
        assert!(api.ValueInfo_GetValueNumConsumers.unwrap()(cap_info, &mut n).is_null());
        assert_eq!(n, 1);
        let mut nodes = [ptr::null()];
        let mut idxs = [0i64];
        assert!(
            api.ValueInfo_GetValueConsumers.unwrap()(
                cap_info,
                nodes.as_mut_ptr(),
                idxs.as_mut_ptr(),
                1
            )
            .is_null()
        );
        assert_eq!(nodes, [if_ptr]);
        assert_eq!(idxs, [-1]);
    }
}

#[test]
fn retained_initializers_reject_short_packed_payloads_and_mutable_aliases() {
    use nxrt_ir::{TensorData, WeightRef};
    for (dtype, dims, data) in [
        (DataType::Float32, vec![2], vec![0; 4]),
        (DataType::Int4, vec![3], vec![0; 1]),
    ] {
        let weight = WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, dims, data)));
        let reason = match host_ort_value_for_weight(&weight, None) {
            Err(reason) => reason,
            Ok(_) => {
                panic!("short immutable storage must not expose an out-of-bounds ABI pointer")
            }
        };
        assert!(reason.contains("requires") && reason.contains("retained original backing"));
    }
    let weight = WeightRef::Inline(Arc::new(TensorData::from_raw(
        DataType::Uint8,
        vec![4],
        vec![1, 2, 3, 4],
    )));
    let owner = host_ort_value_for_weight(&weight, None).unwrap().unwrap();
    let reader = owner.clone();
    let thread = std::thread::spawn(move || {
        assert_eq!(
            unsafe { std::slice::from_raw_parts(reader.data_ptr().cast::<u8>(), 4) },
            &[1, 2, 3, 4]
        );
    });
    let mut output = std::ptr::NonNull::<c_void>::dangling().as_ptr();
    let status =
        unsafe { host_get_tensor_mutable_data(owner.as_ort_value().cast_mut(), &mut output) };
    assert!(!status.is_null());
    assert!(output.is_null());
    release_status(status);
    thread.join().unwrap();
}

#[test]
fn retained_empty_initializer_accepts_overflowing_prefix_before_zero() {
    let weight = nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
        DataType::Uint8,
        vec![usize::MAX / 2, 3, 0],
        Vec::new(),
    )));
    let value = host_ort_value_for_weight(&weight, None).unwrap().unwrap();
    assert_eq!(value.byte_len(), 0);
    assert!(matches!(value.storage, HostOrtValueStorage::Retained(_)));
}

fn model_domain() -> crate::resources::ResourceDomain {
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
    let manager = ProcessMemoryManager::new().unwrap();
    let authority = manager
        .register_authority(
            nxrt_memory_api::DeviceKey::HOST,
            "graph model authority",
            Arc::new(()),
            Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                nxrt_memory_api::DeviceKey::HOST,
                0,
                128,
                0,
            ))),
        )
        .unwrap();
    {
        let domain = crate::resources::ResourceDomain::new(&manager);
        domain
            .register_funding(authority, "graph native resources")
            .unwrap();
        domain
    }
}

#[test]
fn compute_borrows_original_provenance_and_applies_input_output_offsets_once() {
    let source = [10u8, 20, 30, 40, 50];
    let shape = [2usize];
    let stride = [1i64];
    let tag = crate::TensorBacking::ExternalMmap(crate::ExternalMmapRegion {
        mapping_id: 7,
        offset: 4096,
        len: source.len(),
    });
    let inputs = [
        TensorView::new(
            crate::DevicePtr(source.as_ptr().cast()),
            DataType::Uint8,
            &shape,
            &stride,
            nxrt_ir::DeviceId::cpu(),
        )
        .with_byte_offset(1)
        .with_backing(tag),
        TensorView::absent(DataType::Uint8),
    ];
    let mut destination = [0xeeu8; 8];
    let mut outputs = [TensorMut::new(
        crate::DevicePtrMut(destination.as_mut_ptr().cast()),
        DataType::Uint8,
        &shape,
        &stride,
        nxrt_ir::DeviceId::cpu(),
    )
    .with_byte_offset(3)];
    let mut context = HostKernelContext::new(&inputs, &mut outputs).unwrap();
    let InputViews::Borrowed(original) = &context.input_views else {
        panic!("ordinary inputs must borrow their original descriptor slice");
    };
    assert_eq!(
        original.as_ptr(),
        inputs.as_ptr(),
        "no extra per-input provenance allocation/copy"
    );
    assert_eq!(context.input_views.get(0).unwrap().backing, tag);
    assert_eq!(context.input_views.get(0).unwrap().byte_offset, 1);
    let api = unsafe { &*ort_api() };
    let raw = (&mut context as *mut HostKernelContext).cast();
    unsafe {
        let mut count = 0;
        assert!(api.KernelContext_GetInputCount.unwrap()(raw, &mut count).is_null());
        assert_eq!(count, 2);
        let mut input = ptr::null();
        assert!(api.KernelContext_GetInput.unwrap()(raw, 0, &mut input).is_null());
        let mut data = ptr::null();
        assert!(api.GetTensorData.unwrap()(input, &mut data).is_null());
        assert_eq!(std::slice::from_raw_parts(data.cast::<u8>(), 2), &[20, 30]);
        assert!(api.KernelContext_GetInput.unwrap()(raw, 1, &mut input).is_null());
        assert!(input.is_null(), "omitted input keeps its positional slot");
        let dims = [2i64];
        let mut output = ptr::null_mut();
        assert!(
            api.KernelContext_GetOutput.unwrap()(raw, 0, dims.as_ptr(), dims.len(), &mut output)
                .is_null()
        );
        let mut writable = ptr::null_mut();
        assert!(api.GetTensorMutableData.unwrap()(output, &mut writable).is_null());
        *writable.cast::<u8>() = 77;
        *writable.cast::<u8>().add(1) = 88;
    }
    drop(context);
    assert_eq!(destination, [0xee, 0xee, 0xee, 77, 88, 0xee, 0xee, 0xee]);
}

#[test]
fn status_code_and_message_are_readable_through_public_ort_api() {
    let api = unsafe { &*ort_api() };
    unsafe {
        let status = api.CreateStatus.unwrap()(
            ort::ORT_INVALID_ARGUMENT,
            c"native arena has no prepared Step scope; prepare resources before execution".as_ptr(),
        );
        assert_eq!(api.GetErrorCode.unwrap()(status), ort::ORT_INVALID_ARGUMENT);
        let text = api.GetErrorMessage.unwrap()(status);
        assert_eq!(
            CStr::from_ptr(text).to_str().unwrap(),
            "native arena has no prepared Step scope; prepare resources before execution"
        );
        assert_eq!(text, api.GetErrorMessage.unwrap()(status));
        api.ReleaseStatus.unwrap()(status);
        api.ReleaseStatus.unwrap()(ptr::null_mut());
        assert_eq!(
            api.GetErrorCode.unwrap()(ptr::null()),
            ort::ORT_INVALID_ARGUMENT
        );
        assert!(!api.GetErrorMessage.unwrap()(ptr::null()).is_null());
    }
}

#[test]
fn live_unnamed_values_have_unique_stable_ort_identities_across_claims() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("__nxrt_value_1", DataType::Float32, static_shape([2]));
    let middle = graph.create_value(DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    let first = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(x)],
        vec![middle],
    ));
    let last = graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(middle)],
        vec![y],
    ));
    graph.add_output(y);
    let claim = SubgraphClaim {
        ep_id: EpId(0),
        node_ids: vec![first, last],
        input_values: vec![x],
        output_values: vec![y],
        meta_def: None,
    };
    let domain = model_domain();
    let host = HostGraph::new(&graph, Some(domain.clone()), None).unwrap();
    let selected =
        HostGraph::new_for_claim(&graph, &claim, host.resource_domain.clone(), None).unwrap();
    assert!(domain.is_same_domain(host.resource_domain.as_ref().unwrap()));
    assert!(domain.is_same_domain(selected.resource_domain.as_ref().unwrap()));
    let fused = HostNode::fused(&graph, &claim, 0).unwrap();
    let names: HashSet<_> = host
        .values
        .values()
        .map(|value| value.name.as_c_str())
        .collect();
    assert_eq!(names.len(), 3);
    assert!(names.iter().all(|name| !name.is_empty()));
    assert_eq!(host.values[&x].name, c"__nxrt_value_1");
    for id in [x, middle, y] {
        assert_eq!(host.values[&id].name, selected.values[&id].name);
    }
    // SAFETY: fused owns these boundary descriptors throughout this scope.
    unsafe {
        assert_eq!(
            (*fused.inputs[0].cast::<HostValueInfo>()).name,
            host.values[&x].name
        );
        assert_eq!(
            (*fused.outputs[0].cast::<HostValueInfo>()).name,
            host.values[&y].name
        );
        assert_eq!(
            (*host.nodes[1].inputs[0].cast::<HostValueInfo>()).name,
            host.values[&middle].name
        );
    }
    assert!(
        graph.value(middle).name.is_none(),
        "ABI naming must not mutate source IR"
    );
    assert_eq!(graph.value(y).name.as_deref(), Some(""));
}

#[test]
fn empty_named_values_bind_by_id_instead_of_aliasing_the_last_empty_name() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("", DataType::Float32, static_shape([1]));
    let y = graph.create_named_value("", DataType::Float32, static_shape([1]));
    let z = graph.create_value(DataType::Float32, static_shape([1]));
    graph.add_input(x);
    graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y]));
    graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(y)], vec![z]));
    graph.add_output(z);
    let host = HostGraph::new(&graph, None, None).unwrap();
    assert_eq!(host.nodes[0].inputs[0], value_ptr(&host.values[&x]));
    assert_eq!(host.nodes[1].inputs[0], value_ptr(&host.values[&y]));
    assert_ne!(host.values[&x].name, host.values[&y].name);
}

#[test]
fn anonymous_scope_values_do_not_shadow_names_captured_by_nested_bodies() {
    let mut root = Graph::new();
    let outer = root.create_named_value("__nxrt_value_0", DataType::Float32, static_shape([1]));
    root.add_input(outer);
    let domain = model_domain();
    let root_host = HostGraph::new(&root, Some(domain.clone()), None).unwrap();
    let lexical = HashMap::from([(
        "__nxrt_value_0".into(),
        value_ptr(&root_host.values[&outer]),
    )]);
    let mut grandchild = Graph::new();
    let capture =
        grandchild.create_named_value("__nxrt_value_0", DataType::Float32, static_shape([1]));
    let result = grandchild.create_value(DataType::Float32, static_shape([1]));
    grandchild.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(capture)],
        vec![result],
    ));
    grandchild.add_output(result);
    let mut child = Graph::new();
    child.set_opset_import(String::new(), 29);
    let anonymous = child.create_value(DataType::Float32, static_shape([1]));
    child.add_input(anonymous);
    let condition = child.create_named_value("condition", DataType::Bool, static_shape([]));
    child.add_input(condition);
    let output = child.create_value(DataType::Float32, static_shape([1]));
    let owner = child.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    child.set_subgraph(owner, "then_branch", grandchild.clone());
    child.set_subgraph(owner, "else_branch", grandchild);
    child.add_output(output);
    let child_host = HostGraph::new_with_order(
        &child,
        child.topological_order().unwrap(),
        child.inputs().to_vec(),
        child.outputs().to_vec(),
        1,
        HostGraphScope {
            initializer_resolver: None,
            opsets: root.opset_imports(),
            values: &lexical,
            ir_version: None,
            model_metadata: root.model_metadata_props.clone(),
            resource_domain: root_host.resource_domain.clone(),
            model_path: None,
        },
    )
    .unwrap();
    assert!(domain.is_same_domain(child_host.resource_domain.as_ref().unwrap()));
    assert_eq!(child_host.nodes[0].subgraphs.len(), 2);
    for (_, nested) in &child_host.nodes[0].subgraphs {
        assert!(domain.is_same_domain(nested.resource_domain.as_ref().unwrap()));
    }
    assert_ne!(
        child_host.values[&anonymous].name,
        root_host.values[&outer].name
    );
    assert_eq!(
        child_host.nodes[0].implicit_inputs,
        [value_ptr(&root_host.values[&outer])]
    );
}

#[test]
fn duplicate_named_values_fail_before_plugin_topology_can_be_aliased() {
    let mut graph = Graph::new();
    graph.create_named_value("same", DataType::Float32, static_shape([1]));
    graph.create_named_value("same", DataType::Float32, static_shape([1]));
    let reason = HostGraph::new(&graph, None, None).err().unwrap();
    assert!(reason.contains("duplicate value name \"same\""), "{reason}");
}

#[test]
fn model_metadata_callbacks_preserve_owner_lookup_and_allocator_contracts() {
    let mut graph = Graph::new();
    graph.model_metadata_props = [
        ("unicode", "专家"),
        ("empty", ""),
        ("invalid", "a\0b"),
        ("duplicate", "1"),
        ("duplicate", "2"),
    ]
    .into_iter()
    .map(|(key, value)| nxrt_ir::onnx::StringStringEntryProto {
        key: key.into(),
        value: value.into(),
    })
    .collect();
    let host = HostGraph::new(&graph, None, None).unwrap();
    // SAFETY: use only this host's valid API handles; every returned status,
    // metadata owner and allocation is released by its paired callback.
    unsafe {
        let api = &*host_get_api(ort::ORT_API_VERSION);
        let mut metadata = ptr::null_mut();
        assert!(
            (api.Graph_GetModelMetadata.unwrap())(host.as_ort_graph(), &mut metadata).is_null()
        );
        drop(host);
        drop(graph);
        let mut allocator = ptr::null_mut();
        assert!((api.GetAllocatorWithDefaultOptions.unwrap())(&mut allocator).is_null());
        for (key, expected) in [
            (c"unicode", Some("专家")),
            (c"empty", Some("")),
            (c"missing", None),
        ] {
            let mut value = ptr::null_mut();
            assert!(
                (api.ModelMetadataLookupCustomMetadataMap.unwrap())(
                    metadata,
                    allocator,
                    key.as_ptr(),
                    &mut value
                )
                .is_null()
            );
            if let Some(expected) = expected {
                assert_eq!(CStr::from_ptr(value).to_str().unwrap(), expected);
                ((*allocator).Free.unwrap())(allocator, value.cast());
            } else {
                assert!(value.is_null());
            }
        }
        for key in [c"invalid", c"duplicate"] {
            let mut value = ptr::null_mut();
            let status = (api.ModelMetadataLookupCustomMetadataMap.unwrap())(
                metadata,
                allocator,
                key.as_ptr(),
                &mut value,
            );
            assert!(!status.is_null());
            assert!(value.is_null());
            (api.ReleaseStatus.unwrap())(status);
        }
        for bytes in [0, 1, 17, 4096] {
            let memory = ((*allocator).Alloc.unwrap())(allocator, bytes);
            assert!(!memory.is_null());
            assert_eq!(memory as usize % ABI_ALLOC_ALIGNMENT, 0);
            if bytes != 0 {
                ptr::write_bytes(memory, 0xa5, bytes);
            }
            ((*allocator).Free.unwrap())(allocator, memory);
        }
        assert!(((*allocator).Alloc.unwrap())(allocator, usize::MAX).is_null());
        ((*allocator).Free.unwrap())(allocator, ptr::null_mut());
        (api.ReleaseModelMetadata.unwrap())(metadata);
    }
}

#[test]
fn initializer_constness_uses_ir_mutability_semantics() {
    for (version, expected) in [(Some(3), true), (Some(11), false), (None, false)] {
        let mut graph = Graph::new();
        graph.ir_version = version;
        let value = graph.create_named_value("default", DataType::Float32, static_shape([1]));
        graph.add_input(value);
        graph.add_output(value);
        graph.set_initializer(
            value,
            nxrt_ir::WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    2f32.to_le_bytes().to_vec(),
                )
                .into(),
            ),
        );
        let host = HostGraph::new(&graph, None, None).unwrap();
        let mut constant = !expected;
        assert!(
            unsafe {
                host_value_info_is_constant_initializer(
                    value_ptr(&host.values[&value]),
                    &mut constant,
                )
            }
            .is_null()
        );
        assert_eq!(
            constant, expected,
            "IR {version:?} must not turn an overridable default into a cached constant"
        );
    }
}

#[test]
fn graph_metadata_distinguishes_unknown_rank_scalar_and_named_symbols() {
    let mut graph = Graph::new();
    let unknown = graph.create_named_value("unknown", DataType::Float32, vec![]);
    graph.mark_value_shape_unknown(unknown);
    let scalar = graph.create_named_value("scalar", DataType::Float32, vec![]);
    let n = graph.intern_symbol("n");
    let symbolic = graph.create_named_value(
        "symbolic",
        DataType::Float32,
        vec![Dim::Symbolic(n), Dim::Static(2)],
    );
    let unknown = HostTensorTypeAndShapeInfo::for_value(&graph, graph.value(unknown)).unwrap();
    let scalar = HostTensorTypeAndShapeInfo::for_value(&graph, graph.value(scalar)).unwrap();
    let symbolic = HostTensorTypeAndShapeInfo::for_value(&graph, graph.value(symbolic)).unwrap();
    let pointer = |info: &HostTensorTypeAndShapeInfo| {
        (info as *const HostTensorTypeAndShapeInfo).cast::<ort::OrtTensorTypeAndShapeInfo>()
    };
    assert!(!unsafe { host_has_shape(pointer(&unknown)) });
    assert!(unsafe { host_has_shape(pointer(&scalar)) });
    let mut count = usize::MAX;
    assert!(unsafe { host_get_tensor_shape_element_count(pointer(&scalar), &mut count) }.is_null());
    assert_eq!(count, 1);
    let error = unsafe { host_get_tensor_shape_element_count(pointer(&unknown), &mut count) };
    assert!(!error.is_null());
    release_status(error);
    let mut names = [ptr::null(); 2];
    assert!(
        unsafe { host_get_symbolic_dimensions(pointer(&symbolic), names.as_mut_ptr(), 2) }
            .is_null()
    );
    assert_eq!(unsafe { CStr::from_ptr(names[0]) }, c"n");
    assert_eq!(unsafe { CStr::from_ptr(names[1]) }, c"");
    assert_eq!(symbolic.dims.as_deref(), Some(&[-1_i64, 2][..]));
}

#[test]
fn dynamic_plugin_outputs_allocate_once_and_reject_shape_changes() {
    let mut context =
        HostKernelContext::dynamic(&[], &[DataType::Float32, DataType::Float32], &[true, false])
            .unwrap();
    let context_ptr = (&raw mut context).cast::<ort::OrtKernelContext>();
    let mut value = ptr::null_mut();
    assert!(
        unsafe { host_kernel_context_get_output(context_ptr, 0, [2i64].as_ptr(), 1, &mut value) }
            .is_null()
    );
    assert!(!value.is_null());
    assert_eq!(context.outputs[0].byte_len(), 8);
    assert!(
        unsafe { host_kernel_context_get_output(context_ptr, 0, [2i64].as_ptr(), 1, &mut value) }
            .is_null()
    );
    let error =
        unsafe { host_kernel_context_get_output(context_ptr, 0, [4i64].as_ptr(), 1, &mut value) };
    assert!(!error.is_null());
    release_status(error);
    assert!(
        unsafe { host_kernel_context_get_output(context_ptr, 1, ptr::null(), 0, &mut value) }
            .is_null()
    );
    assert!(value.is_null());
    let outputs = context.into_dynamic_outputs().unwrap();
    assert_eq!(outputs[0].as_ref().unwrap().shape, [2]);
    assert!(outputs[1].is_none());
    let context = HostKernelContext::dynamic(&[], &[DataType::Float32], &[true]).unwrap();
    assert!(
        context
            .into_dynamic_outputs()
            .unwrap_err()
            .to_string()
            .contains("did not allocate")
    );
}

#[test]
fn caller_sized_tail_exposes_only_certified_loan_and_requires_exact_acquisition() {
    let mut compact = [0_u16; 2];
    let mut ordinary = [0_u16; 2];
    let view = |ptr: *mut u16| {
        TensorMut::new(
            crate::DevicePtrMut(ptr.cast()),
            DataType::Float16,
            &[1, 1, 2, 1],
            &[2, 2, 1, 1],
            nxrt_ir::DeviceId::cpu(),
        )
    };
    let mut outputs = [
        view(compact.as_mut_ptr()).mark_compact_kv_tail(),
        view(ordinary.as_mut_ptr()),
    ];
    let mut context = HostKernelContext::new(&[], &mut outputs).unwrap();
    let ctx = (&raw mut context).cast::<ort::OrtKernelContext>();
    assert_eq!(unsafe { bound_output_extent(ctx, 0, 2) }, 2);
    assert_eq!(unsafe { bound_output_extent(ctx, 1, 2) }, -1);
    let mut value = ptr::null_mut();
    let error =
        unsafe { host_kernel_context_get_output(ctx, 0, [1_i64, 1, 3, 1].as_ptr(), 4, &mut value) };
    assert!(!error.is_null());
    release_status(error);
    assert!(context.require_compact_kv_outputs_acquired().is_err());
    let status =
        unsafe { host_kernel_context_get_output(ctx, 0, [1_i64, 1, 2, 1].as_ptr(), 4, &mut value) };
    assert!(status.is_null());
    context.require_compact_kv_outputs_acquired().unwrap();
}

#[test]
fn dynamic_plugin_outputs_honor_bound_storage_and_validate_both_kinds() {
    let mut buffer = [0.0_f32; 2];
    let address = buffer.as_mut_ptr().cast();
    let mut bound = [
        Some(TensorMut::new(
            crate::DevicePtrMut(address),
            DataType::Float32,
            &[2],
            &[1],
            nxrt_ir::DeviceId::cpu(),
        )),
        None,
    ];
    let mut context =
        HostKernelContext::dynamic(&[], &[DataType::Float32, DataType::Float32], &[true, true])
            .unwrap();
    context.bind_dynamic_outputs(&mut bound).unwrap();
    let context_ptr = (&raw mut context).cast::<ort::OrtKernelContext>();
    let mut value = ptr::null_mut();
    // SAFETY: each call receives a live context and the stated number of dimensions.
    let wrong =
        unsafe { host_kernel_context_get_output(context_ptr, 0, [3_i64].as_ptr(), 1, &mut value) };
    assert!(!wrong.is_null());
    release_status(wrong);
    assert!(
        unsafe { host_kernel_context_get_output(context_ptr, 0, [2_i64].as_ptr(), 1, &mut value) }
            .is_null()
    );
    assert!(matches!(
        context.outputs[0].storage,
        HostOrtValueStorage::Borrowed { ptr, len: 8 } if ptr == address
    ));
    assert!(
        unsafe { host_kernel_context_get_output(context_ptr, 1, [1_i64].as_ptr(), 1, &mut value) }
            .is_null()
    );
    let outputs = context.into_dynamic_outputs().unwrap();
    assert!(outputs[0].is_none());
    assert_eq!(outputs[1].as_ref().unwrap().bytes.len(), 4);

    let mut missing =
        HostKernelContext::dynamic(&[], &[DataType::Float32, DataType::Float32], &[true, true])
            .unwrap();
    missing.bind_dynamic_outputs(&mut bound).unwrap();
    assert!(
        missing
            .into_dynamic_outputs()
            .unwrap_err()
            .to_string()
            .contains("did not acquire")
    );
}

#[test]
fn dynamic_plugin_get_output_handles_zero_rows_and_failed_call_retry() {
    // Each Compute owns its output context; a failed allocation is never
    // published and cannot poison the next call's storage/shape.
    for rows in [4i64, 1, 0, -1, 2] {
        let mut context = HostKernelContext::dynamic(&[], &[DataType::Float32], &[true]).unwrap();
        let raw = (&raw mut context).cast::<ort::OrtKernelContext>();
        let mut output = ptr::null_mut();
        let status =
            unsafe { host_kernel_context_get_output(raw, 0, [rows].as_ptr(), 1, &mut output) };
        if rows < 0 {
            assert!(!status.is_null());
            release_status(status);
            assert!(context.into_dynamic_outputs().is_err());
            continue;
        }
        assert!(status.is_null() && !output.is_null());
        let outputs = context.into_dynamic_outputs().unwrap();
        let output = outputs[0].as_ref().unwrap();
        assert_eq!(output.shape, [rows as usize]);
        assert_eq!(output.dtype, DataType::Float32);
        assert_eq!(output.bytes.len(), rows as usize * 4);
    }
}

#[test]
fn dynamic_plugin_output_overflow_never_publishes_a_partial_payload() {
    let mut context = HostKernelContext::dynamic(&[], &[DataType::Float32], &[true]).unwrap();
    let raw = (&raw mut context).cast::<ort::OrtKernelContext>();
    let mut output = ptr::null_mut();
    let status = unsafe {
        host_kernel_context_get_output(raw, 0, [i64::MAX, i64::MAX].as_ptr(), 2, &mut output)
    };
    assert!(!status.is_null());
    release_status(status);
    assert!(output.is_null());
    assert_eq!(context.outputs[0].byte_len(), 0);
    assert!(context.into_dynamic_outputs().is_err());
}

#[test]
fn tensor_attribute_values_own_numeric_and_string_payloads() {
    for tensor in [
        nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![2],
            [1f32, 2.].into_iter().flat_map(f32::to_le_bytes).collect(),
        ),
        nxrt_ir::TensorData {
            name: None,
            dtype: DataType::String,
            dims: vec![2],
            data: vec![].into(),
            strings: vec![b"a\0b".to_vec(), vec![]].into(),
        },
    ] {
        let attr = HostOpAttr {
            name: c"value".into(),
            attr: Attribute::Tensor(tensor.clone()),
        };
        let mut value = ptr::null_mut();
        assert!(unsafe { host_tensor_attribute((&raw const attr).cast(), &mut value) }.is_null());
        drop(attr);
        assert_eq!(
            ort_value_from_ptr(value).tensor.dims.as_deref(),
            Some(&[2_i64][..])
        );
        if tensor.dtype == DataType::String {
            let mut len = 0;
            assert!(unsafe { host_string_tensor_data_length(value, &mut len) }.is_null());
            assert_eq!(len, 3);
            let mut bytes = vec![0u8; len];
            let mut offsets = [0usize; 2];
            assert!(
                unsafe {
                    host_string_tensor_content(
                        value,
                        bytes.as_mut_ptr().cast(),
                        len,
                        offsets.as_mut_ptr(),
                        2,
                    )
                }
                .is_null()
            );
            assert_eq!(bytes, b"a\0b");
            assert_eq!(offsets, [0, 3]);
        } else {
            assert_eq!(ort_value_from_ptr(value).byte_len(), 8);
            let mut writable = ptr::null_mut();
            assert!(unsafe { host_get_tensor_mutable_data(value, &mut writable) }.is_null());
            assert_ne!(writable.cast::<u8>().cast_const(), tensor.data.as_ptr());
            let original = tensor.data[0];
            unsafe {
                *writable.cast::<u8>() ^= 0xff;
            }
            assert_eq!(
                tensor.data[0], original,
                "mutable ABI storage must not alter the shared IR constant"
            );
        }
        unsafe { host_release_value(value) };
    }
}

#[test]
fn nested_graph_projection_preserves_names_parent_links_and_inherited_opsets() {
    let mut body = Graph::new();
    let x = body.create_named_value("captured", DataType::Float32, static_shape([2]));
    let y = body.create_named_value("result", DataType::Float32, static_shape([2]));
    body.add_output(y);
    body.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    let mut graph = Graph::new();
    graph.ir_version = Some(11);
    graph.set_opset_import(String::new(), 24);
    let cond = graph.create_named_value("cond", DataType::Bool, vec![]);
    let result = graph.create_named_value("result", DataType::Float32, static_shape([2]));
    graph.add_input(cond);
    let captured = graph.create_named_value("captured", DataType::Float32, static_shape([2]));
    graph.add_input(captured);
    graph.add_output(result);
    let node = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![result]));
    graph.set_subgraph(node, "then_branch", body.clone());
    graph.set_subgraph(node, "else_branch", body);
    let host = HostGraph::new(&graph, None, None).unwrap();
    let parent = (&*host.nodes[0] as *const HostNode).cast::<ort::OrtNode>();
    // Moving the outer owner must not invalidate child or parent pointers.
    let moved = Box::new(host);
    let mut count = 0;
    assert!(unsafe { host_node_get_num_subgraphs(parent, &mut count) }.is_null());
    assert_eq!(count, 2);
    let mut graphs = vec![ptr::null(); count];
    let mut names = vec![ptr::null(); count];
    assert!(
        unsafe { host_node_get_subgraphs(parent, graphs.as_mut_ptr(), count, names.as_mut_ptr()) }
            .is_null()
    );
    let names = names
        .iter()
        .map(|name| unsafe { CStr::from_ptr(*name) }.to_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(names, ["else_branch", "then_branch"]);
    for body in graphs {
        let mut ir_version = 0;
        assert!(unsafe { host_graph_ir_version(body, &mut ir_version) }.is_null());
        assert_eq!(ir_version, 11, "nested bodies inherit the model IR version");
        let mut reported_parent = ptr::null();
        assert!(unsafe { host_graph_get_parent_node(body, &mut reported_parent) }.is_null());
        assert_eq!(reported_parent, parent);
        let mut body_nodes = [ptr::null(); 1];
        assert!(unsafe { host_graph_get_nodes(body, body_nodes.as_mut_ptr(), 1) }.is_null());
        let mut version = 0;
        assert!(unsafe { host_node_get_since_version(body_nodes[0], &mut version) }.is_null());
        assert_eq!(version, 24);
    }
    let mut root_parent = parent;
    assert!(
        unsafe { host_graph_get_parent_node(moved.as_ort_graph(), &mut root_parent) }.is_null()
    );
    assert!(root_parent.is_null());
    let status = unsafe { host_node_get_subgraphs(parent, ptr::null_mut(), 0, ptr::null_mut()) };
    assert!(!status.is_null());
    release_status(status);
    let status = unsafe { host_node_get_num_subgraphs(ptr::null(), &mut count) };
    assert!(!status.is_null());
    release_status(status);
}

#[test]
fn projects_graph_and_records_fused_claim_boundaries() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 21);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    let z = graph.create_named_value("z", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(z);
    let n0 = graph.insert_node(Node::new(NodeId(999), "Relu", vec![Some(x)], vec![y]));
    let n1 = graph.insert_node(Node::new(
        NodeId(999),
        "Add",
        vec![Some(y), Some(x)],
        vec![z],
    ));

    let host = HostGraph::new(&graph, None, None).expect("host graph");
    let mut count = 0usize;
    unsafe { host_graph_get_num_nodes(host.as_ort_graph(), &mut count) };
    assert_eq!(count, 2);
    let mut nodes = vec![ptr::null(); count];
    unsafe { host_graph_get_nodes(host.as_ort_graph(), nodes.as_mut_ptr(), count) };
    let mut support = HostSupportInfo::default();
    unsafe {
        host_ep_graph_support_info_add_nodes_to_fuse(
            &mut support as *mut HostSupportInfo as *mut ort::OrtEpGraphSupportInfo,
            nodes.as_ptr(),
            nodes.len(),
            ptr::null(),
        )
    };
    let claims = support.into_claims(&graph, EpId(7));
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0].node_ids, vec![n0, n1]);
    assert_eq!(claims[0].input_values, vec![x]);
    assert_eq!(claims[0].output_values, vec![z]);
}

fn strict_device_port_order_fixture() -> (Graph, SubgraphClaim, [nxrt_ir::ValueId; 2]) {
    let mut graph = Graph::new();
    graph.set_opset_import("", 21);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    let w = graph.create_named_value("weight", DataType::Float32, static_shape([2]));
    let spare = graph.create_named_value("unused_weight", DataType::Float32, static_shape([2]));
    let a = graph.create_named_value("a", DataType::Float32, static_shape([2]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([2]));
    let c = graph.create_named_value("c", DataType::Float32, static_shape([2]));
    graph.set_inputs(vec![y, x]);
    graph.set_outputs(vec![c, a, b]);
    for (id, fill) in [(w, 0), (spare, 42)] {
        graph.set_initializer(
            id,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2],
                vec![fill; 8],
            ))),
        );
    }
    let add = graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![a]));
    let mut split = Node::new(NodeId(0), "Split", vec![Some(y)], vec![b, c]);
    split
        .attributes
        .insert("num_outputs".into(), Attribute::Int(2));
    let split = graph.insert_node(split);
    crate::abi::device::Partition::new(&graph).expect("valid strict Device contract");
    let support = HostSupportInfo {
        fused_groups: vec![(vec![add, split], true)],
    };
    let [(claim, owns_initializers)]: [(SubgraphClaim, bool); 1] = support
        .into_claims_with_ownership(&graph, EpId(0))
        .try_into()
        .expect("one owned claim");
    assert!(owns_initializers);
    assert_eq!(claim.input_values, [x, w, y]);
    assert_eq!(claim.output_values, [a, b, c]);
    (graph, claim, [w, spare])
}

#[test]
fn strict_device_ports_project_declared_order_without_reordering_kernel_slots() {
    let (graph, mut claim, [weight, spare]) = strict_device_port_order_fixture();
    let nodes = claim.node_ids.clone();
    let [c, a, b] = graph.outputs() else {
        panic!("fixture declares three outputs");
    };
    crate::abi::device::canonicalize_complete_claim(&graph, std::slice::from_mut(&mut claim))
        .unwrap();
    assert_eq!(claim.node_ids, nodes);
    assert_eq!(claim.input_values, graph.inputs());
    assert_eq!(claim.output_values, [*c, *a, *b]);

    let projected = HostGraph::new_for_claim(&graph, &claim, None, None).unwrap();
    let value = |id| ptr::from_ref(projected.values[&id].as_ref()).cast::<ort::OrtValueInfo>();
    let [y, x] = graph.inputs() else {
        panic!("fixture declares two runtime inputs");
    };
    assert_eq!(projected.inputs, [value(*y), value(*x)]);
    assert_eq!(projected.initializers, [value(weight)]);
    assert!(projected.values[&spare].initializer().unwrap().is_none());
    assert_eq!(projected.outputs, [value(*c), value(*a), value(*b)]);
    let split = &projected.nodes[projected.node_index[&nodes[1]]];
    assert_eq!(split.outputs, [value(*b), value(*c)]);

    let fused = HostNode::fused(&graph, &claim, 0).unwrap();
    let fused_ports = fused
        .owned_values
        .iter()
        .map(|value| value.id)
        .collect::<Vec<_>>();
    assert_eq!(fused_ports, [*y, *x, *c, *a, *b]);
}

#[test]
fn strict_device_ports_allow_only_unused_initializers_not_unused_runtime_inputs() {
    let (mut graph, claim, _) = strict_device_port_order_fixture();
    let x = claim.input_values[0];
    graph.set_node_inputs(claim.node_ids[0], vec![Some(x), Some(x)]);
    crate::abi::device::Partition::new(&graph).expect("unused weights do not require bindings");
    assert!(crate::abi::device::referenced_initializers(&graph).is_empty());
    let mut claims = HostSupportInfo {
        fused_groups: vec![(claim.node_ids, false)],
    }
    .into_claims(&graph, EpId(0));
    crate::abi::device::canonicalize_complete_claim(&graph, &mut claims).unwrap();
    let projected = HostGraph::new_for_claim(&graph, &claims[0], None, None).unwrap();
    assert!(projected.initializers.is_empty());

    let unused_input =
        graph.create_named_value("unused_input", DataType::Float32, static_shape([2]));
    graph.add_input(unused_input);
    let error = crate::abi::device::Partition::new(&graph).err().unwrap();
    assert!(error.to_string().contains("every node and explicit input"));
}

#[test]
fn strict_device_ports_reject_incomplete_extra_or_duplicate_claims() {
    let (graph, claim, [weight, spare]) = strict_device_port_order_fixture();
    let checked = |bad: &mut [SubgraphClaim], expected: &str| {
        let error = crate::abi::device::canonicalize_complete_claim(&graph, bad).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    };
    checked(&mut [], "one complete claim");
    checked(&mut [claim.clone(), claim.clone()], "one complete claim");
    let mut bad = claim.clone();
    bad.node_ids.pop();
    checked(
        std::slice::from_mut(&mut bad),
        "every graph node exactly once",
    );
    bad.node_ids = vec![claim.node_ids[0]; claim.node_ids.len()];
    checked(
        std::slice::from_mut(&mut bad),
        "every graph node exactly once",
    );

    for (inputs, outputs, message) in [
        (
            vec![claim.input_values[0], weight],
            claim.output_values.clone(),
            "claim inputs",
        ),
        (
            graph.inputs().to_vec(),
            claim.output_values.clone(),
            "claim inputs",
        ),
        (
            [claim.input_values.as_slice(), &[graph.outputs()[0]]].concat(),
            claim.output_values.clone(),
            "claim inputs",
        ),
        (
            [claim.input_values.as_slice(), &[spare]].concat(),
            claim.output_values.clone(),
            "claim inputs",
        ),
        (
            vec![claim.input_values[0], weight, weight],
            claim.output_values.clone(),
            "claim inputs",
        ),
        (
            claim.input_values.clone(),
            graph.outputs()[1..].to_vec(),
            "claim outputs",
        ),
        (
            claim.input_values.clone(),
            [claim.output_values.as_slice(), &[weight]].concat(),
            "claim outputs",
        ),
        (
            claim.input_values.clone(),
            vec![graph.outputs()[0]; graph.outputs().len()],
            "claim outputs",
        ),
    ] {
        let mut bad = SubgraphClaim {
            input_values: inputs.clone(),
            output_values: outputs.clone(),
            ..claim.clone()
        };
        checked(std::slice::from_mut(&mut bad), message);
        assert_eq!(bad.input_values, inputs);
        assert_eq!(bad.output_values, outputs);
    }
}

struct ScratchProvider {
    pool: nxrt_memory_governor::HostWorkspacePool,
    loans: AtomicUsize,
    returns: AtomicUsize,
    reject_return: std::sync::atomic::AtomicBool,
    quarantined: Mutex<Vec<crate::WorkspaceAllocation>>,
}
impl crate::ExecutionProvider for ScratchProvider {
    fn name(&self) -> &str {
        "host_scratch_test"
    }
    fn device_type(&self) -> nxrt_ir::DeviceType {
        nxrt_ir::DeviceType::Cpu
    }
    fn device_id(&self) -> nxrt_ir::DeviceId {
        nxrt_ir::DeviceId::cpu()
    }
    fn initialize(&mut self, _: &crate::EpConfig) -> Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }
    fn supports_op(
        &self,
        _: &Node,
        _: u64,
        _: &[nxrt_ir::Shape],
        _: &[DataType],
        _: &[nxrt_ir::TensorLayout],
    ) -> crate::KernelMatch {
        crate::KernelMatch::unsupported("scratch-only test provider has no kernels")
    }
    fn get_kernel(&self, _: &Node, _: &[Vec<usize>], _: u64) -> Result<Box<dyn crate::Kernel>> {
        unreachable!("scratch-only provider")
    }
    fn allocate(&self, _: usize, _: usize) -> Result<crate::DeviceBuffer> {
        unreachable!("use configured workspace lane")
    }
    fn deallocate(&self, _: crate::DeviceBuffer) -> Result<()> {
        unreachable!("return configured workspace lane")
    }
    fn copy(&self, _: &crate::DeviceBuffer, _: &mut crate::DeviceBuffer, _: usize) -> Result<()> {
        unreachable!("scratch-only provider")
    }
    fn copy_async(
        &self,
        _: &crate::DeviceBuffer,
        _: &mut crate::DeviceBuffer,
        _: usize,
    ) -> Result<crate::Fence> {
        unreachable!("scratch-only provider")
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
    fn allocate_workspace(
        &self,
        capacity: crate::CapacityRange,
        alignment: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> Result<crate::WorkspaceAllocation> {
        self.loans.fetch_add(1, Ordering::Relaxed);
        let owner = self
            .pool
            .checkout(capacity, alignment, role)
            .map_err(|source| EpError::Backend {
                operation: "test Host workspace admission",
                source: Box::new(source),
            })?;
        Ok(crate::WorkspaceAllocation::new(
            crate::DeviceBuffer::from_managed_allocation(owner, nxrt_ir::DeviceId::cpu()),
        ))
    }
    fn deallocate_workspace(&self, allocation: crate::WorkspaceAllocation) -> Result<()> {
        let call = self.returns.fetch_add(1, Ordering::Relaxed) + 1;
        if self.reject_return.load(Ordering::Relaxed) {
            self.quarantined.lock().unwrap().push(allocation);
            return Err(EpError::KernelFailed(format!(
                "test Host workspace return refused (call #{call}); owner quarantined with funding intact"
            )));
        }
        let buffer = allocation.into_buffer();
        let crate::BoundBufferOwnership::Managed(owner) = buffer.into_bound_ownership().unwrap()
        else {
            panic!("managed test owner")
        };
        self.pool
            .recycle_completed(owner)
            .map_err(|error| EpError::KernelFailed(format!("test Host workspace return: {error}")))
    }
}
fn scratch_provider(
    budget: u64,
) -> (
    Arc<ScratchProvider>,
    Arc<nxrt_memory_governor::LedgerGovernor>,
) {
    use nxrt_memory_governor::{
        HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
    };
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        nxrt_memory_api::DeviceKey::HOST,
        0,
        budget,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let provider = Arc::new(ScratchProvider {
        pool: HostWorkspacePool::governed(&manager, books.clone()).unwrap(),
        loans: AtomicUsize::new(0),
        returns: AtomicUsize::new(0),
        reject_return: std::sync::atomic::AtomicBool::new(false),
        quarantined: Mutex::new(Vec::new()),
    });
    (provider, books)
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH, ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 and Metal"]
fn mlx_native_device_add_readback_and_quarantine() {
    use crate::{DevicePtr, DevicePtrMut, Kernel};
    use nxrt_ir::{DeviceId, static_shape};

    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set NXRT_MLX_PLUGIN_PATH");
    // SAFETY: the pinned MLX fixture submits only the Add result and its
    // dependencies; its D2H transfer evaluates that array before returning.
    let library = unsafe {
        crate::abi::PluginLibrary::open(Path::new(&path))
            .unwrap()
            .with_device_execution()
    };
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let shape = [2, 3];
    let strides = [3, 1];
    let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
    let y = graph.create_named_value("y", DataType::Float32, static_shape(shape));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
    let (host, _) = scratch_provider(1024);
    let (claim, kernel) = crate::abi::PluginExecutionPlan::compile_tensor_body(
        &graph,
        None,
        &library,
        None,
        "device fixture",
        host,
    )
    .unwrap();
    assert_eq!(claim.node_ids, [NodeId(0)]);
    let inputs = [1.0_f32, -2.0, 3.0, 4.0, 0.0, 9.0];
    let run = |output: &mut [f32; 6], inject_failure| {
        let inputs = [TensorView::new(
            DevicePtr(inputs.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )];
        let mut outputs = [TensorMut::new(
            DevicePtrMut(output.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )];
        if inject_failure {
            crate::abi::device::execute(
                &kernel.shared,
                kernel
                    .shared
                    .device_contract
                    .as_ref()
                    .unwrap()
                    .static_partition()
                    .unwrap(),
                &inputs,
                &mut outputs,
                |staging| {
                    let staging = ptr::from_mut(&mut staging[0]).cast();
                    let mut data = ptr::null();
                    let mut writable = ptr::null_mut();
                    // Match the pinned MLX transfer's destination access.
                    unsafe {
                        assert!(host_get_tensor_data(staging, &mut data).is_null());
                        assert!(host_get_tensor_mutable_data(staging, &mut writable).is_null());
                        assert_eq!(data, writable.cast_const());
                        data.cast_mut().cast::<f32>().write(91.0);
                    }
                    Err(EpError::KernelFailed(
                        "injected post-submit readback failure".into(),
                    ))
                },
            )
        } else {
            kernel.execute(&inputs, &mut outputs)
        }
    };
    let mut output = [f32::NAN; 6];
    let runtime_owners = Arc::strong_count(&kernel.shared.runtime);
    run(&mut output, false).unwrap();
    assert_eq!(output, [2.0, -4.0, 6.0, 8.0, 0.0, 18.0]);
    assert_eq!(Arc::strong_count(&kernel.shared.runtime), runtime_owners);
    output.fill(73.0);
    let error = run(&mut output, true).unwrap_err().to_string();
    assert!(
        error.contains("injected post-submit readback failure"),
        "{error}"
    );
    assert!(error.contains("completion is unproven"), "{error}");
    assert_eq!(output, [73.0; 6]);
    let error = run(&mut output, false).unwrap_err().to_string();
    assert!(
        error.contains("previous submission has no completion receipt"),
        "{error}"
    );
    assert_eq!(output, [73.0; 6]);
    assert_eq!(kernel.shared.calls.load(Ordering::Relaxed), 1);
    let pinned = Arc::downgrade(&kernel.shared.runtime);
    drop(kernel);
    assert!(
        pinned.upgrade().is_some(),
        "quarantine must retain the plugin runtime and code"
    );
}

#[test]
fn host_scratch_cold_spills_keep_addresses_live_and_warm_uses_one_loan() {
    use nxrt_memory_governor::MemoryGovernor;
    let (provider, books) = scratch_provider(256);
    let peak = Arc::new(AtomicUsize::new(0));
    let provider_owners = Arc::strong_count(&provider);
    let hint_owners = Arc::strong_count(&peak);
    let mut cold = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
    assert_eq!(Arc::strong_count(&provider), provider_owners);
    assert_eq!(Arc::strong_count(&peak), hint_owners);
    let first = cold.allocate(8).unwrap().cast::<u64>();
    unsafe {
        first.write(0x0123456789abcdef);
    }
    let second = cold.allocate(24).unwrap();
    unsafe {
        second.cast::<u8>().write_bytes(0xcd, 24);
    }
    assert_ne!(first as usize, second as usize);
    assert_eq!(
        unsafe { first.read() },
        0x0123456789abcdef,
        "growth must not replace or free a previously returned pointer"
    );
    assert_eq!(provider.loans.load(Ordering::Relaxed), 2);
    cold.finish(true).unwrap();
    assert_eq!(
        peak.load(Ordering::Relaxed),
        48,
        "high water includes each callback's alignment padding"
    );
    assert_eq!(books.used(nxrt_memory_api::Tier::Host), 48);
    let mut warm = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
    assert_eq!(Arc::strong_count(&provider), provider_owners);
    assert_eq!(Arc::strong_count(&peak), hint_owners);
    let before = provider.loans.load(Ordering::Relaxed);
    let first = warm.allocate(8).unwrap();
    let second = warm.allocate(24).unwrap();
    assert_eq!(second as usize - first as usize, 16);
    assert_eq!(
        provider.loans.load(Ordering::Relaxed),
        before + 1,
        "warm callbacks must carve one coarse lane"
    );
    assert_eq!(
        before, 2,
        "exactly one primary loan for the complete warm Compute"
    );
    warm.finish(true).unwrap();
    provider.pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(nxrt_memory_api::Tier::Host), 0);
}

#[test]
fn host_scratch_zero_requests_and_external_backing_do_not_borrow_from_provider() {
    let (provider, _) = scratch_provider(256);
    let peak = Arc::new(AtomicUsize::new(0));
    let mut empty = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
    assert!(!empty.allocate(0).unwrap().is_null());
    empty.finish(true).unwrap();
    assert_eq!(peak.load(Ordering::Relaxed), 0);
    assert_eq!(provider.loans.load(Ordering::Relaxed), 0);
    assert_eq!(provider.returns.load(Ordering::Relaxed), 0);
    let mut backing = [0u128; 4];
    let view = crate::WorkspaceView::new(crate::DevicePtrMut(backing.as_mut_ptr().cast()), 64);
    let mut borrowed = HostScratch::new(provider.as_ref(), peak.as_ref(), Some(view));
    let a = borrowed.allocate(17).unwrap();
    let b = borrowed.allocate(17).unwrap();
    assert_eq!(b as usize - a as usize, 32);
    assert!(
        borrowed
            .allocate(1)
            .unwrap_err()
            .to_string()
            .contains("prepare sufficient")
    );
    borrowed.finish(false).unwrap();
    assert_eq!(provider.loans.load(Ordering::Relaxed), 0);
    assert_eq!(
        peak.load(Ordering::Relaxed),
        0,
        "failed Compute must not publish a capacity hint"
    );
    let provider_owners = Arc::strong_count(&provider);
    let hint_owners = Arc::strong_count(&peak);
    let mut successful = HostScratch::new(provider.as_ref(), peak.as_ref(), Some(view));
    assert_eq!(Arc::strong_count(&provider), provider_owners);
    assert_eq!(Arc::strong_count(&peak), hint_owners);
    successful.allocate(17).unwrap();
    successful.allocate(17).unwrap();
    successful.finish(true).unwrap();
    assert_eq!(peak.load(Ordering::Relaxed), 64);
    assert_eq!(provider.loans.load(Ordering::Relaxed), 0);
    assert_eq!(provider.returns.load(Ordering::Relaxed), 0);
}

#[test]
fn host_scratch_refusal_and_return_failure_preserve_funding_and_report_errors() {
    use nxrt_memory_governor::MemoryGovernor;
    let (provider, books) = scratch_provider(64);
    let peak = Arc::new(AtomicUsize::new(0));
    let mut scratch = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
    scratch.allocate(8).unwrap();
    assert!(scratch.allocate(1024).is_err());
    assert_eq!(books.used(nxrt_memory_api::Tier::Host), 16);
    scratch.finish(false).unwrap();
    assert_eq!(peak.load(Ordering::Relaxed), 0);
    let mut scratch = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
    scratch.allocate(8).unwrap();
    provider.reject_return.store(true, Ordering::Relaxed);
    assert!(
        scratch
            .finish(true)
            .unwrap_err()
            .to_string()
            .contains("returning plugin Host scratch")
    );
    assert_eq!(provider.quarantined.lock().unwrap().len(), 1);
    assert_eq!(
        books.used(nxrt_memory_api::Tier::Host),
        16,
        "failed return must not refund live backing"
    );
    provider.reject_return.store(false, Ordering::Relaxed);
    let loan = provider.quarantined.lock().unwrap().pop().unwrap();
    crate::ExecutionProvider::deallocate_workspace(provider.as_ref(), loan).unwrap();
    provider.pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(nxrt_memory_api::Tier::Host), 0);
}

#[test]
fn host_scratch_returns_every_spill_and_preserves_the_first_return_error() {
    use nxrt_memory_governor::MemoryGovernor;
    let (provider, books) = scratch_provider(256);
    let peak = AtomicUsize::new(0);
    let mut scratch = HostScratch::new(provider.as_ref(), &peak, None);
    scratch.allocate(8).unwrap();
    scratch.allocate(24).unwrap();
    scratch.allocate(40).unwrap();
    assert_eq!(provider.loans.load(Ordering::Relaxed), 3);
    provider.reject_return.store(true, Ordering::Relaxed);
    let error = scratch.finish(true).unwrap_err().to_string();
    assert!(error.contains("call #1"), "{error}");
    assert_eq!(provider.returns.load(Ordering::Relaxed), 3);
    assert_eq!(provider.quarantined.lock().unwrap().len(), 3);
    assert_eq!(peak.load(Ordering::Relaxed), 96);
    assert_eq!(books.used(nxrt_memory_api::Tier::Host), 96);
    drop(scratch);
    assert_eq!(provider.returns.load(Ordering::Relaxed), 3);
    provider.reject_return.store(false, Ordering::Relaxed);
    let loans = std::mem::take(&mut *provider.quarantined.lock().unwrap());
    for loan in loans {
        crate::ExecutionProvider::deallocate_workspace(provider.as_ref(), loan).unwrap();
    }
    provider.pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(nxrt_memory_api::Tier::Host), 0);
}

#[test]
fn poisoned_host_scratch_retires_its_loans_without_publishing_a_hint() {
    use nxrt_memory_governor::MemoryGovernor;
    let (provider, books) = scratch_provider(256);
    let peak = AtomicUsize::new(0);
    let mut context = HostKernelContext::new(&[], &mut []).unwrap();
    context.prepare_scratch(provider.as_ref(), &peak, None);
    let scratch = context.scratch.as_ref().unwrap();
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut scratch = scratch.lock().unwrap();
        scratch.allocate(8).unwrap();
        panic!("injected scratch callback unwind");
    }));
    assert!(unwind.is_err());
    let error = context.finish_scratch(true).unwrap_err().to_string();
    assert!(error.contains("scratch lock was poisoned"), "{error}");
    assert_eq!(provider.returns.load(Ordering::Relaxed), 1);
    assert_eq!(peak.load(Ordering::Relaxed), 0);
    context.finish_scratch(true).unwrap();
    assert_eq!(provider.returns.load(Ordering::Relaxed), 1);
    provider.pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(nxrt_memory_api::Tier::Host), 0);
}

#[test]
fn concurrent_host_scratch_computes_have_disjoint_primary_loans() {
    let (provider, _) = scratch_provider(256);
    let peak = Arc::new(AtomicUsize::new(32));
    let barrier = std::sync::Barrier::new(2);
    let addresses = std::thread::scope(|scope| {
        let tasks = (0..2)
            .map(|_| {
                scope.spawn(|| {
                    let mut scratch = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
                    let address = scratch.allocate(16).unwrap() as usize;
                    barrier.wait();
                    scratch.finish(true).unwrap();
                    address
                })
            })
            .collect::<Vec<_>>();
        tasks
            .into_iter()
            .map(|task| task.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_ne!(addresses[0], addresses[1]);
}

#[test]
fn host_scratch_callbacks_validate_memory_info_and_keep_zero_requests_free() {
    let (provider, _) = scratch_provider(256);
    let peak = Arc::new(AtomicUsize::new(0));
    let mut context = HostKernelContext::new(&[], &mut []).unwrap();
    context.prepare_scratch(provider.as_ref(), peak.as_ref(), None);
    let cpu = host_cpu_memory_info();
    let foreign = (&9u8 as *const u8).cast();
    let api = unsafe { &*ort_api() };
    let mut equal = -1;
    assert!(unsafe { api.CompareMemoryInfo.unwrap()(cpu, cpu, &mut equal) }.is_null());
    assert_eq!(equal, 0);
    let status = unsafe { api.CompareMemoryInfo.unwrap()(cpu, foreign, &mut equal) };
    assert!(!status.is_null());
    release_status(status);
    let mut pointer = ptr::null_mut();
    let ctx = (&context as *const HostKernelContext).cast();
    let status =
        unsafe { api.KernelContext_GetScratchBuffer.unwrap()(ctx, foreign, 16, &mut pointer) };
    assert!(!status.is_null() && pointer.is_null());
    release_status(status);
    assert!(
        unsafe { api.KernelContext_GetScratchBuffer.unwrap()(ctx, cpu, 0, &mut pointer) }.is_null()
    );
    assert!(!pointer.is_null());
    assert_eq!(provider.loans.load(Ordering::Relaxed), 0);
    context.finish_scratch(true).unwrap();
}
#[test]
fn host_scratch_capacity_hint_is_optional_and_zero_branches_ignore_it() {
    use nxrt_memory_governor::MemoryGovernor;
    let (provider, books) = scratch_provider(64);
    let peak = Arc::new(AtomicUsize::new(1024));
    let mut zero = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
    zero.allocate(0).unwrap();
    zero.finish(true).unwrap();
    assert_eq!(provider.loans.load(Ordering::Relaxed), 0);
    let mut small = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
    small.allocate(8).unwrap();
    small.finish(true).unwrap();
    assert_eq!(
        provider.loans.load(Ordering::Relaxed),
        2,
        "one refused old hint, then actual 16-byte demand"
    );
    assert_eq!(peak.load(Ordering::Relaxed), 16);
    assert_eq!(books.used(nxrt_memory_api::Tier::Host), 16);
    let mut warm = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
    warm.allocate(8).unwrap();
    warm.finish(true).unwrap();
    assert_eq!(
        provider.loans.load(Ordering::Relaxed),
        3,
        "old large hint must not be retried on every small Compute"
    );
}
#[test]
fn host_scratch_capacity_classification_never_hides_a_reclaim_or_context_failure() {
    use nxrt_memory_api::{MemoryError, MemoryRole};
    let refusal = || MemoryError::TierExhausted {
        tier: "host",
        requested: 1024,
        used: 0,
        limit: 64,
        available: 64,
        role: MemoryRole::Workspace { step_scoped: true },
    };
    assert!(HostScratch::capacity_refusal(&EpError::Memory(refusal())));
    let reclaim = EpError::Memory(MemoryError::ReclaimFailed {
        tier: "host",
        requested: 1024,
        source: Box::new(refusal()),
    });
    assert!(
        !HostScratch::capacity_refusal(&reclaim),
        "a failed reclaimer is not an ordinary capacity decline, even if its own cause mentions capacity"
    );
    let allocator = EpError::Memory(MemoryError::AllocationFailed {
        tier: "host",
        requested: 1024,
        reason: "provider context became unavailable".into(),
    });
    assert!(!HostScratch::capacity_refusal(&allocator));
}
#[test]
fn capability_reclaims_keep_fresh_work_and_reject_mixed_opaque_boundaries() {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};
    let mut graph = Graph::new();
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    let z = graph.create_named_value("z", DataType::Float32, static_shape([2]));
    let mut compiled = Node::new(NodeId(0), "Opaque", vec![Some(x)], vec![y]);
    compiled.name = "already_compiled".into();
    compiled.set_runtime_artifact(Arc::new(17usize));
    let existing = graph.insert_node(compiled);
    let fresh = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![z]));
    let mut independent = HostSupportInfo {
        fused_groups: vec![(vec![existing], true), (vec![fresh], false)],
    };
    independent.exclude_runtime_artifacts(&graph).unwrap();
    assert_eq!(independent.fused_groups, vec![(vec![fresh], false)]);
    let mut mixed = HostSupportInfo {
        fused_groups: vec![(vec![existing, fresh], true)],
    };
    let error = mixed
        .exclude_runtime_artifacts(&graph)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("claim #0")
            && error.contains("already_compiled")
            && error.contains("split fresh claims"),
        "{error}"
    );
    assert_eq!(
        mixed.fused_groups,
        vec![(vec![existing, fresh], true)],
        "a refused capability result is not partially changed"
    );
}
