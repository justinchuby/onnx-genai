use std::cell::Cell;

use super::{builder::Scalar, *};

thread_local! {
    static RELEASED: Cell<usize> = const { Cell::new(0) };
    static SUBMITTED: Cell<usize> = const { Cell::new(0) };
}

unsafe extern "C" fn release<T>(handle: *mut T) {
    RELEASED.with(|count| count.set(count.get() + 1));
    // SAFETY: fixture handles are uniquely allocated Box<u8> values.
    unsafe { drop(Box::from_raw(handle.cast::<u8>())) };
}

unsafe extern "C" fn open(
    _: u32,
    out: *mut *mut ffi::NxrtDriftDevice,
    _: ffi::NxrtDriftError,
) -> i32 {
    // SAFETY: Owned::new supplies a writable handle slot.
    unsafe { out.write(Box::into_raw(Box::new(0_u8)).cast()) };
    0
}

unsafe extern "C" fn allocate(
    _: *mut ffi::NxrtDriftDevice,
    _: usize,
    _: u32,
    out: *mut *mut ffi::NxrtDriftBuffer,
    _: ffi::NxrtDriftError,
) -> i32 {
    // SAFETY: Owned::new supplies a writable handle slot.
    unsafe { out.write(Box::into_raw(Box::new(0_u8)).cast()) };
    0
}

unsafe extern "C" fn import(
    device: *mut ffi::NxrtDriftDevice,
    _: *const std::ffi::c_void,
    bytes: usize,
    out: *mut *mut ffi::NxrtDriftBuffer,
    error: ffi::NxrtDriftError,
) -> i32 {
    // SAFETY: the mock allocation has the same output slot contract.
    unsafe { allocate(device, bytes, 0, out, error) }
}

unsafe extern "C" fn builder(
    _: *mut ffi::NxrtDriftDevice,
    out: *mut *mut ffi::NxrtDriftBuilder,
    _: ffi::NxrtDriftError,
) -> i32 {
    // SAFETY: Owned::new supplies a writable handle slot.
    unsafe { out.write(Box::into_raw(Box::new(0_u8)).cast()) };
    0
}

unsafe extern "C" fn input(
    _: *mut ffi::NxrtDriftBuilder,
    tensor: *const ffi::NxrtDriftTensorDesc,
    out: *mut u32,
    error: ffi::NxrtDriftError,
) -> i32 {
    // SAFETY: the fixtures receive descriptors and diagnostic storage from the wrapper.
    unsafe {
        if (*tensor).bhwc[3] == 3 {
            let message = b"fixture rejects three channels\0";
            ptr::copy_nonoverlapping(message.as_ptr(), error.data.cast(), message.len());
            return ffi::NXRT_DRIFT_FFI_UNSUPPORTED as i32;
        }
        out.write(7);
    }
    0
}

unsafe extern "C" fn compile(
    _: *mut ffi::NxrtDriftBuilder,
    _: *const u32,
    _: usize,
    out: *mut *mut ffi::NxrtDriftExecutable,
    _: ffi::NxrtDriftError,
) -> i32 {
    // SAFETY: Owned::new supplies a writable handle slot.
    unsafe { out.write(Box::into_raw(Box::new(0_u8)).cast()) };
    0
}

unsafe extern "C" fn execute(
    _: *mut ffi::NxrtDriftDevice,
    _: *const ffi::NxrtDriftDispatch,
    count: usize,
    _: ffi::NxrtDriftError,
) -> i32 {
    SUBMITTED.with(|submitted| submitted.set(submitted.get() + count));
    0
}

fn test_table() -> ffi::NxrtDriftApiV5 {
    // SAFETY: the generated table consists exclusively of optional function pointers.
    let mut table: ffi::NxrtDriftApiV5 = unsafe { std::mem::zeroed() };
    table.open_device = Some(open);
    table.release_device = Some(release);
    table.allocate_buffer = Some(allocate);
    table.import_host_buffer = Some(import);
    table.release_buffer = Some(release);
    table.create_builder = Some(builder);
    table.release_builder = Some(release);
    table.input = Some(input);
    table.compile = Some(compile);
    table.release_executable = Some(release);
    table.execute = Some(execute);
    table
}

fn device() -> Device {
    Device::open_device(Api::from_test_table(test_table()), 0).unwrap()
}

// Exercise whole-graph lowering in macOS CI without a GPU. Numerical checks alone
// cannot tell whether Drift silently fell back to several separate shaders.
#[cfg(target_os = "macos")]
fn assert_single_shader(graph: &nxrt_ir::Graph) -> anyhow::Result<()> {
    let ports = record_shader_ports(|api| {
        let device = Device::open_device(api, 0)?;
        super::graph::compile(&device, graph).map_err(|error| {
            anyhow::anyhow!(
                "expected one fused shader with only reshape views, lowering failed: {error}"
            )
        })?;
        Ok(())
    })?;
    assert_eq!(
        ports,
        [(graph.inputs().len(), graph.outputs().len())],
        "expected one shader consuming all inputs and producing all outputs"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
fn record_shader_ports(
    compile: impl FnOnce(Api) -> anyhow::Result<()>,
) -> anyhow::Result<Vec<(usize, usize)>> {
    thread_local! {
        static PORTS: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    unsafe extern "C" fn info(
        _: *const ffi::NxrtDriftDevice,
        out: *mut ffi::NxrtDriftDeviceInfo,
        _: ffi::NxrtDriftError,
    ) -> i32 {
        // SAFETY: Device::info provides writable descriptor storage.
        unsafe {
            out.write(ffi::NxrtDriftDeviceInfo {
                capabilities: u64::from(
                    ffi::NXRT_DRIFT_FFI_SUBGROUP_32
                        | ffi::NXRT_DRIFT_FFI_THREAD_TRANSFER
                        | ffi::NXRT_DRIFT_FFI_HOST_VISIBLE,
                ),
                subgroup_width: 32,
                max_threads_per_group: 512,
                max_group_size: [512, 512, 64],
                max_buffer_arguments: 31,
                max_workgroup_bytes: 32768,
            })
        };
        0
    }
    unsafe extern "C" fn shader(
        _: *mut ffi::NxrtDriftBuilder,
        desc: *const ffi::NxrtDriftShaderV1,
        out: *mut u32,
        _: ffi::NxrtDriftError,
    ) -> i32 {
        // SAFETY: Builder::shader supplies a live descriptor and one slot per output.
        let desc = unsafe { &*desc };
        PORTS.with_borrow_mut(|calls| calls.push((desc.input_count, desc.output_count)));
        for i in 0..desc.output_count {
            // SAFETY: i is within the output array.
            unsafe { out.add(i).write(i as u32) };
        }
        0
    }
    unsafe extern "C" fn reshape(
        _: *mut ffi::NxrtDriftBuilder,
        value: u32,
        _: *const i32,
        out: *mut u32,
        _: ffi::NxrtDriftError,
    ) -> i32 {
        // SAFETY: materialize provides a writable ID. Preserve provenance across views.
        unsafe { out.write(value) };
        0
    }
    let mut table = test_table();
    table.reshape = Some(reshape);
    table.device_info = Some(info);
    table.shader = Some(shader);
    PORTS.take();
    compile(Api::from_test_table(table))?;
    Ok(PORTS.take())
}

#[test]
fn keeps_device_alive_and_releases_every_handle_once() {
    RELEASED.with(|count| count.set(0));
    let device = device();
    let buffer = device.allocate(4, true).unwrap();
    let mut builder = device.builder().unwrap();
    let value = builder
        .input(Tensor::new([1; 4], Scalar::F32).unwrap())
        .unwrap();
    let executable = builder.compile(&[value]).unwrap();
    drop(device);
    RELEASED.with(|count| assert_eq!(count.get(), 1));
    drop(buffer);
    RELEASED.with(|count| assert_eq!(count.get(), 2));
    drop(executable);
    RELEASED.with(|count| assert_eq!(count.get(), 4));
}

#[test]
fn rejects_foreign_values_and_preserves_mutation_diagnostics() {
    let device = device();
    let mut first = device.builder().unwrap();
    let mut second = device.builder().unwrap();
    let scalar = Tensor::new([1; 4], Scalar::I32).unwrap();
    let value = first.input(scalar).unwrap();
    let error = second.check_value(&value).unwrap_err().to_string();
    assert!(error.contains("another builder"));

    let invalid = Tensor::new([1, 1, 1, 3], Scalar::F16).unwrap();
    let error = second.input(invalid).err().unwrap().to_string();
    assert!(error.contains("status 2") && error.contains("fixture rejects three channels"));
    let error = second.input(scalar).err().unwrap().to_string();
    assert!(error.contains("failed mutation"));
}

#[test]
fn validates_whole_batch_before_dispatching() {
    SUBMITTED.with(|count| count.set(0));
    let target = device();
    let foreign = device();
    let mut builder = target.builder().unwrap();
    let value = builder
        .input(Tensor::new([1; 4], Scalar::F32).unwrap())
        .unwrap();
    let executable = builder.compile(&[value]).unwrap();
    let buffer = target.allocate(12, true).unwrap();
    let foreign_buffer = foreign.allocate(4, true).unwrap();
    let host = [0; 4];
    let imported = target.import(&host).unwrap();
    let input = buffer.span(0..4).unwrap();
    let output = buffer.span(4..8).unwrap();
    let inputs = [input];
    let outputs = [output];
    let command = || Dispatch {
        executable: &executable,
        inputs: &inputs,
        outputs: &outputs,
    };
    assert!(buffer.span(8..13).is_err());
    for (span, reason) in [
        (input, "overlaps"),
        (foreign_buffer.span(0..4).unwrap(), "another device"),
        (imported.span(0..4).unwrap(), "immutable"),
        (buffer.span(8..11).unwrap(), "expected 4"),
        (buffer.span(5..9).unwrap(), "aligned"),
    ] {
        let error = target
            .execute(&[
                command(),
                Dispatch {
                    executable: &executable,
                    inputs: &inputs,
                    outputs: &[span],
                },
            ])
            .unwrap_err()
            .to_string();
        assert!(error.contains(reason), "{error}");
    }
    SUBMITTED.with(|count| assert_eq!(count.get(), 0));
    target.execute(&[command(), command()]).unwrap();
    SUBMITTED.with(|count| assert_eq!(count.get(), 2));
}

#[cfg(target_os = "macos")]
fn metal_device() -> anyhow::Result<Device> {
    let path = std::env::var_os(crate::BACKEND_PATH)
        .map(std::path::PathBuf::from)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "set {} to the built Drift v5 Metal backend",
                crate::BACKEND_PATH
            )
        })?;
    // SAFETY: this test loads the trusted backend supplied by the local Metal build.
    Ok(unsafe { Device::open(&path, 0)? })
}

#[cfg(target_os = "macos")]
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a built Drift v5 Metal backend and a Metal device"]
fn metal_v5_plans_reversed_partial_channels_and_exact_padding() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let source = builder.input(Tensor::new([1, 1, 1, 5], Scalar::F32)?)?;
    let reversed = builder.slice(&source, [0, 0, 0, 4], [1, 1, 1, -1], [1, 1, 1, -2])?;
    let padded = builder.pad(&reversed, [0, 0, 0, 1], [0, 0, 0, 1], (-0.0f32).to_bits())?;
    let executable = builder.compile(&[padded])?;

    let mut source = device.allocate(20, true)?;
    let mut destination = device.allocate(20, true)?;
    source
        .host_bytes()?
        .copy_from_slice(&f32_bytes(&[1., 2., 3., 4., 5.]));
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[source.span(0..20)?],
        outputs: &[destination.span(0..20)?],
    }])?;
    assert_eq!(
        destination.host_bytes()?,
        f32_bytes(&[-0.0, 5., 3., 1., -0.0])
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a built Drift v5 Metal backend and a Metal device"]
fn metal_v5_executes_primitives_from_host_visible_spans() -> anyhow::Result<()> {
    use super::builder::{Binary, Reduction, Unary};

    let device = metal_device()?;
    let info = device.info()?;
    assert_ne!(
        info.capabilities & ffi::NXRT_DRIFT_FFI_HOST_VISIBLE as u64,
        0
    );

    let mut builder = device.builder()?;
    let input = builder.input(Tensor::new([1, 1, 2, 2], Scalar::F32)?)?;
    let bias = builder.constant(
        Tensor::new([1, 1, 1, 2], Scalar::F32)?,
        &f32_bytes(&[2., 1.]),
    )?;
    let biased = builder.binary(Binary::Add, &input, &bias)?;
    let squared = builder.unary(Unary::Square, &biased)?;
    let sum = builder.reduce(Reduction::Sum, &squared, 1 << 3)?;
    let executable = builder.compile(&[sum])?;

    let mut input = device.allocate(32, true)?;
    let mut output = device.allocate(32, true)?;
    input.host_bytes()?[16..32].copy_from_slice(&f32_bytes(&[1., -2., 3., -4.]));
    output.host_bytes()?.fill(0xA5);
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[input.span(16..32)?],
        outputs: &[output.span(16..24)?],
    }])?;
    let actual = output.host_bytes()?;
    assert_eq!(&actual[..16], &[0xA5; 16]);
    assert_eq!(&actual[16..24], f32_bytes(&[10., 34.]).as_slice());
    assert_eq!(&actual[24..], &[0xA5; 8]);
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a built Drift v5 Metal backend and a Metal device"]
fn metal_v5_orders_multi_output_shader_and_consumer() -> anyhow::Result<()> {
    use super::builder::Binary;

    const SOURCE: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<0>();
  if (slice >= args.negated.Slices()) return;
  float4 x = args.src.Read(0, 0, slice);
  args.negated.Write(-x, 0, 0, slice);
  args.doubled.Write(x + x, 0, 0, slice);
}
"#;
    let device = metal_device()?;
    let info = device.info()?;
    assert_ne!(
        info.capabilities & ffi::NXRT_DRIFT_FFI_IMPORT_HOST as u64,
        0
    );

    let tensor = Tensor::new([1, 1, 1, 8], Scalar::F32)?;
    let mut builder = device.builder()?;
    let input = builder.input(tensor)?;
    // SAFETY: the guarded source reads only src and writes both corresponding
    // output slices. Every declared port covers eight FP32 values.
    let outputs = unsafe {
        builder.shader(
            SOURCE,
            &[(c"src", &input)],
            &[(c"negated", tensor), (c"doubled", tensor)],
            Some([2, 1, 1]),
            Some([2, 1, 1]),
        )?
    };
    let [negated, doubled] = outputs
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected two values from the Drift shader"))?;
    let producer = builder.compile(&[doubled, negated])?;

    let mut builder = device.builder()?;
    let doubled = builder.input(tensor)?;
    let negated = builder.input(tensor)?;
    let sum = builder.binary(Binary::Sub, &doubled, &negated)?;
    let consumer = builder.compile(&[sum])?;

    let values = [1., -2., 3., -4., 5., -6., 7., -8.];
    let host = f32_bytes(&values);
    let source = device.import(&host)?;
    let doubled = device.allocate(host.len(), true)?;
    let negated = device.allocate(host.len(), true)?;
    let destination = device.allocate(host.len(), true)?;
    let doubled = doubled.span(0..host.len())?;
    let negated = negated.span(0..host.len())?;
    let destination = destination.span(0..host.len())?;
    // A nonzero input catches a consumer running before its producer.
    doubled.write(&[0; 32])?;
    negated.write(&[0; 32])?;
    device.execute(&[
        Dispatch {
            executable: &producer,
            inputs: &[source.span(0..host.len())?],
            outputs: &[doubled, negated],
        },
        Dispatch {
            executable: &consumer,
            inputs: &[doubled, negated],
            outputs: &[destination],
        },
    ])?;

    let mut actual = [0; 32];
    doubled.read(&mut actual)?;
    assert_eq!(actual.as_slice(), f32_bytes(&values.map(|x| x * 2.)));
    negated.read(&mut actual)?;
    assert_eq!(actual.as_slice(), f32_bytes(&values.map(|x| -x)));
    destination.read(&mut actual)?;
    assert_eq!(actual.as_slice(), f32_bytes(&values.map(|x| x * 3.)));
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a built Drift v5 Metal backend and a Metal device"]
fn metal_v5_borrows_two_weight_spans_and_restores_inputs() -> anyhow::Result<()> {
    check_weight_spans(128)?;
    check_weight_spans(16_384)
}

#[cfg(target_os = "macos")]
fn check_weight_spans(words: i32) -> anyhow::Result<()> {
    use nxrt_ir::{DataType, WeightRef};
    use nxrt_loader::WeightStore;

    let device = metal_device()?;
    let bytes = words as usize * size_of::<i32>();
    let tensor = Tensor::new([1, 1, 1, words], Scalar::I32)?;
    let mut builder = device.builder()?;
    let left = builder.input(tensor)?;
    let right = builder.input(tensor)?;
    // SAFETY: one invocation writes a complete slice and reads the same slice
    // from both equally sized word inputs.
    let values = unsafe {
        builder.shader(
            r#"
MAIN_FUNCTION($0) {
  int s = ucl::GetGlobalId<0>();
  if (s >= args.dst.Slices()) return;
  args.dst.Write(args.left.Read(0, 0, s) + args.right.Read(0, 0, s), 0, 0, s);
}
"#,
            &[(c"left", &left), (c"right", &right)],
            &[(c"dst", tensor)],
            Some([(words / 4) as u32, 1, 1]),
            None,
        )?
    };
    let graph = builder.compile(&values)?;
    let mut output = device.allocate(bytes, true)?;
    {
        let directory = tempfile::tempdir()?;
        let file = directory.path().join("weights.bin");
        // Include complete pages even when both views are small enough to
        // share one page. A partial final page would force a copied import.
        let mut data = vec![7u8; (2 * bytes).max(64 * 1024)];
        data[bytes..].fill(11);
        std::fs::write(&file, data)?;
        let mut store = WeightStore::new();
        store.map_external(&file)?;
        let weight = WeightRef::External {
            path: file,
            offset: 0,
            length: 2 * bytes,
            dtype: DataType::Uint8,
            dims: vec![2 * bytes],
        };
        let (id, _, _) = store.external_mmap_provenance(&weight).unwrap();
        let backing = store.mmap_full_bytes(id).unwrap();
        let mapped = device.import(backing)?;
        // Word-aligned spans that cannot be borrowed by the Metal vector
        // kernel use the graph-owned fallback. Reusing the executable with
        // a different view must replace the copied bytes.
        // Aligned spans stay bound across calls. Exercise reuse and a switch
        // between borrowed and copied views of the same immutable mapping.
        for offset in [4, 4, 16, 16, 32, 8, 0] {
            device.execute(&[Dispatch {
                executable: &graph,
                inputs: &[
                    mapped.span(offset..bytes + offset)?,
                    mapped.span(bytes..2 * bytes)?,
                ],
                outputs: &[output.span(0..bytes)?],
            }])?;
            let result = output.host_bytes()?;
            assert!(result[..bytes - offset].iter().all(|&byte| byte == 18));
            assert!(result[bytes - offset..].iter().all(|&byte| byte == 22));
        }
        drop(mapped);
        let mapped = device.import(backing)?;
        device.execute(&[Dispatch {
            executable: &graph,
            inputs: &[mapped.span(0..bytes)?, mapped.span(bytes..2 * bytes)?],
            outputs: &[output.span(0..bytes)?],
        }])?;
    }
    assert!(output.host_bytes()?.iter().all(|&byte| byte == 18));

    let mut owned = device.allocate(bytes, true)?;
    owned.host_bytes()?.fill(3);
    let unaligned = vec![1u8; bytes + 1];
    let fallback = device.import(&unaligned[1..])?;
    device.execute(&[Dispatch {
        executable: &graph,
        inputs: &[fallback.span(0..bytes)?, owned.span(0..bytes)?],
        outputs: &[output.span(0..bytes)?],
    }])?;
    assert!(output.host_bytes()?.iter().all(|&byte| byte == 4));
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a built Drift v5 Metal backend and a Metal device"]
fn metal_v5_rebinds_packed_float_input_after_staging_release() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, WeightRef};
    use nxrt_loader::WeightStore;

    let device = metal_device()?;
    let mut builder = device.builder()?;
    let tensor = Tensor::new([1, 1, 128, 128], Scalar::F32)?;
    let input = builder.input(tensor)?;
    let negated = builder.unary(builder::Unary::Neg, &input)?;
    let graph = builder.compile(&[negated])?;
    let mut output = device.allocate(tensor.bytes, true)?;
    let directory = tempfile::tempdir()?;
    for value in [2.0_f32, 7.0] {
        let path = directory.path().join(format!("weights-{value}.bin"));
        std::fs::write(&path, value.to_ne_bytes().repeat(tensor.bytes / 4))?;
        let mut store = WeightStore::new();
        store.map_external(&path)?;
        let weight = WeightRef::External {
            path,
            offset: 0,
            length: tensor.bytes,
            dtype: DataType::Float32,
            dims: vec![128, 128],
        };
        let (id, _, _) = store.external_mmap_provenance(&weight).unwrap();
        let mapping = device.import(store.mmap_full_bytes(id).unwrap())?;
        // The second run reuses the converted input. The next mapping must
        // upload its own values even if staging storage reuses an address.
        for _ in 0..2 {
            device.execute(&[Dispatch {
                executable: &graph,
                inputs: &[mapping.span(0..tensor.bytes)?],
                outputs: &[output.span(0..tensor.bytes)?],
            }])?;
            assert!(
                output
                    .host_bytes()?
                    .chunks_exact(4)
                    .all(|bytes| bytes == (-value).to_ne_bytes())
            );
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a built Drift v5 Metal backend and a Metal device"]
fn metal_v5_session_graph_moves_between_threads() -> anyhow::Result<()> {
    use super::{builder::Unary, session_graph::SessionGraph};

    let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
    // SAFETY: the tests load the trusted Metal backend from the build.
    let api = unsafe { Api::query(Arc::new(libloading::Library::new(&path)?), &path)? }
        .ok_or_else(|| anyhow::anyhow!("Metal backend lacks the v5 ABI"))?;
    let tensor = Tensor::new([1, 1, 1, 2], Scalar::F32)?;
    let graph = SessionGraph::prepare(&api, 8, |builder| {
        let input = builder.input(tensor)?;
        builder.unary(Unary::Neg, &input)
    })?
    .ok_or_else(|| {
        anyhow::anyhow!("Metal backend does not advertise transfer of exclusive device state")
    })?;
    let graph = std::thread::spawn(move || -> anyhow::Result<SessionGraph> {
        let mut graph = graph;
        drop(api);
        let mut output = [0; 8];
        graph.run(&[&f32_bytes(&[2.0, -4.0])])?;
        graph.read_output(&mut output)?;
        assert_eq!(output.as_slice(), f32_bytes(&[-2.0, 4.0]));
        Ok(graph)
    })
    .join()
    .expect("Metal execution thread did not panic")?;
    let mut graph = graph;
    let mut output = [0; 8];
    graph.run(&[&f32_bytes(&[-3.0, 1.0])])?;
    graph.read_output(&mut output)?;
    assert_eq!(output.as_slice(), f32_bytes(&[3.0, -1.0]));
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a built Drift v5 Metal backend with ordered batch support"]
fn metal_v5_reuses_executable_in_ordered_shared_batch() -> anyhow::Result<()> {
    use super::builder::{Binary, Unary};

    let device = metal_device()?;
    let info = device.info()?;
    assert_ne!(
        info.capabilities & ffi::NXRT_DRIFT_FFI_ORDERED_BATCH as u64,
        0,
        "the Metal backend must advertise ordered batch submission"
    );

    let tensor = Tensor::new([1, 1, 1, 8], Scalar::F32)?;
    let mut builder = device.builder()?;
    let input = builder.input(tensor)?;
    let one = builder.constant(
        Tensor::new([1, 1, 1, 1], Scalar::F32)?,
        &1_f32.to_ne_bytes(),
    )?;
    let incremented = builder.binary(Binary::Add, &input, &one)?;
    let negated = builder.unary(Unary::Neg, &incremented)?;
    let executable = builder.compile(&[incremented, negated])?;

    let values = [1., -2., 3., -4., 5., -6., 7., -8.];
    let host = f32_bytes(&values);
    let mut first = device.allocate(host.len(), true)?;
    let mut second = device.allocate(host.len(), true)?;
    let mut third = device.allocate(host.len(), true)?;
    let mut last_negated = device.allocate(host.len(), true)?;
    first.host_bytes()?.copy_from_slice(&host);
    second.host_bytes()?.fill(0);
    third.host_bytes()?.fill(0);
    last_negated.host_bytes()?.fill(0);

    let a = first.span(0..host.len())?;
    let b = second.span(0..host.len())?;
    let c = third.span(0..host.len())?;
    let negated = last_negated.span(0..host.len())?;
    // Use the same executable with distinct bindings at each dispatch. The
    // chain reads the preceding result, overwrites the initial input only at
    // the end, and writes the secondary output to one shared span each time.
    device.execute(&[
        Dispatch {
            executable: &executable,
            inputs: &[a],
            outputs: &[b, negated],
        },
        Dispatch {
            executable: &executable,
            inputs: &[b],
            outputs: &[c, negated],
        },
        Dispatch {
            executable: &executable,
            inputs: &[c],
            outputs: &[a, negated],
        },
    ])?;

    assert_eq!(
        &*second.host_bytes()?,
        f32_bytes(&values.map(|x| x + 1.)).as_slice()
    );
    assert_eq!(
        &*third.host_bytes()?,
        f32_bytes(&values.map(|x| x + 2.)).as_slice()
    );
    assert_eq!(
        &*first.host_bytes()?,
        f32_bytes(&values.map(|x| x + 3.)).as_slice()
    );
    assert_eq!(
        &*last_negated.host_bytes()?,
        f32_bytes(&values.map(|x| -(x + 3.))).as_slice()
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a built Drift v5 Metal backend and a Metal device"]
fn metal_v5_topk_constant_tail_preserves_values_and_indices() -> anyhow::Result<()> {
    use crate::top_k::TopK;
    use nxrt_ir::{Attribute, Node, NodeId, ValueId};

    let device = metal_device()?;
    let input = [2., f32::NEG_INFINITY, 2., -1., -1.];
    let k = 9;
    for largest in [false, true] {
        for fill in [f32::NEG_INFINITY, -1.] {
            let mut node = Node::new(
                NodeId(0),
                "TopK",
                vec![Some(ValueId(0)), Some(ValueId(1))],
                vec![ValueId(2), ValueId(3)],
            );
            node.attributes
                .insert("largest".into(), Attribute::Int(i64::from(largest)));
            let topk = TopK::parse(&node, 29, 1).expect("valid TopK attributes");
            let mut builder = device.builder()?;
            let src = builder.input(Tensor::new([1, 1, 1, 5], Scalar::F32)?)?;
            let padded = builder.pad(&src, [0; 4], [0, 0, 0, 8], fill.to_bits())?;
            let (values, indices) = topk.emit_graph(
                &mut builder,
                &padded,
                &[13],
                Some(k),
                &[k as usize],
                Some(input.len()),
                false,
            )?;
            let exe = builder.compile(&[values, indices])?;
            let bytes = f32_bytes(&input);
            let mut src = device.allocate(bytes.len(), true)?;
            let mut result = device.allocate(k as usize * 4, true)?;
            let mut ranks = device.allocate(k as usize * 8, true)?;
            src.host_bytes()?.copy_from_slice(&bytes);
            device.execute(&[Dispatch {
                executable: &exe,
                inputs: &[src.span(0..bytes.len())?],
                outputs: &[
                    result.span(0..k as usize * 4)?,
                    ranks.span(0..k as usize * 8)?,
                ],
            }])?;
            let mut reference = input
                .into_iter()
                .chain(std::iter::repeat_n(fill, 8))
                .enumerate()
                .collect::<Vec<_>>();
            reference.sort_by(|a, b| {
                if largest {
                    b.1.total_cmp(&a.1)
                } else {
                    a.1.total_cmp(&b.1)
                }
            });
            for (i, &(index, value)) in reference.iter().take(k as usize).enumerate() {
                assert_eq!(
                    result.host_bytes()?[4 * i..4 * (i + 1)],
                    value.to_ne_bytes()
                );
                assert_eq!(
                    ranks.host_bytes()?[8 * i..8 * (i + 1)],
                    (index as i64).to_ne_bytes()
                );
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
mod decoder_block;
