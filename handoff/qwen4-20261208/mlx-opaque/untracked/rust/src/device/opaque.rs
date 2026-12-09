//! Explicit retained value versions. Tokens reserve identifier ranges, never dense payloads.
use super::*;
use std::ffi::c_char;
use std::sync::atomic::{AtomicUsize, Ordering};

static ACTIVE_ALLOCATORS: AtomicUsize = AtomicUsize::new(0);

struct Context {
    _registration: CString,
}
struct TensorOwner {
    token: *mut c_void,
}

pub(super) fn enabled() -> bool {
    ACTIVE_ALLOCATORS.load(Ordering::Acquire) != 0
}

fn error(out: *mut c_char, capacity: usize, message: &str) {
    if out.is_null() || capacity == 0 {
        return;
    }
    let bytes = message.as_bytes();
    let count = bytes.len().min(capacity - 1);
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), out.cast(), count);
        out.add(count).write(0);
    }
}

fn callback(out: *mut c_char, capacity: usize, run: impl FnOnce() -> Result<(), String>) -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(Ok(())) => 0,
        Ok(Err(message)) => {
            error(out, capacity, &message);
            2
        }
        Err(payload) => {
            error(
                out,
                capacity,
                &format!(
                    "MLX opaque callback panicked: {}; recreate the provider",
                    crate::panic_payload_message(&payload)
                ),
            );
            2
        }
    }
}

pub(super) fn validate_native_array(array: &Array) -> Result<(), String> {
    let mut message = [0; 1024];
    let status = unsafe {
        ort::nxrt_mlx_validate_retained_array(
            array.as_raw().ctx,
            message.as_mut_ptr(),
            message.len(),
        )
    };
    if status == 0 {
        return Ok(());
    }
    Err(format!(
        "MLX opaque state publication refused: {}",
        unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy()
    ))
}

fn allocate_version(dtype: i32, shape: &[i64]) -> Result<Box<TensorOwner>, String> {
    let dtype = u32::try_from(dtype)
        .map_err(|_| "MLX opaque tensor dtype is negative; use a supported numeric ONNX dtype")?;
    if !crate::registry::is_movable(dtype) || crate::registry::is_float64(dtype) {
        return Err(format!(
            "MLX opaque tensor dtype {dtype} is unsupported; use a native Metal numeric state dtype or Host storage"
        ));
    }
    let count=shape.iter().try_fold(1usize,|n,&dim|{
        let dim=usize::try_from(dim).ok()?;
        i32::try_from(dim).ok()?;
        n.checked_mul(dim)
    }).ok_or("MLX opaque tensor shape contains negative/oversized dimensions or overflows; provide concrete native extents")?;
    let bytes = onnx_runtime_ir::DataType::from_onnx(dtype as i32)
        .and_then(|dtype| dtype.checked_storage_bytes(count))
        .ok_or("MLX opaque tensor byte extent overflows; reduce the state shape")?;
    let layout = Layout::from_size_align(bytes.max(1), 64).map_err(
        |_| "MLX opaque tensor identifier extent exceeds address space; reduce the state shape",
    )?;
    let token = unsafe { alloc(layout) };
    if token.is_null() {
        return Err(
            "MLX opaque tensor identifier allocation failed; reduce live retained versions".into(),
        );
    }
    let mut index = match allocations().lock() {
        Ok(index) => index,
        Err(_) => {
            unsafe { dealloc(token, layout) };
            return Err("MLX opaque allocation registry is poisoned; recreate the provider".into());
        }
    };
    index.insert(
        token as usize,
        Allocation {
            layout,
            entries: BTreeMap::new(),
            opaque: Some((dtype, shape.to_vec())),
        },
    );
    Ok(Box::new(TensorOwner {
        token: token.cast(),
    }))
}

unsafe extern "C" fn allocate_tensor(
    context: *mut c_void,
    dtype: i32,
    shape: *const i64,
    rank: usize,
    owner: *mut *mut c_void,
    token: *mut *mut c_void,
    message: *mut c_char,
    capacity: usize,
) -> i32 {
    if !owner.is_null() {
        unsafe { owner.write(ptr::null_mut()) };
    }
    if !token.is_null() {
        unsafe { token.write(ptr::null_mut()) };
    }
    callback(message, capacity, || {
        if context.is_null() || owner.is_null() || token.is_null() || (rank != 0 && shape.is_null())
        {
            return Err("MLX opaque allocation requires a live allocator, concrete shape and owner/token outputs".into());
        }
        if i32::try_from(rank).is_err()
            || rank
                .checked_mul(std::mem::size_of::<i64>())
                .is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return Err("MLX opaque tensor rank exceeds native metadata/address limits; use concrete representable state dimensions".into());
        }
        let shape = if rank == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(shape, rank) }
        };
        let tensor = allocate_version(dtype, shape)?;
        unsafe {
            token.write(tensor.token);
            owner.write(Box::into_raw(tensor).cast());
        }
        Ok(())
    })
}

fn ready_array(
    owner: &TensorOwner,
    run: impl FnOnce(&Array, usize) -> Result<(), String>,
) -> Result<(), String> {
    let index = allocations()
        .lock()
        .map_err(|_| "MLX opaque allocation registry is poisoned; recreate the provider")?;
    let allocation = index
        .get(&(owner.token as usize))
        .ok_or("MLX opaque owner no longer has a live value version")?;
    let (dtype, shape) = allocation
        .opaque
        .as_ref()
        .ok_or("MLX opaque owner refers to a legacy memory-pattern allocation")?;
    let entry=allocation.entries.get(&0).ok_or("MLX opaque value is uninitialized; complete its producer Run before input, commit or download")?;
    if entry.thread != std::thread::current().id() {
        return Err("MLX opaque value must be accessed on its producer run thread; retain it and use that provider's execution thread".into());
    }
    let array = std::mem::ManuallyDrop::new(Array::from_raw(mlx::mlx_array {
        ctx: entry.handle as *mut c_void,
    }));
    if array.dtype() != mlx_dtype_from_onnx(*dtype) || array.shape() != *shape {
        return Err("MLX opaque retained value no longer matches its declared dtype/shape; reject the producer output and recreate state".into());
    }
    validate_native_array(&array)?;
    run(&array, entry.bytes)
}

unsafe extern "C" fn validate_tensor(
    owner: *mut c_void,
    expected_ready: u32,
    message: *mut c_char,
    capacity: usize,
) -> i32 {
    callback(message, capacity, || {
        if owner.is_null() {
            return Err("MLX opaque validation requires a retained value owner".into());
        }
        let owner = unsafe { &*owner.cast::<TensorOwner>() };
        match expected_ready {
            0 => {
                let index = allocations()
                    .lock()
                    .map_err(|_| "MLX opaque registry is poisoned; recreate the provider")?;
                let allocation = index
                    .get(&(owner.token as usize))
                    .ok_or("MLX opaque output has no live allocated version")?;
                if allocation.opaque.is_none() || !allocation.entries.is_empty() {
                    return Err("MLX opaque output must be a fresh uninitialized version before Run; do not reuse an already completed state slot".into());
                }
                Ok(())
            }
            1 => ready_array(owner, |_, _| Ok(())),
            _ => Err(
                "MLX opaque validation expects ready=0 or ready=1; use the negotiated ABI contract"
                    .into(),
            ),
        }
    })
}

#[cfg(test)]
unsafe fn require_ready(owner: *mut c_void, message: *mut c_char, capacity: usize) -> i32 {
    unsafe { validate_tensor(owner, 1, message, capacity) }
}

unsafe extern "C" fn download_tensor(
    owner: *mut c_void,
    destination: *mut c_void,
    bytes: usize,
    message: *mut c_char,
    capacity: usize,
) -> i32 {
    callback(message, capacity, || {
        if owner.is_null() {
            return Err("MLX opaque download requires its retained value owner".into());
        }
        let owner = unsafe { &*owner.cast::<TensorOwner>() };
        ready_array(owner, |array, actual_bytes| {
            if actual_bytes != bytes || (bytes != 0 && destination.is_null()) {
                return Err("MLX opaque download destination/byte extent differs from the completed value; supply exact caller-funded Host storage".into());
            }
            if bytes != 0 {
                unsafe { ptr::copy(array.data_bytes(), destination.cast(), bytes) };
            }
            Ok(())
        })?;
        Ok(())
    })
}

unsafe extern "C" fn release_tensor(owner: *mut c_void) {
    if owner.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let owner = unsafe { Box::from_raw(owner.cast::<TensorOwner>()) };
        let mut index = match allocations().lock() {
            Ok(index) => index,
            Err(_) => {
                // Keep real Array/native funding quarantined if final release cannot be proven.
                std::mem::forget(owner);
                return;
            }
        };
        if let Some(allocation) = index.remove(&(owner.token as usize)) {
            let layout = allocation.layout;
            drop(index);
            drop(allocation);
            unsafe { dealloc(owner.token.cast(), layout) };
        }
    }));
}

unsafe extern "C" fn release_allocator(context: *mut c_void) {
    if context.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(context.cast::<Context>()) });
        ACTIVE_ALLOCATORS.fetch_sub(1, Ordering::AcqRel);
    }));
}

/// The host retains this exact loaded image/context until every tensor owner releases.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_get_opaque_tensor_allocator(
    version: u32,
    registration: *const c_char,
    output: *mut ort::NxrtOpaqueTensorAllocatorApi,
    message: *mut c_char,
    capacity: usize,
) -> i32 {
    if version != ort::NXRT_OPAQUE_TENSOR_VERSION {
        error(
            message,
            capacity,
            "MLX opaque allocator requires nxrt opaque tensor ABI version 1",
        );
        return 1;
    }
    callback(message, capacity, || {
        if registration.is_null() || output.is_null() {
            return Err(
                "MLX opaque allocator requires a registration name and writable API output".into(),
            );
        }
        let registration = unsafe { CStr::from_ptr(registration) };
        // Empty names select the same default registration as CreateEpFactories.
        let context = Box::into_raw(Box::new(Context {
            _registration: registration.to_owned(),
        }));
        let api = ort::NxrtOpaqueTensorAllocatorApi {
            struct_size: std::mem::size_of::<ort::NxrtOpaqueTensorAllocatorApi>() as u32,
            memory_device_type: ort::OrtMemoryInfoDeviceType_OrtMemoryInfoDeviceType_GPU,
            vendor_id: 0x106B,
            device_id: 0,
            memory_type: ort::OrtDeviceMemoryType_OrtDeviceMemoryType_DEFAULT,
            context: context.cast(),
            allocate: Some(allocate_tensor),
            download: Some(download_tensor),
            validate: Some(validate_tensor),
            release_tensor: Some(release_tensor),
            release_allocator: Some(release_allocator),
        };
        unsafe { output.write(api) };
        ACTIVE_ALLOCATORS.fetch_add(1, Ordering::AcqRel);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, atomic::AtomicUsize};

    unsafe extern "C" fn release_count(owner: *mut c_void) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let count = unsafe { Box::from_raw(owner.cast::<Arc<AtomicUsize>>()) };
            count.fetch_add(1, Ordering::SeqCst);
        }));
    }

    struct Frame<'a> {
        run: Option<Box<dyn FnOnce() + 'a>>,
        failure: Option<String>,
    }
    unsafe extern "C" fn invoke_frame(raw: *mut c_void) {
        let frame = unsafe { &mut *raw.cast::<Frame<'_>>() };
        if let Err(failure) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            frame.run.take().unwrap()();
        })) {
            frame.failure = Some(crate::panic_payload_message(&failure));
        }
    }

    fn native_scope(run: impl FnOnce()) -> (Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let mut table = ptr::null();
        let mut message = [0; 1024];
        assert_eq!(
            unsafe {
                ort::nxrt_mlx_get_native_arena_factory(
                    1,
                    &mut table,
                    message.as_mut_ptr(),
                    message.len(),
                )
            },
            0
        );
        let table = unsafe { &*table };
        let mut rounded = 0;
        assert_eq!(
            unsafe {
                table.capacity.unwrap()(
                    table.context,
                    1 << 20,
                    &mut rounded,
                    message.as_mut_ptr(),
                    message.len(),
                )
            },
            0
        );
        let funding = Arc::new(AtomicUsize::new(0));
        let loan = Arc::new(AtomicUsize::new(0));
        let mut arena = ptr::null_mut();
        assert_eq!(
            unsafe {
                table.create.unwrap()(
                    table.context,
                    rounded,
                    Box::into_raw(Box::new(funding.clone())).cast(),
                    Some(release_count),
                    &mut arena,
                    message.as_mut_ptr(),
                    message.len(),
                )
            },
            0
        );
        let mut frame = Frame {
            run: Some(Box::new(run)),
            failure: None,
        };
        let result = unsafe {
            table.activate.unwrap()(
                arena,
                Box::into_raw(Box::new(loan.clone())).cast(),
                Some(release_count),
                Some(invoke_frame),
                (&mut frame as *mut Frame<'_>).cast(),
                message.as_mut_ptr(),
                message.len(),
            )
        };
        unsafe { table.destroy.unwrap()(arena) };
        assert_eq!(
            result,
            0,
            "{}",
            unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy()
        );
        assert!(frame.failure.is_none(), "{:?}", frame.failure);
        (funding, loan)
    }

    fn dispose(owner: Box<TensorOwner>) {
        unsafe { release_tensor(Box::into_raw(owner).cast()) };
    }

    #[test]
    fn opaque_default_registration_negotiates_and_requires_real_publication() {
        let mut api = std::mem::MaybeUninit::<ort::NxrtOpaqueTensorAllocatorApi>::uninit();
        let mut message = [0; 512];
        assert_eq!(
            unsafe {
                nxrt_get_opaque_tensor_allocator(
                    1,
                    c"".as_ptr(),
                    api.as_mut_ptr(),
                    message.as_mut_ptr(),
                    message.len(),
                )
            },
            0
        );
        let api = unsafe { api.assume_init() };
        let mut owner = ptr::null_mut();
        let mut token = ptr::null_mut();
        let shape = [2i64];
        assert_eq!(
            unsafe {
                api.allocate.unwrap()(
                    api.context,
                    1,
                    shape.as_ptr(),
                    1,
                    &mut owner,
                    &mut token,
                    message.as_mut_ptr(),
                    message.len(),
                )
            },
            0
        );
        assert!(!owner.is_null() && !token.is_null());
        assert_eq!(
            unsafe { api.validate.unwrap()(owner, 0, message.as_mut_ptr(), message.len()) },
            0
        );
        assert_ne!(
            unsafe { api.validate.unwrap()(owner, 1, message.as_mut_ptr(), message.len()) },
            0
        );
        let mut host = [0f32; 2];
        assert_ne!(
            unsafe {
                api.download.unwrap()(
                    owner,
                    host.as_mut_ptr().cast(),
                    8,
                    message.as_mut_ptr(),
                    message.len(),
                )
            },
            0
        );
        unsafe {
            api.release_tensor.unwrap()(owner);
            api.release_allocator.unwrap()(api.context);
        }
    }

    #[test]
    fn opaque_slots_are_unique_exact_and_uninitialized_including_empty() {
        let first = allocate_version(1, &[2, 2]).unwrap();
        let second = allocate_version(1, &[2, 2]).unwrap();
        assert_ne!(first.token, second.token);
        let mut fresh_message = [0; 256];
        assert_eq!(
            unsafe {
                validate_tensor(
                    (&*first as *const TensorOwner).cast_mut().cast(),
                    0,
                    fresh_message.as_mut_ptr(),
                    fresh_message.len(),
                )
            },
            0
        );
        assert!((first.token as usize).is_multiple_of(64));
        assert!(load(first.token, 16, 1, &[2, 2]).is_err());
        let mut message = [0; 256];
        assert_ne!(
            unsafe {
                require_ready(
                    (&*first as *const TensorOwner).cast_mut().cast(),
                    message.as_mut_ptr(),
                    message.len(),
                )
            },
            0
        );
        let empty = allocate_version(1, &[0, 2]).unwrap();
        assert!(load(empty.token, 0, 1, &[0, 2]).is_err());
        assert!(allocate_version(-1, &[1]).is_err());
        assert!(allocate_version(1, &[-1]).is_err());
        assert!(allocate_version(1, &[i64::MAX]).is_err());
        assert!(allocate_version(8, &[1]).is_err());
        dispose(first);
        dispose(second);
        dispose(empty);
    }

    #[test]
    fn opaque_refuses_unfunded_arrays_and_never_mints_ownership_from_a_slot() {
        let owner = allocate_version(1, &[2]).unwrap();
        let source = [1.0f32, 2.0];
        let array = Array::from_data(source.as_ptr().cast(), &[2], mlx::mlx_dtype__MLX_FLOAT32);
        let mut values = VectorArray::new();
        values.append(array.as_raw());
        crate::mlx::eval(&values).unwrap();
        let error = store(owner.token, 8, 1, &array).unwrap_err();
        assert!(error.contains("native-funded"), "{error}");
        assert!(load(owner.token, 8, 1, &[2]).is_err());
        dispose(owner);
    }

    #[test]
    fn opaque_retains_actual_native_storage_versions_completion_and_thread_contract() {
        let first = allocate_version(1, &[2]).unwrap();
        let second = allocate_version(1, &[2]).unwrap();
        let empty = allocate_version(1, &[0]).unwrap();
        let (funding, loan) = native_scope(|| {
            let stream = crate::mlx::Stream::new_default_gpu();
            let mut plan = crate::engine::Plan::new(Vec::new());
            let mut ctx = crate::engine::TranslationContext::new(
                &mut plan,
                ptr::null(),
                ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            let data = [1.0f32, 2.0];
            let base = ctx.keep(Array::from_data(
                data.as_ptr().cast(),
                &[2],
                mlx::mlx_dtype__MLX_FLOAT32,
            ));
            let one = ctx.scalar_f32(1.0);
            let sum = ctx.add(base, one).unwrap();
            let sum = std::mem::ManuallyDrop::new(Array::from_raw(sum));
            assert!(
                store(second.token, 8, 1, &sum)
                    .unwrap_err()
                    .contains("completed")
            );
            let mut values = VectorArray::new();
            values.append(base);
            values.append(sum.as_raw());
            crate::mlx::eval(&values).unwrap();
            let base = std::mem::ManuallyDrop::new(Array::from_raw(base));
            store(first.token, 8, 1, &base).unwrap();
            store(second.token, 8, 1, &sum).unwrap();
            assert!(
                store(first.token, 8, 1, &sum)
                    .unwrap_err()
                    .contains("fresh output")
            );
            assert!(load(first.token, 8, 1, &[1, 2]).is_err());
            assert!(load(first.token, 8, 7, &[1]).is_err());
            let zero = Array::from_data(ptr::null(), &[0], mlx::mlx_dtype__MLX_FLOAT32);
            store(empty.token, 0, 1, &zero).unwrap();
        });
        assert_eq!(funding.load(Ordering::SeqCst), 0);
        assert_eq!(loan.load(Ordering::SeqCst), 0);
        let mut a = [0.0f32; 2];
        let mut b = [0.0f32; 2];
        let mut message = [0; 512];
        for (owner, out) in [(&first, &mut a), (&second, &mut b)] {
            let owner = (&**owner as *const TensorOwner).cast_mut().cast();
            assert_eq!(
                unsafe { require_ready(owner, message.as_mut_ptr(), message.len()) },
                0
            );
            assert_eq!(
                unsafe {
                    download_tensor(
                        owner,
                        out.as_mut_ptr().cast(),
                        8,
                        message.as_mut_ptr(),
                        message.len(),
                    )
                },
                0
            );
        }
        assert_ne!(
            unsafe {
                validate_tensor(
                    (&*first as *const TensorOwner).cast_mut().cast(),
                    0,
                    message.as_mut_ptr(),
                    message.len(),
                )
            },
            0
        );
        assert_eq!(a, [1.0, 2.0]);
        assert_eq!(b, [2.0, 3.0]);
        let token = (&*first as *const TensorOwner) as usize;
        assert_ne!(
            std::thread::spawn(move || {
                let mut message = [0; 256];
                unsafe { require_ready(token as *mut c_void, message.as_mut_ptr(), message.len()) }
            })
            .join()
            .unwrap(),
            0
        );
        let mut message = [0; 256];
        assert_eq!(
            unsafe {
                download_tensor(
                    (&*empty as *const TensorOwner).cast_mut().cast(),
                    ptr::null_mut(),
                    0,
                    message.as_mut_ptr(),
                    message.len(),
                )
            },
            0
        );
        dispose(empty);
        dispose(first);
        assert_eq!(funding.load(Ordering::SeqCst), 0);
        let owner = Box::into_raw(second) as usize;
        std::thread::spawn(move || unsafe { release_tensor(owner as *mut c_void) })
            .join()
            .unwrap();
        assert_eq!(funding.load(Ordering::SeqCst), 1);
        assert_eq!(loan.load(Ordering::SeqCst), 1);
    }
}
