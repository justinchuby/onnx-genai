//! Safe ownership and graph assembly for the primitive Drift ABI.

use std::{
    ffi::{c_char, c_void},
    ops::Range,
    path::Path,
    ptr::{self, NonNull},
    rc::Rc,
    sync::Arc,
};

use mldrift_sys::v5 as ffi;
use nxrt_ep_api::{EpError, Result};

/// Private operator domain for Drift-internal fused operators.
/// Kept distinct from shared `pkg.nxrt._private` cross-EP operators.
pub(crate) const DRIFT_DOMAIN: &str = "pkg.nxrt._private.drift";

pub(crate) mod builder;
pub(crate) mod graph;
mod packed_rhs_matmul;
mod prologue_fusion;
mod rank_lookup;
pub(crate) mod rewrite;
mod rotary_layout;
mod row_binding;
pub(crate) mod row_host;
pub(crate) use row_binding::RowIndexCompiler;
pub(crate) mod session_graph;
mod share_indices;
mod stream_writeback;
mod tail_state;
pub(crate) mod transpose_matmul;
mod visibility;
use builder::{Executable, Tensor};

fn invalid(message: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift v5: {message}"))
}

fn entry<F: Copy>(function: Option<F>, name: &str) -> Result<F> {
    function.ok_or_else(|| invalid(format!("backend omits {name}; rebuild the v5 backend")))
}

fn call(
    operation: &str,
    invoke: impl FnOnce(ffi::NxrtDriftError) -> ffi::NxrtDriftStatus,
) -> Result<()> {
    let mut message = [0u8; 1024];
    let status = invoke(ffi::NxrtDriftError {
        data: message.as_mut_ptr().cast(),
        capacity: message.len(),
    });
    if status == ffi::NXRT_DRIFT_FFI_OK as i32 {
        return Ok(());
    }
    let end = message
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(message.len());
    let detail = String::from_utf8_lossy(&message[..end]);
    Err(invalid(format!(
        "{operation} failed (status {status}): {}",
        if detail.is_empty() {
            "no backend diagnostic; inspect the device and backend logs"
        } else {
            detail.as_ref()
        },
    )))
}

#[derive(Debug)]
struct Owned<T> {
    raw: NonNull<T>,
    release: unsafe extern "C" fn(*mut T),
}

impl<T> Owned<T> {
    fn new(
        operation: &str,
        release: unsafe extern "C" fn(*mut T),
        create: impl FnOnce(*mut *mut T, ffi::NxrtDriftError) -> ffi::NxrtDriftStatus,
    ) -> Result<Self> {
        let mut raw = ptr::null_mut();
        call(operation, |error| create(&mut raw, error))?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| invalid(format!("{operation} returned a null handle after success")))?;
        Ok(Self { raw, release })
    }

    fn ptr(&self) -> *mut T {
        self.raw.as_ptr()
    }
}

impl<T> Drop for Owned<T> {
    fn drop(&mut self) {
        // SAFETY: this handle was returned by a successful creation and is released once.
        unsafe { (self.release)(self.ptr()) };
    }
}

type BorrowHostBuffer = unsafe extern "C" fn(
    *mut ffi::NxrtDriftDevice,
    *mut std::ffi::c_void,
    usize,
    u32,
    *mut *mut ffi::NxrtDriftBuffer,
    ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus;

#[derive(Clone)]
pub(crate) struct Api {
    table: ffi::NxrtDriftApiV5,
    borrow_host_buffer: Option<BorrowHostBuffer>,
    _library: Option<Arc<libloading::Library>>,
}

impl Api {
    pub(crate) fn table(&self) -> &ffi::NxrtDriftApiV5 {
        &self.table
    }

    #[cfg(test)]
    pub(crate) fn from_test_table(table: ffi::NxrtDriftApiV5) -> Self {
        Self {
            table,
            borrow_host_buffer: None,
            _library: None,
        }
    }

    /// # Safety
    /// The loaded library must be trusted and implement the ABI for any
    /// versioned symbol it defines.
    pub(crate) unsafe fn query(
        library: Arc<libloading::Library>,
        path: &Path,
    ) -> Result<Option<Self>> {
        // SAFETY: the caller vouches for the native library and its ABI.
        let Ok(query) = (unsafe {
            library
                .get::<unsafe extern "C" fn() -> *const ffi::NxrtDriftApiV5>(b"nxrt_drift_api_v5")
        }) else {
            return Ok(None);
        };
        // SAFETY: the versioned query returns the static table for this live library.
        let table = unsafe { query().as_ref().copied() }.ok_or_else(|| EpError::EpLoadFailed {
            path: path.to_owned(),
            reason: "ML Drift v5 returned a null API table".into(),
        })?;
        // SAFETY: this optional symbol has its own versioned ABI.
        let borrow_host_buffer =
            unsafe { library.get::<BorrowHostBuffer>(b"nxrt_drift_borrow_host_buffer_v1") }
                .ok()
                .map(|entry| *entry);
        Ok(Some(Self {
            table,
            borrow_host_buffer,
            _library: Some(library),
        }))
    }
}

/// Owns a host executable and keeps the shared library live through release.
#[derive(Debug)]
pub(crate) struct HostExecutable {
    handle: Owned<ffi::NxrtDriftExecutable>,
    input_count: usize,
    output_count: usize,
    run_host: ffi::NxrtDriftRunHost,
    run_host_mapped: ffi::NxrtDriftRunHostMapped,
    run_host_filled: ffi::NxrtDriftRunHostFilled,
    _library: Option<Arc<libloading::Library>>,
}

impl HostExecutable {
    /// # Safety
    /// The builder must belong to this API. Every ID must be live in the
    /// builder, which must remain valid until compilation returns.
    pub(crate) unsafe fn compile(
        api: &Api,
        builder: NonNull<ffi::NxrtDriftBuilder>,
        input_count: usize,
        outputs: &[ffi::NxrtDriftValue],
    ) -> Result<Self> {
        let compile = entry(api.table().compile, "compile")?;
        let release = entry(api.table().release_executable, "release_executable")?;
        let handle = Owned::new("compile Drift host graph", release, |out, error| {
            // SAFETY: the caller keeps the builder and its output IDs live.
            unsafe {
                compile(
                    builder.as_ptr(),
                    outputs.as_ptr(),
                    outputs.len(),
                    out,
                    error,
                )
            }
        })?;
        Ok(Self {
            handle,
            input_count,
            output_count: outputs.len(),
            run_host: api.table.run_host,
            run_host_mapped: api.table.run_host_mapped,
            run_host_filled: api.table.run_host_filled,
            _library: api._library.clone(),
        })
    }

    fn validate_ports(
        &self,
        inputs: &[*const c_void],
        outputs: &[*mut c_void],
        error: &mut [c_char],
    ) -> bool {
        if inputs.len() == self.input_count && outputs.len() == self.output_count {
            return true;
        }
        let message = format!(
            "Drift host graph expects {} inputs and {} outputs, got {} inputs and {} outputs; bind one buffer per compiled port",
            self.input_count,
            self.output_count,
            inputs.len(),
            outputs.len()
        );
        if let Some(last) = error.len().checked_sub(1) {
            let length = message.len().min(last);
            for (dst, src) in error[..length].iter_mut().zip(message.bytes()) {
                *dst = src as c_char;
            }
            error[length] = 0;
        }
        false
    }

    /// # Safety
    /// Each input and output pointer must cover its compiled port and stay
    /// live for this synchronous call. Writable ranges must be exclusive.
    pub(crate) unsafe fn run(
        &self,
        inputs: &[*const c_void],
        outputs: &[*mut c_void],
        error: &mut [c_char],
    ) -> i32 {
        if !self.validate_ports(inputs, outputs, error) {
            return ffi::NXRT_DRIFT_FFI_INVALID_ARGUMENT as i32;
        }
        let Some(run) = self.run_host else {
            return ffi::NXRT_DRIFT_FFI_UNSUPPORTED as i32;
        };
        // SAFETY: the checked slices contain exactly the compiled ports.
        unsafe {
            run(
                self.handle.ptr(),
                inputs.as_ptr(),
                outputs.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        }
    }

    /// # Safety
    /// Bind complete ports as in `run`. Keep the immutable mapping and its
    /// underlying storage valid through the call.
    pub(crate) unsafe fn run_mapped(
        &self,
        inputs: &[*const c_void],
        outputs: &[*mut c_void],
        mapping: &ffi::NxrtDriftInputMapping,
        error: &mut [c_char],
    ) -> i32 {
        if !self.validate_ports(inputs, outputs, error) {
            return ffi::NXRT_DRIFT_FFI_INVALID_ARGUMENT as i32;
        }
        let Some(run) = self.run_host_mapped else {
            return ffi::NXRT_DRIFT_FFI_UNSUPPORTED as i32;
        };
        // SAFETY: port counts were checked and the caller keeps all storage live.
        unsafe {
            run(
                self.handle.ptr(),
                inputs.as_ptr(),
                outputs.as_ptr(),
                mapping,
                error.as_mut_ptr(),
                error.len(),
            )
        }
    }

    /// # Safety
    /// Bind complete ports as in `run`, except for the input supplied by
    /// `fill`. The callback may use `context` only during this synchronous
    /// call and must honor the native input-fill contract.
    pub(crate) unsafe fn run_filled(
        &self,
        inputs: &[*const c_void],
        outputs: &[*mut c_void],
        input_index: usize,
        fill: ffi::NxrtDriftFillInput,
        context: *mut c_void,
        error: &mut [c_char],
    ) -> i32 {
        if !self.validate_ports(inputs, outputs, error) {
            return ffi::NXRT_DRIFT_FFI_INVALID_ARGUMENT as i32;
        }
        let Some(run) = self.run_host_filled else {
            return ffi::NXRT_DRIFT_FFI_UNSUPPORTED as i32;
        };
        // SAFETY: port counts were checked and all storage and context remain live.
        unsafe {
            run(
                self.handle.ptr(),
                inputs.as_ptr(),
                outputs.as_ptr(),
                input_index,
                fill,
                context,
                error.as_mut_ptr(),
                error.len(),
            )
        }
    }
}

struct DeviceInner {
    handle: Owned<ffi::NxrtDriftDevice>,
    api: Api,
}

/// Intrinsically single-threaded. All resources retain the device and its library.
#[derive(Clone)]
pub(crate) struct Device(Rc<DeviceInner>);

impl Device {
    /// # Safety
    /// The library at `path` must be trusted native code implementing mldrift.h.
    #[cfg(test)]
    pub(crate) unsafe fn open(path: &Path, ordinal: u32) -> Result<Self> {
        let failure = |reason| EpError::EpLoadFailed {
            path: path.to_owned(),
            reason,
        };
        // SAFETY: the caller vouches for the native library and its ABI.
        let library = unsafe { libloading::Library::new(path) }
            .map_err(|error| failure(format!("load ML Drift v5: {error}")))?;
        // SAFETY: same trust boundary as loading the backend.
        let api = unsafe { Api::query(Arc::new(library), path)? }
            .ok_or_else(|| failure("backend does not export nxrt_drift_api_v5".into()))?;
        Self::open_device(api, ordinal)
    }

    pub(crate) fn raw_device(&self) -> *mut ffi::NxrtDriftDevice {
        self.0.handle.ptr()
    }

    pub(crate) fn open_device(api: Api, ordinal: u32) -> Result<Self> {
        let open = entry(api.table.open_device, "open_device")?;
        let release = entry(api.table.release_device, "release_device")?;
        let handle = Owned::new(&format!("open device {ordinal}"), release, |out, error| {
            // SAFETY: the library is live and both output pointers are writable.
            unsafe { open(ordinal, out, error) }
        })?;
        Ok(Self(Rc::new(DeviceInner { handle, api })))
    }

    fn table(&self) -> &ffi::NxrtDriftApiV5 {
        &self.0.api.table
    }

    pub(super) fn api(&self) -> &Api {
        &self.0.api
    }

    pub(crate) fn info(&self) -> Result<ffi::NxrtDriftDeviceInfo> {
        let function = entry(self.table().device_info, "device_info")?;
        let mut info = std::mem::MaybeUninit::uninit();
        call("query device capabilities", |error| {
            // SAFETY: the device is live and info is writable.
            unsafe { function(self.0.handle.ptr(), info.as_mut_ptr(), error) }
        })?;
        // SAFETY: the v5 contract initializes the descriptor on success.
        Ok(unsafe { info.assume_init() })
    }

    pub(crate) fn supports_tensor_ops(&self) -> Result<bool> {
        Ok(self.info()?.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_TENSOR_OPS) != 0)
    }

    pub(crate) fn allocate(&self, bytes: usize, host_visible: bool) -> Result<Buffer<'static>> {
        if bytes == 0 || bytes > isize::MAX as usize {
            return Err(invalid(
                "buffer byte extent must be positive and fit in isize",
            ));
        }
        let allocate = entry(self.table().allocate_buffer, "allocate_buffer")?;
        let release = entry(self.table().release_buffer, "release_buffer")?;
        let handle = Owned::new("allocate buffer", release, |out, error| {
            // SAFETY: the device is live and the result pointer is writable.
            unsafe {
                allocate(
                    self.0.handle.ptr(),
                    bytes,
                    u32::from(host_visible),
                    out,
                    error,
                )
            }
        })?;
        Ok(Buffer {
            handle,
            device: self.clone(),
            bytes,
            imported: None,
            borrowed_output: None,
        })
    }

    pub(crate) fn import<'a>(&self, data: &'a [u8]) -> Result<Buffer<'a>> {
        // SAFETY: the slice covers the complete input extent.
        unsafe { self.import_backing(data, data.len()) }
    }

    /// # Safety
    /// The import extent must be readable and immutable for the full buffer
    /// lifetime, even when it includes padding beyond the logical slice.
    pub(crate) unsafe fn import_backing<'a>(
        &self,
        data: &'a [u8],
        import_bytes: usize,
    ) -> Result<Buffer<'a>> {
        if data.is_empty() || import_bytes < data.len() {
            return Err(invalid("imported buffer byte extent must be positive"));
        }
        let import = entry(self.table().import_host_buffer, "import_host_buffer")?;
        let release = entry(self.table().release_buffer, "release_buffer")?;
        let handle = Owned::new("import immutable host buffer", release, |out, error| {
            // SAFETY: the borrow outlives the returned handle and data stays read-only.
            unsafe {
                import(
                    self.0.handle.ptr(),
                    data.as_ptr().cast(),
                    import_bytes,
                    out,
                    error,
                )
            }
        })?;
        Ok(Buffer {
            handle,
            device: self.clone(),
            bytes: data.len(),
            imported: Some(data),
            borrowed_output: None,
        })
    }

    pub(crate) fn can_borrow_host(&self) -> bool {
        self.0.api.borrow_host_buffer.is_some()
    }

    pub(crate) fn borrow_input<'a>(&self, bytes: &'a [u8]) -> Result<Buffer<'a>> {
        let borrow = entry(self.0.api.borrow_host_buffer, "borrow_host_buffer")?;
        let release = entry(self.table().release_buffer, "release_buffer")?;
        let handle = Owned::new("borrow host input", release, |out, error| {
            // SAFETY: access mode zero only reads the live slice.
            unsafe {
                borrow(
                    self.0.handle.ptr(),
                    bytes.as_ptr().cast_mut().cast(),
                    bytes.len(),
                    0,
                    out,
                    error,
                )
            }
        })?;
        Ok(Buffer {
            handle,
            device: self.clone(),
            bytes: bytes.len(),
            imported: Some(bytes),
            borrowed_output: None,
        })
    }

    /// The tensor must be validated, dense, writable host memory.
    pub(crate) unsafe fn borrow_output<'a>(
        &self,
        tensor: &'a mut nxrt_ep_api::TensorMut<'_>,
    ) -> Result<Buffer<'a>> {
        let borrow = entry(self.0.api.borrow_host_buffer, "borrow_host_buffer")?;
        let release = entry(self.table().release_buffer, "release_buffer")?;
        let bytes = tensor.byte_size();
        let handle = Owned::new("borrow host output", release, |out, error| {
            // SAFETY: the caller validated this dense, writable host tensor.
            // Buffer holds the exclusive borrow for the native handle's lifetime.
            unsafe {
                borrow(
                    self.0.handle.ptr(),
                    tensor.data_ptr_mut::<u8>().cast(),
                    bytes,
                    1,
                    out,
                    error,
                )
            }
        })?;
        Ok(Buffer {
            handle,
            device: self.clone(),
            bytes,
            imported: None,
            borrowed_output: Some(std::marker::PhantomData),
        })
    }

    pub(crate) fn execute(&self, commands: &[Dispatch<'_>]) -> Result<()> {
        let mut ports = Vec::with_capacity(commands.len());
        for command in commands {
            ports.push(command.validate(self)?);
        }
        let commands: Vec<_> = commands
            .iter()
            .zip(&ports)
            .map(|(command, (inputs, outputs))| ffi::NxrtDriftDispatch {
                executable: command.executable.handle.ptr(),
                inputs: inputs.as_ptr(),
                input_count: inputs.len(),
                outputs: outputs.as_ptr(),
                output_count: outputs.len(),
            })
            .collect();
        if commands.is_empty() {
            return Ok(());
        }
        let execute = entry(self.table().execute, "execute")?;
        call("execute graph batch", |error| {
            // SAFETY: the checked spans, arrays and handles stay live until execution returns.
            unsafe {
                execute(
                    self.0.handle.ptr(),
                    commands.as_ptr(),
                    commands.len(),
                    error,
                )
            }
        })
    }
}

pub(crate) struct Buffer<'a> {
    handle: Owned<ffi::NxrtDriftBuffer>,
    device: Device,
    bytes: usize,
    imported: Option<&'a [u8]>,
    borrowed_output: Option<std::marker::PhantomData<&'a mut [u8]>>,
}

impl Buffer<'_> {
    pub(crate) fn host_bytes(&mut self) -> Result<&mut [u8]> {
        if self.imported.is_some() || self.borrowed_output.is_some() {
            return Err(invalid("external buffers do not expose owned host bytes"));
        }
        let address = entry(
            self.device.table().buffer_host_address,
            "buffer_host_address",
        )?;
        let mut pointer = ptr::null_mut();
        call("map host-visible buffer", |error| {
            // SAFETY: the buffer is exclusively borrowed and the result slot is writable.
            unsafe { address(self.handle.ptr(), &mut pointer, error) }
        })?;
        let pointer = NonNull::new(pointer.cast::<u8>())
            .ok_or_else(|| invalid("buffer_host_address returned null after success"))?;
        // SAFETY: the ABI supplies the initialized allocation extent, and the
        // exclusive borrow prevents spans and further operations on this buffer.
        Ok(unsafe { std::slice::from_raw_parts_mut(pointer.as_ptr(), self.bytes) })
    }

    pub(crate) fn span(&self, range: Range<usize>) -> Result<Span<'_>> {
        if range.start >= range.end || range.end > self.bytes {
            return Err(invalid(format!(
                "buffer range {range:?} must be nonempty and inside 0..{}",
                self.bytes
            )));
        }
        Ok(Span {
            buffer: self,
            offset: range.start,
            bytes: range.end - range.start,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Span<'a> {
    buffer: &'a Buffer<'a>,
    offset: usize,
    bytes: usize,
}

impl Span<'_> {
    fn raw(self) -> ffi::NxrtDriftBufferSpan {
        ffi::NxrtDriftBufferSpan {
            buffer: self.buffer.handle.ptr(),
            offset: self.offset,
            bytes: self.bytes,
        }
    }

    fn check_length(self, bytes: usize) -> Result<()> {
        if self.bytes != bytes {
            return Err(invalid(format!(
                "buffer span has {} bytes, expected {bytes}",
                self.bytes
            )));
        }
        Ok(())
    }

    pub(crate) fn read(self, destination: &mut [u8]) -> Result<()> {
        self.check_length(destination.len())?;
        if self.buffer.borrowed_output.is_some() {
            return Err(invalid("borrowed host buffers are output-only"));
        }
        let read = entry(self.buffer.device.table().read_buffer, "read_buffer")?;
        call("read buffer", |error| {
            // SAFETY: the destination is writable and has the checked span extent.
            unsafe { read(self.raw(), destination.as_mut_ptr().cast(), error) }
        })
    }

    pub(crate) fn write(self, source: &[u8]) -> Result<()> {
        self.check_length(source.len())?;
        self.check_writable()?;
        let write = entry(self.buffer.device.table().write_buffer, "write_buffer")?;
        call("write buffer", |error| {
            // SAFETY: the source is readable, disjoint from owned storage, and has the checked extent.
            unsafe { write(self.raw(), source.as_ptr().cast(), error) }
        })
    }

    fn check_writable(self) -> Result<()> {
        if self.buffer.imported.is_some() {
            return Err(invalid(
                "imported host buffers are immutable; bind owned storage for writes",
            ));
        }
        Ok(())
    }
}

pub(crate) struct Dispatch<'a> {
    pub(crate) executable: &'a Executable,
    pub(crate) inputs: &'a [Span<'a>],
    pub(crate) outputs: &'a [Span<'a>],
}

type NativePorts = (Vec<ffi::NxrtDriftBufferSpan>, Vec<ffi::NxrtDriftBufferSpan>);

impl Dispatch<'_> {
    fn validate(&self, device: &Device) -> Result<NativePorts> {
        if !Rc::ptr_eq(&self.executable.device.0, &device.0) {
            return Err(invalid("executable belongs to another device"));
        }
        let bind = |spans: &[Span<'_>], expected: &[Tensor], role: &str| -> Result<Vec<_>> {
            if spans.len() != expected.len() {
                return Err(invalid(format!(
                    "{role} count is {}, expected {}",
                    spans.len(),
                    expected.len()
                )));
            }
            spans
                .iter()
                .zip(expected)
                .enumerate()
                .map(|(index, (&span, &tensor))| {
                    let bytes = tensor.bytes;
                    if !Rc::ptr_eq(&span.buffer.device.0, &device.0) {
                        return Err(invalid(format!("{role} {index} belongs to another device")));
                    }
                    if span.bytes != bytes {
                        return Err(invalid(format!(
                            "{role} {index} has {} bytes, expected {bytes}",
                            span.bytes
                        )));
                    }
                    let alignment = tensor.element_bytes();
                    if !span.offset.is_multiple_of(alignment) {
                        return Err(invalid(format!(
                            "{role} {index} offset {} must be aligned to {alignment} bytes",
                            span.offset
                        )));
                    }
                    Ok(span.raw())
                })
                .collect()
        };
        if self
            .inputs
            .iter()
            .any(|span| span.buffer.borrowed_output.is_some())
        {
            return Err(invalid("borrowed host buffers are output-only"));
        }
        let inputs = bind(self.inputs, &self.executable.inputs, "input")?;
        let outputs = bind(self.outputs, &self.executable.outputs, "output")?;
        // Check writability and detect overlapping output spans in O(O log O + I log O)
        // instead of O(O * (I + O)): sort output spans by (buffer_ptr, offset), check
        // adjacent output pairs, then test each input against same-handle outputs with
        // an MRU miss cache (most inputs share only 1-2 immutable weight handles).
        let mut out_spans: Vec<(usize, usize, usize, usize)> =
            Vec::with_capacity(self.outputs.len());
        for (index, &output) in self.outputs.iter().enumerate() {
            output.check_writable()?;
            let ptr = output.buffer.handle.ptr() as usize;
            out_spans.push((ptr, output.offset, output.offset + output.bytes, index));
        }
        out_spans.sort_unstable_by_key(|&(ptr, off, _, _)| (ptr, off));
        for pair in out_spans.windows(2) {
            let (p0, _, e0, i0) = pair[0];
            let (p1, s1, _, i1) = pair[1];
            if p0 == p1 && s1 < e0 {
                let later = i0.max(i1);
                return Err(invalid(format!(
                    "output {later} overlaps another bound span in the same dispatch"
                )));
            }
        }
        let mut last_miss_ptr = 0usize;
        for &input in self.inputs {
            let ptr = input.buffer.handle.ptr() as usize;
            if ptr == last_miss_ptr {
                continue;
            }
            let pos = out_spans.partition_point(|&(p, _, _, _)| p < ptr);
            if pos >= out_spans.len() || out_spans[pos].0 != ptr {
                last_miss_ptr = ptr;
                continue;
            }
            let in_start = input.offset;
            let in_end = input.offset + input.bytes;
            for &(p, out_start, out_end, out_idx) in &out_spans[pos..] {
                if p != ptr {
                    break;
                }
                if out_start < in_end && in_start < out_end {
                    return Err(invalid(format!(
                        "output {out_idx} overlaps another bound span in the same dispatch"
                    )));
                }
            }
        }
        Ok((inputs, outputs))
    }
}

#[cfg(all(test, unix))]
mod tests;
