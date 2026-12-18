use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex};

use libloading::Library;
use nxrt_ep_api::{EpError, Result};

use crate::ffi::{load_library, symbol};
use crate::hip::{Handle, HipDevice};

const INPUT_NAMES: [&CStr; 2] = [c"lhs", c"rhs"];

type Destroy = unsafe extern "C" fn(Handle) -> c_int;

macro_rules! migraphx_api {
    ($($name:ident: $signature:ty),+ $(,)?) => {
        pub(crate) struct Migraphx {
            _library: Library,
            $($name: $signature,)+
        }

        impl Migraphx {
            pub(crate) fn load(path: &Path) -> Result<Arc<Self>> {
                let library = load_library(path)?;
                // SAFETY: Signatures below match the MIGraphX C API.
                unsafe {
                    Ok(Arc::new(Self {
                        $($name: symbol(&library, CStr::from_bytes_with_nul(
                            concat!("migraphx_", stringify!($name), "\0").as_bytes(),
                        ).expect("static C symbol name"))?,)+
                        _library: library,
                    }))
                }
            }
        }
    };
}

migraphx_api! {
    onnx_options_create: unsafe extern "C" fn(*mut Handle) -> c_int,
    onnx_options_destroy: Destroy,
    parse_onnx_buffer: unsafe extern "C" fn(*mut Handle, *const c_void, usize, Handle) -> c_int,
    program_destroy: Destroy,
    target_create: unsafe extern "C" fn(*mut Handle, *const c_char) -> c_int,
    target_destroy: Destroy,
    compile_options_create: unsafe extern "C" fn(*mut Handle) -> c_int,
    compile_options_destroy: Destroy,
    compile_options_set_offload_copy: unsafe extern "C" fn(Handle, bool) -> c_int,
    compile_options_set_fast_math: unsafe extern "C" fn(Handle, bool) -> c_int,
    program_compile: unsafe extern "C" fn(Handle, Handle, Handle) -> c_int,
    program_get_parameter_shapes: unsafe extern "C" fn(*mut Handle, Handle) -> c_int,
    program_parameter_shapes_destroy: Destroy,
    program_parameter_shapes_size: unsafe extern "C" fn(*mut usize, Handle) -> c_int,
    program_parameter_shapes_names: unsafe extern "C" fn(*mut *const c_char, Handle) -> c_int,
    program_parameter_shapes_get: unsafe extern "C" fn(*mut *const c_void, Handle, *const c_char) -> c_int,
    shape_lengths: unsafe extern "C" fn(*mut *const usize, *mut usize, *const c_void) -> c_int,
    shape_standard: unsafe extern "C" fn(*mut bool, *const c_void) -> c_int,
    shape_type: unsafe extern "C" fn(*mut c_int, *const c_void) -> c_int,
    argument_create: unsafe extern "C" fn(*mut Handle, *const c_void, Handle) -> c_int,
    argument_destroy: Destroy,
    program_parameters_create: unsafe extern "C" fn(*mut Handle) -> c_int,
    program_parameters_destroy: Destroy,
    program_parameters_add: unsafe extern "C" fn(Handle, *const c_char, *const c_void) -> c_int,
    program_run_async: unsafe extern "C" fn(*mut Handle, Handle, Handle, Handle, *const c_char) -> c_int,
    arguments_destroy: Destroy,
    arguments_size: unsafe extern "C" fn(*mut usize, Handle) -> c_int,
    arguments_get: unsafe extern "C" fn(*mut *const c_void, Handle, usize) -> c_int,
    argument_buffer: unsafe extern "C" fn(*mut *mut c_char, *const c_void) -> c_int,
}

fn check(status: c_int, operation: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(EpError::KernelFailed(format!(
            "MIGraphX {operation} failed (status {status}); check the ROCm/MIGraphX diagnostics, admitted tensor geometry, and GPU memory"
        )))
    }
}

struct Owned {
    handle: NonNull<c_void>,
    destroy: Destroy,
    operation: &'static str,
}

// SAFETY: These exclusively owned heap handles may be moved; access to
// a compiled program and its parameter metadata is serialized by Program.
unsafe impl Send for Owned {}

impl Owned {
    fn create(
        operation: &'static str,
        destroy: Destroy,
        call: impl FnOnce(*mut Handle) -> c_int,
    ) -> Result<Self> {
        let mut handle = ptr::null_mut();
        check(call(&mut handle), operation)?;
        let handle = NonNull::new(handle).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "MIGraphX {operation} returned a null handle; check the ROCm library version"
            ))
        })?;
        Ok(Self {
            handle,
            destroy,
            operation,
        })
    }

    fn ptr(&self) -> Handle {
        self.handle.as_ptr()
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: This handle is uniquely owned and its paired library remains loaded.
        let status = unsafe { (self.destroy)(self.ptr()) };
        if status != 0 {
            tracing::error!(
                status,
                creation = self.operation,
                "MIGraphX handle destruction failed"
            );
        }
    }
}

struct Compiled {
    parameters: Owned,
    program: Owned,
    output_name: CString,
}

pub(crate) struct Program {
    compiled: Mutex<Option<Compiled>>,
    api: Arc<Migraphx>,
    hip: Arc<HipDevice>,
}

impl Program {
    pub(crate) fn compile(
        api: Arc<Migraphx>,
        hip: Arc<HipDevice>,
        onnx: &[u8],
        shapes: &[[usize; 2]; 3],
    ) -> Result<Self> {
        let _guard = hip.select()?;
        // SAFETY: Every constructor receives a writable output slot. Other arguments
        // use live handles from the same API and the model bytes live through parsing.
        let compiled = unsafe {
            let parse = Owned::create("onnx_options_create", api.onnx_options_destroy, |out| {
                (api.onnx_options_create)(out)
            })?;
            let program = Owned::create("parse_onnx_buffer", api.program_destroy, |out| {
                (api.parse_onnx_buffer)(out, onnx.as_ptr().cast(), onnx.len(), parse.ptr())
            })?;
            let target = Owned::create("target_create(gpu)", api.target_destroy, |out| {
                (api.target_create)(out, c"gpu".as_ptr())
            })?;
            let options = Owned::create(
                "compile_options_create",
                api.compile_options_destroy,
                |out| (api.compile_options_create)(out),
            )?;
            check(
                (api.compile_options_set_offload_copy)(options.ptr(), false),
                "disable automatic host transfers",
            )?;
            check(
                (api.compile_options_set_fast_math)(options.ptr(), false),
                "disable fast math",
            )?;
            check(
                (api.program_compile)(program.ptr(), target.ptr(), options.ptr()),
                "program_compile(gpu)",
            )?;
            let parameters = Owned::create(
                "program_get_parameter_shapes",
                api.program_parameter_shapes_destroy,
                |out| (api.program_get_parameter_shapes)(out, program.ptr()),
            )?;
            let output_name = api.output_name(&parameters)?;
            for (name, expected) in INPUT_NAMES
                .into_iter()
                .chain([output_name.as_c_str()])
                .zip(shapes)
            {
                api.validate_shape(&parameters, name, *expected)?;
            }
            Compiled {
                parameters,
                program,
                output_name,
            }
        };
        drop(_guard);
        Ok(Self {
            compiled: Mutex::new(Some(compiled)),
            api,
            hip,
        })
    }

    /// Buffers must be live FP32 ranges on the selected GPU and match the
    /// parameters checked at compilation. The output must not alias an input.
    pub(crate) unsafe fn run(&self, buffers: [Handle; 3]) -> Result<()> {
        let _guard = self.hip.select()?;
        let compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "MIGraphX program lock is poisoned; rebuild the AMD GPU session".into(),
            )
        })?;
        let compiled = compiled.as_ref().ok_or_else(|| {
            EpError::KernelFailed(
                "MIGraphX program was released; rebuild the AMD GPU session".into(),
            )
        })?;
        let api = &self.api;
        // SAFETY: Shapes and argument buffers were checked against this program;
        // the program lock, HIP stream, and buffers live through synchronization.
        unsafe {
            let params = Owned::create(
                "program_parameters_create",
                api.program_parameters_destroy,
                |out| (api.program_parameters_create)(out),
            )?;
            let mut arguments = Vec::with_capacity(buffers.len());
            for (name, buffer) in INPUT_NAMES
                .into_iter()
                .chain([compiled.output_name.as_c_str()])
                .zip(buffers)
            {
                let shape = api.parameter_shape(&compiled.parameters, name)?;
                let argument = Owned::create("argument_create", api.argument_destroy, |out| {
                    (api.argument_create)(out, shape.as_ptr(), buffer)
                })?;
                check(
                    (api.program_parameters_add)(params.ptr(), name.as_ptr(), argument.ptr()),
                    "program_parameters_add",
                )?;
                arguments.push(argument);
            }
            let results = Owned::create("program_run_async", api.arguments_destroy, |out| {
                (api.program_run_async)(
                    out,
                    compiled.program.ptr(),
                    params.ptr(),
                    self.hip.stream(),
                    c"ihipStream_t".as_ptr(),
                )
            });
            let completion = self.hip.synchronize_selected();
            let results = results?;
            completion?;
            api.check_output(&results, buffers[2])
        }
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let compiled = self
            .compiled
            .get_mut()
            .unwrap_or_else(|error| error.into_inner())
            .take();
        let guard = self.hip.select();
        if let Err(error) = &guard {
            tracing::error!(%error, "Cannot select MIGraphX program device for teardown");
        }
        drop(compiled);
    }
}

impl Migraphx {
    unsafe fn output_name(&self, parameters: &Owned) -> Result<CString> {
        let mut count = 0;
        // SAFETY: `parameters` owns the compiled parameter-shape mapping.
        unsafe {
            check(
                (self.program_parameter_shapes_size)(&mut count, parameters.ptr()),
                "program_parameter_shapes_size",
            )?;
            if count != 3 {
                return Err(EpError::KernelFailed(format!(
                    "MIGraphX MatMul compiled with {count} parameters, expected two inputs and one device output; check MIGraphX GPU direct binding support"
                )));
            }
            let mut names = [ptr::null(); 3];
            check(
                (self.program_parameter_shapes_names)(names.as_mut_ptr(), parameters.ptr()),
                "program_parameter_shapes_names",
            )?;
            for name in names {
                if !name.is_null() {
                    let name = CStr::from_ptr(name);
                    if name.to_bytes().rsplit(|&byte| byte == b':').next() == Some(b"#output_0") {
                        return Ok(name.to_owned());
                    }
                }
            }
        }
        Err(EpError::KernelFailed(
            "MIGraphX MatMul has no #output_0 device binding; use a compatible MIGraphX GPU target"
                .into(),
        ))
    }

    unsafe fn parameter_shape(&self, parameters: &Owned, name: &CStr) -> Result<NonNull<c_void>> {
        let mut shape = ptr::null();
        // SAFETY: Out pointer and name are valid, and the borrowed shape remains
        // alive through the parameter mapping's owner.
        check(
            unsafe {
                (self.program_parameter_shapes_get)(&mut shape, parameters.ptr(), name.as_ptr())
            },
            "program_parameter_shapes_get",
        )?;
        NonNull::new(shape.cast_mut()).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "MIGraphX returned a null shape for parameter {name:?}; check the compiled GPU program"
            ))
        })
    }

    unsafe fn validate_shape(
        &self,
        parameters: &Owned,
        name: &CStr,
        expected: [usize; 2],
    ) -> Result<()> {
        let mut lengths = ptr::null();
        let mut rank = 0;
        let mut standard = false;
        let mut dtype = 0;
        // SAFETY: The shape is borrowed from a live parameter map. MIGraphX fills
        // `lengths` with `rank` entries owned by that shape.
        unsafe {
            let shape = self.parameter_shape(parameters, name)?;
            check(
                (self.shape_lengths)(&mut lengths, &mut rank, shape.as_ptr()),
                "shape_lengths",
            )?;
            check(
                (self.shape_standard)(&mut standard, shape.as_ptr()),
                "shape_standard",
            )?;
            check((self.shape_type)(&mut dtype, shape.as_ptr()), "shape_type")?;
            const FLOAT_TYPE: c_int = 3;
            if standard
                && dtype == FLOAT_TYPE
                && rank == 2
                && !lengths.is_null()
                && std::slice::from_raw_parts(lengths, rank) == expected
            {
                return Ok(());
            }
        }
        Err(EpError::KernelFailed(format!(
            "MIGraphX MatMul parameter {name:?} is not contiguous FP32 with shape {expected:?}; check MIGraphX GPU direct binding support"
        )))
    }

    unsafe fn check_output(&self, results: &Owned, expected: Handle) -> Result<()> {
        let mut count = 0;
        let mut argument = ptr::null();
        let mut address = ptr::null_mut();
        // SAFETY: The result owner retains the borrowed argument during both queries.
        unsafe {
            check(
                (self.arguments_size)(&mut count, results.ptr()),
                "arguments_size",
            )?;
            if count == 1 {
                check(
                    (self.arguments_get)(&mut argument, results.ptr(), 0),
                    "arguments_get",
                )?;
                if !argument.is_null() {
                    check(
                        (self.argument_buffer)(&mut address, argument),
                        "argument_buffer",
                    )?;
                    if address.cast() == expected {
                        return Ok(());
                    }
                }
            }
        }
        Err(EpError::KernelFailed(
            "MIGraphX MatMul did not return the bound output buffer; check MIGraphX GPU direct binding support".into(),
        ))
    }
}
