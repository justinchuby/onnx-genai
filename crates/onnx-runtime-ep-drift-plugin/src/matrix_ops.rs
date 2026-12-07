use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile = unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void;

#[derive(Clone, Copy)]
pub(super) enum Kind {
    CDist,
    Inverse,
}

impl Kind {
    pub(super) fn of(node: &Node, opset: u64) -> Option<Self> {
        if node.domain != "com.microsoft" || opset != 1 {
            return None;
        }
        match node.op_type.as_str() {
            "CDist" => Some(Self::CDist),
            "Inverse" => Some(Self::Inverse),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::CDist => "CDist",
            Self::Inverse => "Inverse",
        }
    }

    fn error(self, reason: impl std::fmt::Display) -> EpError {
        EpError::KernelFailed(format!("ML Drift {}: {reason}", self.name()))
    }

    fn metric(self, node: &Node) -> Result<bool> {
        match self {
            Self::CDist => {
                if !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
                    || !matches!(node.outputs.as_slice(), [Some(_)])
                    || node.attributes.keys().any(|name| name != "metric")
                {
                    return Err(
                        self.error("requires two inputs, one output and only the metric attribute")
                    );
                }
                match node.attr("metric") {
                    None => Ok(false),
                    Some(metric) => match metric.as_str() {
                        Some("sqeuclidean") => Ok(false),
                        Some("euclidean") => Ok(true),
                        _ => Err(self.error("metric must be sqeuclidean or euclidean")),
                    },
                }
            }
            Self::Inverse => {
                if !matches!(node.inputs.as_slice(), [Some(_)])
                    || !matches!(node.outputs.as_slice(), [Some(_)])
                    || !node.attributes.is_empty()
                {
                    return Err(self.error("requires one input and one output, with no attributes"));
                }
                Ok(false)
            }
        }
    }

    pub(super) fn admit(self, node: &Node, shapes: &[Shape], types: &[DataType]) -> Result<()> {
        self.metric(node)?;
        let equal = |a: &onnx_runtime_ir::Dim, b: &onnx_runtime_ir::Dim| match (
            a.as_static(),
            b.as_static(),
        ) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        };
        match (self, shapes, types) {
            (Self::CDist, [a, b], [DataType::Float32, DataType::Float32]) if matches!((a.as_slice(), b.as_slice()), ([_, x], [_, y]) if equal(x, y)) => {
                Ok(())
            }
            (Self::Inverse, [x], [DataType::Float32]) if matches!(x.as_slice(), [.., m, n] if equal(m, n)) => {
                Ok(())
            }
            (Self::CDist, _, _) => {
                Err(self
                    .error("expected FP32 matrices [M,N] and [K,N] with matching feature width"))
            }
            (Self::Inverse, _, _) => {
                Err(self.error("expected FP32 input [...,N,N] with square trailing dimensions"))
            }
        }
    }

    pub(super) fn prepare(self, node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(MatrixKernel {
            kind: self,
            euclidean: self.metric(node)?,
            backend,
            compiled: Mutex::new(None),
        }))
    }
}

struct MatrixKernel {
    kind: Kind,
    euclidean: bool,
    backend: Arc<Backend>,
    compiled: Mutex<Option<([i32; 4], DeviceGraph)>>,
}

fn product(shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        Some(0)
    } else {
        shape
            .iter()
            .try_fold(1usize, |size, &dim| size.checked_mul(dim))
    }
}

impl Kernel for MatrixKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let fail = |reason| self.kind.error(reason);
        let [output] = outputs else {
            return Err(fail("expected a single output"));
        };
        for input in inputs {
            if input.is_absent()
                || input.dtype != DataType::Float32
                || !input.device.is_host_accessible()
                || !input.is_contiguous()
            {
                return Err(fail("expected dense host-visible FP32 inputs"));
            }
            input.validate()?;
        }
        if output.is_absent()
            || output.dtype != DataType::Float32
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
        {
            return Err(fail("expected a dense host-visible FP32 output"));
        }
        output.validate()?;
        let [first, second, width] = match (self.kind, inputs) {
            (Kind::CDist, [a, b]) => match (a.shape, b.shape) {
                ([m, n], [k, other]) if n == other && output.shape == [*m, *k] => [*m, *k, *n],
                _ => {
                    return Err(fail(
                        "A and B feature dimensions must match and output must have shape [M,K]",
                    ));
                }
            },
            (Kind::Inverse, [x]) => match x.shape {
                [prefix @ .., m, n] if m == n && output.shape == x.shape => [
                    product(prefix).ok_or_else(|| fail("batch count overflows"))?,
                    *n,
                    0,
                ],
                _ => {
                    return Err(fail(
                        "input must be square [...,N,N] and output must have the same shape",
                    ));
                }
            },
            _ => return Err(fail("wrong input count")),
        };
        if output.byte_size() == 0 {
            return Ok(());
        }
        let addressable =
            |shape: &[usize]| product(shape).is_some_and(|n| n <= (i32::MAX - 3) as usize);
        let fits = match self.kind {
            Kind::CDist => {
                addressable(&[first, width])
                    && addressable(&[second, width])
                    && addressable(&[first, second])
            }
            Kind::Inverse => addressable(&[first, second, second, 2]) && addressable(&[first, 4]),
        };
        if !fits {
            return Err(fail(
                "matrix geometry exceeds GPU addressing limits; reduce matrix size or batch",
            ));
        }
        let key = [
            first as i32,
            second as i32,
            width as i32,
            i32::from(self.euclidean),
        ];
        let compile = match self.kind {
            Kind::CDist => self.backend.compile_cdist,
            Kind::Inverse => self.backend.compile_inverse,
        };
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| fail("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if cached == &key => graph,
            _ => {
                // SAFETY: port sizes derived from validated matrices fit signed GPU indexing.
                let handle = unsafe { compile(key.as_ptr(), error.as_mut_ptr(), error.len()) };
                &compiled
                    .insert((
                        key,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic(self.kind.name(), &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let dummy = 0.0f32;
        let mut sources = [std::ptr::from_ref(&dummy).cast::<c_void>(); 2];
        if !matches!(self.kind, Kind::CDist) || width != 0 {
            for (source, input) in sources.iter_mut().zip(inputs) {
                let ptr = input.data_ptr::<f32>();
                if !ptr.is_aligned() {
                    return Err(fail("FP32 input storage is not aligned"));
                }
                *source = ptr.cast();
            }
        }
        let mut batch_status = Vec::<i32>::new();
        if matches!(self.kind, Kind::Inverse) {
            batch_status.try_reserve_exact(first).map_err(|e| {
                self.kind
                    .error(format_args!("cannot allocate inverse status: {e}"))
            })?;
            batch_status.resize(first, 0);
        }
        let destination = output.data_ptr_mut::<f32>();
        if !destination.is_aligned() {
            return Err(fail("FP32 output storage is not aligned"));
        }
        // SAFETY: all pointers span the corresponding ports and the device call is synchronous.
        let result = unsafe {
            (self.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                [destination.cast(), batch_status.as_mut_ptr().cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if result != 0 {
            return Err(diagnostic(self.kind.name(), &error));
        }
        if let Some((matrix, reason)) = batch_status
            .into_iter()
            .enumerate()
            .find(|&(_, status)| status != 0)
        {
            let reason = match reason {
                1 => "singular matrix",
                2 => "nonfinite input is unsupported",
                _ => "elimination exceeded finite FP32 range",
            };
            return Err(self
                .kind
                .error(format_args!("batch matrix {matrix}: {reason}")));
        }
        Ok(())
    }
}
