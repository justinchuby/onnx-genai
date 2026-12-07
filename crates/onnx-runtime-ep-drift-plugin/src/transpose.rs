use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::Arc,
};

use onnx_runtime_ep_api::{Kernel, Result};
use onnx_runtime_ir::Node;

use super::{Backend, DriftKernel, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, *const i32, usize, i32, *mut c_char, usize) -> *mut c_void;

pub(super) struct FlatTranspose {
    input: Vec<usize>,
    output: Vec<usize>,
    extents: Vec<i32>,
    steps: Vec<i32>,
    elements: i32,
}

impl FlatTranspose {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "Transpose"
            || opset == 0
            || node.attributes.keys().any(|name| name != "perm")
            || !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return None;
        }
        let [input] = shapes else { return None };
        if input.len() <= 4 {
            return None;
        }
        super::checked_dims(input)?;
        let rank = input.len();
        let perm = match node.attr("perm") {
            Some(value) => value
                .as_ints()?
                .iter()
                .map(|&axis| usize::try_from(axis).ok())
                .collect::<Option<Vec<_>>>()?,
            None => (0..rank).rev().collect(),
        };
        if perm.len() != rank {
            return None;
        }
        let mut input_steps = vec![1; rank];
        for axis in (1..rank).rev() {
            input_steps[axis - 1] = input_steps[axis] * input[axis] as i32;
        }
        let elements = input_steps[0] * input[0] as i32;
        let mut seen = vec![false; rank];
        let mut output = Vec::with_capacity(rank);
        let mut extents = Vec::new();
        let mut steps = Vec::new();
        for axis in perm {
            let extent = *input.get(axis)?;
            if std::mem::replace(&mut seen[axis], true) {
                return None;
            }
            output.push(extent);
            if extent > 1 {
                extents.push(extent as i32);
                steps.push(input_steps[axis]);
            }
        }
        Some(Self {
            input: input.clone(),
            output,
            extents,
            steps,
            elements,
        })
    }

    pub(super) fn compile(self, backend: &Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let mut error = [0; 1024];
        // SAFETY: both descriptors hold the same number of validated positive axes.
        let handle = unsafe {
            (backend.compile_flat_transpose)(
                self.extents.as_ptr(),
                self.steps.as_ptr(),
                self.extents.len(),
                self.elements,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        Ok(Box::new(DriftKernel {
            handle: NonNull::new(handle)
                .ok_or_else(|| diagnostic("compile high-rank Transpose", &error))?,
            input_shapes: vec![self.input],
            output_shapes: vec![Some(self.output)],
            backend: Arc::clone(backend),
        }))
    }
}
