use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    space_depth::{Direction, Order, SpaceDepth},
};

use super::{Backend, DeviceGraph, diagnostic, word_buffer::with_word_buffers};

pub(super) type Compile = unsafe extern "C" fn(
    *const i32,
    *const i32,
    usize,
    i32,
    i32,
    *mut c_char,
    usize,
) -> *mut c_void;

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
        let output = perm
            .iter()
            .map(|&axis| input.get(axis).copied())
            .collect::<Option<Vec<_>>>()?;
        Self::permutation(input, output, input, &perm)
    }

    pub(super) fn space_depth(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let [shape] = shapes else { return None };
        let &[n, c, h, w] = shape.as_slice() else {
            return None;
        };
        if !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node
                .attributes
                .keys()
                .any(|key| !matches!(key.as_str(), "blocksize" | "mode"))
        {
            return None;
        }
        let spec = SpaceDepth::parse(node, opset).ok()?;
        let block = usize::try_from(spec.blocksize()).ok()?;
        let output = spec.output_shape(shape).ok()?;
        let (expanded, perm) = match (spec.direction, spec.order) {
            (Direction::SpaceToDepth, Order::Dcr) => (
                [n, c, output[2], block, output[3], block],
                [0, 3, 5, 1, 2, 4],
            ),
            (Direction::SpaceToDepth, Order::Crd) => (
                [n, c, output[2], block, output[3], block],
                [0, 1, 3, 5, 2, 4],
            ),
            (Direction::DepthToSpace, Order::Dcr) => {
                ([n, block, block, output[1], h, w], [0, 3, 4, 1, 5, 2])
            }
            (Direction::DepthToSpace, Order::Crd) => {
                ([n, output[1], block, block, h, w], [0, 1, 4, 2, 5, 3])
            }
        };
        Self::permutation(shape, output.to_vec(), &expanded, &perm)
    }

    fn permutation(
        input: &[usize],
        output: Vec<usize>,
        expanded: &[usize],
        perm: &[usize],
    ) -> Option<Self> {
        let mut seen = vec![false; expanded.len()];
        for &axis in perm {
            if std::mem::replace(seen.get_mut(axis)?, true) {
                return None;
            }
        }
        if expanded.contains(&0) {
            return Some(Self {
                input: input.to_vec(),
                output,
                extents: Vec::new(),
                steps: Vec::new(),
                elements: 0,
            });
        }
        let expanded = super::checked_dims(expanded)?;
        let rank = expanded.len();
        let mut input_steps = vec![1; rank];
        for axis in (1..rank).rev() {
            input_steps[axis - 1] = input_steps[axis] * expanded[axis];
        }
        let elements = expanded.first().map_or(1, |extent| input_steps[0] * extent);
        let mut extents = Vec::new();
        let mut steps = Vec::new();
        for &axis in perm {
            let extent = *expanded.get(axis)?;
            if extent > 1 {
                extents.push(extent);
                steps.push(input_steps[axis]);
            }
        }
        Some(Self {
            input: input.to_vec(),
            output,
            extents,
            steps,
            elements,
        })
    }

    fn storage_bytes(&self, dtype: DataType) -> Option<usize> {
        if matches!(dtype, DataType::Complex64 | DataType::Complex128) {
            return None;
        }
        let width = SpaceDepth::element_bytes(dtype).ok()?;
        let bytes = (self.elements as usize).checked_mul(width)?;
        (bytes.div_ceil(4) <= (i32::MAX - 3) as usize).then_some(bytes)
    }

    pub(super) fn admits(&self, dtypes: &[DataType]) -> bool {
        let [dtype] = dtypes else { return false };
        self.storage_bytes(*dtype).is_some()
    }

    pub(super) fn prepare(
        self,
        backend: Arc<Backend>,
        host: Option<Box<dyn Kernel>>,
    ) -> Box<dyn Kernel> {
        Box::new(WordPermutation {
            spec: self,
            backend,
            host,
            graph: Mutex::new(None),
        })
    }

    fn compile_handle(&self, backend: &Backend, width: i32) -> Result<NonNull<c_void>> {
        let mut error = [0; 1024];
        // SAFETY: both descriptors hold the same number of positive axes, with checked strides.
        let handle = unsafe {
            (backend.compile_word_permutation)(
                self.extents.as_ptr(),
                self.steps.as_ptr(),
                self.extents.len(),
                self.elements,
                width,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        NonNull::new(handle).ok_or_else(|| diagnostic("compile GPU permutation", &error))
    }
}

struct WordPermutation {
    spec: FlatTranspose,
    backend: Arc<Backend>,
    host: Option<Box<dyn Kernel>>,
    graph: Mutex<Option<(i32, DeviceGraph)>>,
}

impl Kernel for WordPermutation {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift word permutation requires one input and output".into(),
            ));
        };
        let bytes = self.spec.storage_bytes(input.dtype).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift word permutation cannot move {:?} with shape {:?}",
                input.dtype, input.shape
            ))
        })?;
        if input.is_absent()
            || output.is_absent()
            || input.shape != self.spec.input
            || output.shape != self.spec.output
            || output.dtype != input.dtype
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift word permutation needs dense host-accessible tensors of one dtype and shapes {:?} to {:?}",
                self.spec.input, self.spec.output
            )));
        }
        input.validate()?;
        output.validate()?;
        if bytes == 0 {
            return Ok(());
        }
        if bytes <= super::MAX_HOST_LAYOUT_BYTES
            && let Some(host) = &self.host
        {
            return host.execute(inputs, std::slice::from_mut(output));
        }
        let width = input.dtype.byte_size() as i32;
        let mut cache = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift word permutation graph cache was poisoned".into())
        })?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == width => graph,
            _ => {
                &cache
                    .insert((
                        width,
                        DeviceGraph {
                            handle: self.spec.compile_handle(&self.backend, width)?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let mut error = [0; 1024];
        // SAFETY: validated shapes and widths give disjoint dense input/output buffers
        // spanning the same logical byte count. The backend run is synchronous.
        unsafe {
            let source = std::slice::from_raw_parts(input.data_ptr::<u8>(), bytes);
            with_word_buffers(source, output.data_ptr_mut::<u8>(), bytes, |src, dst| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [src.cast()].as_ptr(),
                    [dst.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status == 0 {
                    Ok(())
                } else {
                    Err(diagnostic(
                        "execute GPU word permutation permutation",
                        &error,
                    ))
                }
            })
        }
    }
}
