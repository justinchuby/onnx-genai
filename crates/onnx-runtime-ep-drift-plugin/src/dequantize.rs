use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::Arc,
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, squeeze::normalize_axes};

use super::{Backend, DeviceGraph, bhwc, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, *const i32, i32, i32, i32, *mut c_char, usize) -> *mut c_void;

pub(super) struct Dequantize {
    opset: u64,
    data: Vec<usize>,
    scale: Vec<usize>,
    scale_wire: [i32; 4],
    axis: i32,
    block: i32,
    zero: bool,
}

impl Dequantize {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "DequantizeLinear" || !node.is_default_domain() || opset < 10 {
            return None;
        }
        let zero = match node.inputs.as_slice() {
            [Some(_), Some(_)] | [Some(_), Some(_), None] => false,
            [Some(_), Some(_), Some(_)] => true,
            _ => return None,
        };
        if !matches!(node.outputs.as_slice(), [Some(_)]) {
            return None;
        }
        let [data, scale, tail @ ..] = shapes else {
            return None;
        };
        bhwc(data)?;
        if (zero && !matches!(tail, [shape] if shape == scale)) || (!zero && tail.len() > 1) {
            return None;
        }
        onnx_runtime_ir::int16_quantization::validate_revision(node, opset, Some(scale.len()))
            .ok()?;
        let mut axis = 1;
        let mut block = 0;
        for (name, value) in &node.attributes {
            let value = value.as_int()?;
            match name.as_str() {
                "axis" => axis = value,
                "block_size" => block = i32::try_from(value).ok().filter(|&n| n >= 0)?,
                "output_dtype" if matches!(value, 0 | 1) => {}
                _ => return None,
            }
        }
        let (scale_wire, axis_wire, block) = if scale.is_empty() && block == 0 {
            ([1; 4], 0, 1)
        } else {
            let axis = normalize_axes(&[axis], data.len()).ok()?[0];
            let axis_wire = 4 - data.len() + axis;
            if block == 0 {
                if scale != &[data[axis]] {
                    return None;
                }
                let mut wire = [1; 4];
                wire[axis_wire] = i32::try_from(data[axis]).ok()?;
                (wire, axis_wire as i32, 1)
            } else {
                let mut expected = data.clone();
                expected[axis] = expected[axis].div_ceil(block as usize);
                if scale != &expected {
                    return None;
                }
                (bhwc(scale)?, axis_wire as i32, block)
            }
        };
        Some(Self {
            opset,
            data: data.clone(),
            scale: scale.clone(),
            scale_wire,
            axis: axis_wire,
            block,
            zero,
        })
    }

    fn code_dtype(&self, dtype: DataType) -> bool {
        match dtype {
            DataType::Int8 | DataType::Uint8 | DataType::Int32 => true,
            DataType::Int16 | DataType::Uint16 | DataType::Int4 | DataType::Uint4 => {
                self.opset >= 21
            }
            _ => false,
        }
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        match dtypes {
            [code, DataType::Float32] | [code, DataType::Float32, DataType::Undefined]
                if !self.zero =>
            {
                self.code_dtype(*code)
            }
            [code, DataType::Float32, zero] if self.zero => {
                *code == *zero && self.code_dtype(*code)
            }
            _ => false,
        }
    }

    pub(super) fn compile(self, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let input = bhwc(&self.data).ok_or_else(|| {
            EpError::KernelFailed(
                "ML Drift DequantizeLinear input dimensions exceed backend capacity".into(),
            )
        })?;
        let mut error = [0; 1024];
        // SAFETY: both shape arrays have four entries and remain live during compilation.
        let handle = unsafe {
            (backend.compile_dequantize)(
                input.as_ptr(),
                self.scale_wire.as_ptr(),
                self.axis,
                self.block,
                i32::from(self.zero),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        Ok(Box::new(DequantizeKernel {
            spec: self,
            graph: DeviceGraph {
                handle: NonNull::new(handle)
                    .ok_or_else(|| diagnostic("compile DequantizeLinear", &error))?,
                backend,
            },
        }))
    }
}

struct DequantizeKernel {
    spec: Dequantize,
    graph: DeviceGraph,
}

fn code_lanes(view: &TensorView, count: usize) -> Option<Vec<i32>> {
    let source = view.data_ptr::<u8>();
    if source.is_null() {
        return None;
    }
    // SAFETY: the caller validates a dense, host-accessible tensor with count elements.
    Some(unsafe {
        match view.dtype {
            DataType::Int8 => (0..count)
                .map(|i| i32::from(source.cast::<i8>().add(i).read()))
                .collect(),
            DataType::Uint8 => (0..count)
                .map(|i| i32::from(source.add(i).read()))
                .collect(),
            DataType::Int16 => (0..count)
                .map(|i| i32::from(source.cast::<i16>().add(i).read_unaligned()))
                .collect(),
            DataType::Uint16 => (0..count)
                .map(|i| i32::from(source.cast::<u16>().add(i).read_unaligned()))
                .collect(),
            DataType::Int32 => (0..count)
                .map(|i| source.cast::<i32>().add(i).read_unaligned())
                .collect(),
            DataType::Int4 | DataType::Uint4 => (0..count)
                .map(|i| {
                    let value = (source.add(i / 2).read() >> ((i % 2) * 4)) & 15;
                    if view.dtype == DataType::Int4 {
                        i32::from((value << 4) as i8 >> 4)
                    } else {
                        i32::from(value)
                    }
                })
                .collect(),
            _ => return None,
        }
    })
}

impl Kernel for DequantizeKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed("ML Drift DequantizeLinear requires dense host integer codes, FP32 scales and matching zero-point and output tensors".into())
        };
        let ([data, scale, tail @ ..], [output]) = (inputs, outputs) else {
            return Err(invalid());
        };
        let dense = |view: &TensorView| {
            view.device.is_host_accessible() && view.is_contiguous() && !view.is_absent()
        };
        let scale_ptr = scale.data_ptr::<f32>();
        let output_ptr = output.data_ptr_mut::<f32>();
        if !self.spec.code_dtype(data.dtype)
            || scale.dtype != DataType::Float32
            || output.dtype != DataType::Float32
            || data.shape != self.spec.data
            || scale.shape != self.spec.scale
            || output.shape != self.spec.data
            || !dense(data)
            || !dense(scale)
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
            || scale_ptr.is_null()
            || !scale_ptr.is_aligned()
            || output_ptr.is_null()
            || !output_ptr.is_aligned()
        {
            return Err(invalid());
        }
        let scale_len = scale.shape.iter().product();
        // SAFETY: the validated dense scale view has scale_len FP32 elements.
        let scales = unsafe { std::slice::from_raw_parts(scale_ptr, scale_len) };
        if scales
            .iter()
            .any(|&value| !value.is_finite() || value <= 0.)
        {
            return Err(EpError::KernelFailed(
                "ML Drift DequantizeLinear scales must be positive and finite".into(),
            ));
        }
        let zero = match tail {
            [zero]
                if self.spec.zero
                    && dense(zero)
                    && zero.shape == scale.shape
                    && zero.dtype == data.dtype =>
            {
                Some(code_lanes(zero, scale_len).ok_or_else(invalid)?)
            }
            [] if !self.spec.zero => None,
            [zero] if !self.spec.zero && zero.is_absent() => None,
            _ => return Err(invalid()),
        };
        if data.dtype == DataType::Int32
            && zero
                .as_ref()
                .is_some_and(|lanes| lanes.iter().any(|&value| value != 0))
        {
            return Err(EpError::KernelFailed(
                "ML Drift DequantizeLinear INT32 zero point must contain only zeros".into(),
            ));
        }
        let codes = code_lanes(data, data.shape.iter().product()).ok_or_else(invalid)?;
        let mut source = vec![codes.as_ptr().cast(), scale_ptr.cast()];
        if let Some(zero) = &zero {
            source.push(zero.as_ptr().cast());
        }
        let mut error = [0; 1024];
        // SAFETY: the pointers refer to validated live buffers matching the compiled wire ports.
        let status = unsafe {
            (self.graph.backend.run)(
                self.graph.handle.as_ptr(),
                source.as_ptr(),
                [output_ptr.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute DequantizeLinear", &error));
        }
        Ok(())
    }
}
