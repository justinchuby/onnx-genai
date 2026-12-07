use std::{
    collections::BTreeMap,
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::{Backend, DeviceGraph, diagnostic, label_encoder};

pub(super) type Compile =
    unsafe extern "C" fn(i32, i32, i32, i32, *const i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "ai.onnx.ml" && node.op_type == "OneHotEncoder" && opset >= 1
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift OneHotEncoder: {reason}"))
}

fn categories(node: &Node) -> Result<&[i64]> {
    if !matches!(node.inputs.as_slice(), [Some(_)]) || !matches!(node.outputs.as_slice(), [Some(_)])
    {
        return Err(failure("expected one input and one output"));
    }
    if let Some(name) = node
        .attributes
        .keys()
        .find(|name| !matches!(name.as_str(), "cats_int64s" | "zeros"))
    {
        return Err(failure(format_args!(
            "unsupported attribute {name}; expected cats_int64s"
        )));
    }
    if !matches!(node.attr("zeros"), None | Some(Attribute::Int(1))) {
        return Err(failure(
            "requires zeros=1 so unknown categories encode as all zeros",
        ));
    }
    let Some(Attribute::Ints(values)) = node.attr("cats_int64s") else {
        return Err(failure("cats_int64s must be an integer list"));
    };
    if values.is_empty() || values.len() >= (i32::MAX / 4) as usize {
        return Err(failure(
            "cats_int64s must have a nonempty GPU-indexable length",
        ));
    }
    Ok(values)
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Int32 => Some(1),
        DataType::Int64 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) fn admit(node: &Node, dtypes: &[DataType]) -> Result<()> {
    categories(node)?;
    if !matches!(dtypes, [dtype] if storage(*dtype).is_some()) {
        return Err(failure(format_args!(
            "requires FP32, INT32, or little-endian INT64 input, got {dtypes:?}"
        )));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let values = categories(node)?;
    // Sort by unsigned word pair for the shared shader binary search. If a
    // category occurs twice, its last position selects the original column.
    let mut dictionary = BTreeMap::new();
    for (index, &category) in values.iter().enumerate() {
        dictionary.insert(category as u64, index as i32);
    }
    let mut rows: Vec<_> = dictionary
        .into_iter()
        .map(|(key, index)| {
            let [low, high] = label_encoder::words(key);
            [low, high, index, 0]
        })
        .collect();
    rows.push([0, 0, -1, 0]);
    Ok(Box::new(OneHotEncoder {
        categories: values.len(),
        rows,
        backend,
        cached: Mutex::new(None),
    }))
}

struct OneHotEncoder {
    categories: usize,
    rows: Vec<[i32; 4]>,
    backend: Arc<Backend>,
    cached: Mutex<Option<((i32, i32), DeviceGraph)>>,
}

impl Kernel for OneHotEncoder {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(failure("bind one input and one output"));
        };
        let storage = storage(input.dtype).ok_or_else(|| failure("input must be numeric"))?;
        if input.is_absent()
            || output.is_absent()
            || output.dtype != DataType::Float32
            || output.shape.split_last() != Some((&self.categories, input.shape))
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "bind dense host tensors with FP32 output shaped as input plus category count",
            ));
        }
        let elements = input.validate()?;
        output.validate()?;
        if elements == 0 {
            return Ok(());
        }
        let packed_categories = self.categories.div_ceil(4) * 4;
        let elements = i32::try_from(elements)
            .ok()
            .filter(|&count| count as usize <= i32::MAX as usize / packed_categories)
            .ok_or_else(|| failure("output element count exceeds GPU indexing range"))?;
        let source = input.data_ptr::<u32>();
        let destination = output.data_ptr_mut::<f32>();
        if !source.is_aligned() || !destination.is_aligned() {
            return Err(failure("input and output addresses must be word-aligned"));
        }
        let signature = (elements, storage);
        let mut error = [0; 1024];
        let mut cached = self
            .cached
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        if cached.as_ref().is_none_or(|(key, _)| *key != signature) {
            // SAFETY: validated extents and the live array of four-word rows
            // match the C compiler contract. The native graph copies the rows.
            let handle = unsafe {
                (self.backend.compile_one_hot_encoder)(
                    elements,
                    storage,
                    self.categories as i32,
                    self.rows.len() as i32,
                    self.rows.as_ptr().cast(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            let handle =
                NonNull::new(handle).ok_or_else(|| diagnostic("compile OneHotEncoder", &error))?;
            *cached = Some((
                signature,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cached
            .as_ref()
            .ok_or_else(|| failure("compiled GPU graph is missing"))?;
        // SAFETY: validated dense host bindings span exactly the compiled port sizes.
        let code = unsafe {
            (self.backend.run)(
                graph.handle.as_ptr(),
                [source.cast()].as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if code != 0 {
            return Err(diagnostic("execute OneHotEncoder", &error));
        }
        Ok(())
    }
}
