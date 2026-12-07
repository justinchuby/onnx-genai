use std::{
    collections::BTreeMap,
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(i32, i32, i32, i32, i32, *const i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "ai.onnx.ml" && node.op_type == "LabelEncoder" && opset >= 2
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift LabelEncoder: {reason}"))
}

struct Table {
    key_type: DataType,
    value_type: DataType,
    canonical_float: bool,
    rows: Vec<[i32; 4]>,
}

fn numbers(node: &Node, floats: &str, integers: &str) -> Result<(DataType, Vec<u64>)> {
    match (node.attr(floats), node.attr(integers)) {
        (Some(Attribute::Floats(values)), None) => Ok((
            DataType::Float32,
            values
                .iter()
                .map(|value| u64::from(value.to_bits()))
                .collect(),
        )),
        (None, Some(Attribute::Ints(values))) if cfg!(target_endian = "little") => Ok((
            DataType::Int64,
            values.iter().map(|&value| value as u64).collect(),
        )),
        _ => Err(failure(format_args!(
            "expected either {floats} or {integers}"
        ))),
    }
}

fn canonical_key(key: u64) -> u64 {
    let magnitude = key & 0x7fff_ffff;
    match magnitude {
        0 => 0,
        0x7f80_0001.. => 0x7fc0_0000,
        _ => key,
    }
}

pub(super) fn words(value: u64) -> [i32; 2] {
    [value as i32, (value >> 32) as i32]
}

impl Table {
    fn parse(node: &Node, opset: u64) -> Result<Self> {
        if !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return Err(failure("expected one input and one output"));
        }
        let (key_type, keys) = numbers(node, "keys_floats", "keys_int64s")?;
        let (value_type, values) = numbers(node, "values_floats", "values_int64s")?;
        if keys.len() != values.len() || keys.len() >= (i32::MAX / 4) as usize {
            return Err(failure(
                "key and value tables must have the same representable length",
            ));
        }
        let (default_key, default) = if value_type == DataType::Float32 {
            let value = match node.attr("default_float") {
                None => -0.0f32,
                Some(Attribute::Float(value)) => *value,
                _ => return Err(failure("default_float must be FLOAT")),
            };
            ("default_float", u64::from(value.to_bits()))
        } else {
            let value = match node.attr("default_int64") {
                None => -1,
                Some(Attribute::Int(value)) => *value,
                _ => return Err(failure("default_int64 must be INT64")),
            };
            ("default_int64", value as u64)
        };
        let allowed = [
            "keys_floats",
            "keys_int64s",
            "values_floats",
            "values_int64s",
            default_key,
        ];
        if let Some(name) = node
            .attributes
            .keys()
            .find(|name| !allowed.contains(&name.as_str()))
        {
            return Err(failure(format_args!("unsupported attribute {name}")));
        }
        let canonical_float = opset >= 4 && key_type == DataType::Float32;
        let mut table = BTreeMap::new();
        for (key, value) in keys.into_iter().zip(values) {
            let key = if canonical_float {
                canonical_key(key)
            } else {
                key
            };
            table.insert(key, value);
        }
        let mut rows: Vec<_> = table
            .into_iter()
            .map(|(key, value)| {
                let [key_low, key_high] = words(key);
                let [value_low, value_high] = words(value);
                [key_low, key_high, value_low, value_high]
            })
            .collect();
        let [low, high] = words(default);
        rows.push([0, 0, low, high]);
        Ok(Self {
            key_type,
            value_type,
            canonical_float,
            rows,
        })
    }
}

pub(super) fn admit(node: &Node, opset: u64, dtypes: &[DataType]) -> Result<()> {
    let table = Table::parse(node, opset)?;
    if dtypes != [table.key_type] {
        return Err(failure(format_args!(
            "keys require {:?} input, got {dtypes:?}",
            table.key_type
        )));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(LabelEncoder {
        table: Table::parse(node, opset)?,
        backend,
        cached: Mutex::new(None),
    }))
}

struct LabelEncoder {
    table: Table,
    backend: Arc<Backend>,
    cached: Mutex<Option<(i32, DeviceGraph)>>,
}

impl Kernel for LabelEncoder {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(failure("bind one input and one output"));
        };
        if input.is_absent()
            || output.is_absent()
            || input.dtype != self.table.key_type
            || output.dtype != self.table.value_type
            || input.shape != output.shape
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "bind dense host tensors matching the dictionary types and input shape",
            ));
        }
        let elements = input.validate()?;
        output.validate()?;
        if elements == 0 {
            return Ok(());
        }
        let elements = i32::try_from(elements)
            .ok()
            .filter(|&count| count <= i32::MAX / 4)
            .ok_or_else(|| failure("input element count exceeds the GPU indexing range"))?;
        let key_words = (self.table.key_type.storage_bytes(1) / 4) as i32;
        let value_words = (self.table.value_type.storage_bytes(1) / 4) as i32;
        let mut error = [0; 1024];
        let mut cached = self
            .cached
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        if cached.as_ref().is_none_or(|(count, _)| *count != elements) {
            // SAFETY: the native compiler copies the fixed-width dictionary rows.
            let handle = unsafe {
                (self.backend.compile_label_encoder)(
                    elements,
                    key_words,
                    value_words,
                    self.table.rows.len() as i32,
                    i32::from(self.table.canonical_float),
                    self.table.rows.as_ptr().cast(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            let handle =
                NonNull::new(handle).ok_or_else(|| diagnostic("compile LabelEncoder", &error))?;
            *cached = Some((
                elements,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cached
            .as_ref()
            .ok_or_else(|| failure("compiled GPU graph is missing"))?;
        let source = input.data_ptr::<u32>();
        let destination = output.data_ptr_mut::<u32>();
        if !source.is_aligned() || !destination.is_aligned() {
            return Err(failure("input and output addresses must be word-aligned"));
        }
        // SAFETY: the validated contiguous bindings span exactly the compiled port sizes.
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
            return Err(diagnostic("execute LabelEncoder", &error));
        }
        Ok(())
    }
}
