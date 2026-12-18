use super::*;

pub(super) fn is_expand(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "Expand"
        && opset >= 8
        && matches!(node.inputs(), [Some(_), Some(_)])
        && node.outputs().len() == 1
        && node.attributes.is_empty()
}

pub(super) fn is_tile(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "Tile"
        && opset >= 6
        && matches!(node.inputs(), [Some(_), Some(_)])
        && node.outputs().len() == 1
        && node.attributes.is_empty()
}

pub(super) fn supports(tile: bool, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    let ([input, parameter], [dtype, DataType::Int64]) = (shapes, dtypes) else {
        return false;
    };
    input.len() <= 5
        && (input.len() != 5 || input[0].as_static().is_none_or(|extent| extent == 1))
        && matches!(dtype, DataType::Float32 | DataType::Int64)
        && (cfg!(target_endian = "little") || *dtype == DataType::Float32)
        && parameter.len() == 1
        && parameter[0]
            .as_static()
            .is_none_or(|rank| rank <= 5 && (!tile || rank == input.len()))
}

pub(super) fn expand_bhwc(shape: &[usize]) -> Option<[i32; 4]> {
    match shape {
        [1, rest @ ..] if rest.len() == 4 => bhwc(rest),
        _ => bhwc(shape),
    }
}

pub(super) fn compile(
    backend: &Backend,
    input: &[usize],
    output: &[usize],
    dtype: DataType,
) -> Result<crate::drift::HostExecutable> {
    let wire = |shape: &[usize]| {
        let mut wire = shape.to_vec();
        if dtype == DataType::Int64 {
            if let Some(last) = wire.last_mut() {
                *last = last.checked_mul(2)?;
            } else {
                wire.push(2);
            }
        }
        expand_bhwc(&wire)
    };
    let invalid = || {
        EpError::KernelFailed(format!(
            "ML Drift cannot repeat {dtype:?} shape {input:?} as {output:?}"
        ))
    };
    let mut builder = region::builder::Builder::new(&backend.builder_api)?;
    let input = wire(input).ok_or_else(invalid)?;
    let output = wire(output).ok_or_else(invalid)?;
    let input = if dtype == DataType::Int64 {
        builder.word_input(input)?
    } else {
        builder.float_input(input)?
    };
    let result = builder.tile(input, output)?;
    builder.finish(&[result])
}

pub(super) enum Repeat {
    Expand,
    Tile(Box<dyn Kernel>),
}

pub(super) struct RepeatKernel {
    pub(super) repeat: Repeat,
    pub(super) backend: Arc<Backend>,
    pub(super) compiled: Mutex<Option<CompiledRepeat>>,
}

pub(super) struct CompiledRepeat {
    input: Vec<usize>,
    output: Vec<usize>,
    dtype: DataType,
    graph: DeviceGraph,
}

impl Kernel for RepeatKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let tile = matches!(self.repeat, Repeat::Tile(_));
        let operator = if tile { "Tile" } else { "Expand" };
        let ([input, target], [output]) = (inputs, &mut *outputs) else {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {operator} requires data, shape and output"
            )));
        };
        let dense = |view: &TensorView<'_>| {
            view.device.is_host_accessible() && view.is_contiguous() && !view.is_absent()
        };
        let &[rank] = target.shape else {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {operator} needs a rank-one shape parameter"
            )));
        };
        if !dense(input)
            || !dense(target)
            || target.dtype != DataType::Int64
            || rank > 5
            || !matches!(input.dtype, DataType::Float32 | DataType::Int64)
            || output.dtype != input.dtype
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {operator} needs valid dense host tensor bindings"
            )));
        }
        target.validate()?;
        let data = target.data_ptr::<i64>();
        let values = if rank == 0 {
            &[]
        } else if data.is_null() || !data.is_aligned() {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {operator} shape words are not aligned"
            )));
        } else {
            // SAFETY: the validated dense rank-one tensor contains rank INT64 values.
            unsafe { std::slice::from_raw_parts(data, rank) }
        };
        let target_shape = values
            .iter()
            .map(|&dim| {
                usize::try_from(dim).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "ML Drift {operator} parameter {dim} is out of range"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let expected = if tile {
            if rank != input.shape.len() {
                return Err(EpError::KernelFailed(
                    "ML Drift Tile repeat count must match input rank".into(),
                ));
            }
            input
                .shape
                .iter()
                .zip(&target_shape)
                .map(|(&extent, &repeat)| {
                    extent.checked_mul(repeat).ok_or_else(|| {
                        EpError::KernelFailed(format!(
                            "ML Drift Tile cannot repeat extent {extent} by {repeat}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            nxrt_ir::broadcast_shapes(input.shape, &target_shape)
                .map_err(|error| EpError::KernelFailed(format!("ML Drift Expand: {error}")))?
        };
        if output.shape != expected {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {operator} expects {expected:?}, got {:?}",
                output.shape
            )));
        }
        if expected.contains(&0) {
            return Ok(());
        }
        if input.dtype == DataType::Float32
            && output
                .checked_byte_size()
                .is_some_and(|bytes| bytes <= MAX_HOST_LAYOUT_BYTES)
        {
            return match &self.repeat {
                // SAFETY: The kernel caller supplies live backing for both
                // views, with readable input and writable output for this run.
                Repeat::Expand => unsafe {
                    nxrt_ep_api::tensor::host_broadcast::copy_expanded(input, output)
                },
                Repeat::Tile(host) => host.execute(inputs, outputs),
            };
        }
        input.validate()?;
        output.validate()?;
        let source = input.data_ptr::<u32>();
        let destination = output.data_ptr_mut::<u32>();
        if source.is_null()
            || !source.is_aligned()
            || destination.is_null()
            || !destination.is_aligned()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {operator} requires aligned word storage"
            )));
        }
        let mut cache = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(format!("ML Drift {operator} graph cache is poisoned"))
        })?;
        if cache.as_ref().is_none_or(|entry| {
            entry.dtype != input.dtype || entry.input != input.shape || entry.output != expected
        }) {
            *cache = Some(CompiledRepeat {
                dtype: input.dtype,
                input: input.shape.to_vec(),
                graph: DeviceGraph {
                    handle: compile(&self.backend, input.shape, &expected, input.dtype)?,
                    backend: Arc::clone(&self.backend),
                },
                output: expected,
            });
        }
        let entry = cache
            .as_ref()
            .expect("graph compiled for validated Repeat geometry");
        let mut error = [0; 1024];
        // SAFETY: the input and output spans match the compiled graph ports.
        let code = unsafe {
            entry
                .graph
                .handle
                .run(&[source.cast()], &[destination.cast()], &mut error)
        };
        if code != 0 {
            return Err(diagnostic(operator, &error));
        }
        Ok(())
    }
}
