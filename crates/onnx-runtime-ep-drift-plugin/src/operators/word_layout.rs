use super::*;

#[derive(Clone, Copy)]
pub(super) enum WordLayout {
    Unsqueeze,
    Squeeze,
    SqueezeAll,
    Flatten { axis: i64 },
    Identity,
    Reshape { allow_zero: bool },
}

impl WordLayout {
    pub(super) fn for_node(node: &Node, opset: u64) -> Option<Self> {
        if !node.is_default_domain() || node.outputs.len() != 1 {
            return None;
        }
        if matches!(node.inputs.as_slice(), [Some(_)]) {
            return match node.op_type.as_str() {
                "Squeeze" if opset >= 1 && node.attributes.is_empty() => Some(Self::SqueezeAll),
                "Identity" if opset >= 1 && node.attributes.is_empty() => Some(Self::Identity),
                "Flatten" if opset >= 1 => {
                    let axis = match node.attr("axis") {
                        None if node.attributes.is_empty() => 1,
                        Some(axis) if node.attributes.len() == 1 => axis.as_int()?,
                        _ => return None,
                    };
                    Some(Self::Flatten { axis })
                }
                _ => None,
            };
        }
        if !matches!(node.inputs.as_slice(), [Some(_), Some(_)]) {
            return None;
        }
        match node.op_type.as_str() {
            "Unsqueeze" if opset >= 13 && node.attributes.is_empty() => Some(Self::Unsqueeze),
            "Squeeze" if opset >= 13 && node.attributes.is_empty() => Some(Self::Squeeze),
            "Reshape" if opset >= 5 && node.attributes.is_empty() => {
                Some(Self::Reshape { allow_zero: false })
            }
            "Reshape" if opset >= 14 && node.attributes.len() == 1 => {
                let allow_zero = match node.attr("allowzero")?.as_int()? {
                    0 => false,
                    1 => true,
                    _ => return None,
                };
                Some(Self::Reshape { allow_zero })
            }
            _ => None,
        }
    }

    pub(super) fn has_parameters(self) -> bool {
        matches!(self, Self::Unsqueeze | Self::Squeeze | Self::Reshape { .. })
    }

    pub(super) fn supports(self, shapes: &[Shape], dtypes: &[DataType]) -> bool {
        let data = match (self.has_parameters(), shapes, dtypes) {
            (false, [data], [DataType::Float32 | DataType::Int64 | DataType::Bool]) => data,
            (
                true,
                [data, params],
                [
                    DataType::Float32 | DataType::Int64 | DataType::Bool,
                    DataType::Int64,
                ],
            ) if params.len() == 1
                && (!matches!(self, Self::Unsqueeze) || params[0].as_static() != Some(0)) =>
            {
                data
            }
            _ => return false,
        };
        if let Self::Flatten { axis } = self {
            let Ok(rank) = i64::try_from(data.len()) else {
                return false;
            };
            if !(-rank..=rank).contains(&axis) {
                return false;
            }
        }
        data.iter()
            .filter_map(|dim| dim.as_static())
            .try_fold(1usize, usize::checked_mul)
            .is_some_and(|elements| {
                elements == 0
                    || dtypes[0] == DataType::Bool
                    || layout_words(elements, dtypes[0]).is_some()
            })
    }

    pub(super) fn word_count(self, shapes: &[Vec<usize>], dtype: DataType) -> Option<i32> {
        layout_words(self.elements(shapes)?, dtype)
    }

    pub(super) fn elements(self, shapes: &[Vec<usize>]) -> Option<usize> {
        let data = match (self.has_parameters(), shapes) {
            (false, [data]) => {
                self.output_shape(data, &[])?;
                data
            }
            (true, [data, params]) => {
                let [count] = params.as_slice() else {
                    return None;
                };
                if matches!(self, Self::Unsqueeze) {
                    if *count == 0 {
                        return None;
                    }
                    i64::try_from(data.len().checked_add(*count)?).ok()?;
                }
                data
            }
            _ => return None,
        };
        let elements = data.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
        layout_words(elements, DataType::Float32)?;
        Some(elements)
    }

    pub(super) fn output_shape(self, input: &[usize], params: &[i64]) -> Option<Vec<usize>> {
        match self {
            Self::Unsqueeze => {
                let rank = input.len() + params.len();
                let mut inserted = vec![false; rank];
                for &axis in params {
                    let axis = if axis < 0 { axis + rank as i64 } else { axis };
                    let slot = inserted.get_mut(usize::try_from(axis).ok()?)?;
                    if std::mem::replace(slot, true) {
                        return None;
                    }
                }
                let mut dims = input.iter().copied();
                inserted
                    .into_iter()
                    .map(|insert| if insert { Some(1) } else { dims.next() })
                    .collect()
            }
            Self::Identity => Some(input.to_vec()),
            Self::SqueezeAll => Some(
                input
                    .iter()
                    .copied()
                    .filter(|&extent| extent != 1)
                    .collect(),
            ),
            Self::Flatten { axis } => {
                let rank = i64::try_from(input.len()).ok()?;
                let axis = if axis < 0 {
                    axis.checked_add(rank)?
                } else {
                    axis
                };
                let (before, after) = input.split_at_checked(usize::try_from(axis).ok()?)?;
                let count =
                    |extents: &[usize]| extents.iter().try_fold(1usize, |n, &x| n.checked_mul(x));
                Some(vec![count(before)?, count(after)?])
            }
            Self::Squeeze => {
                let axes = onnx_runtime_ir::squeeze::normalize_axes(params, input.len()).ok()?;
                for &axis in &axes {
                    onnx_runtime_ir::squeeze::validate_extent(axis, Some(input[axis] as i128))
                        .ok()?;
                }
                Some(
                    input
                        .iter()
                        .enumerate()
                        .filter_map(|(axis, &extent)| (!axes.contains(&axis)).then_some(extent))
                        .collect(),
                )
            }
            Self::Reshape { allow_zero } => {
                let elements = onnx_runtime_ir::checked_numel(input)?;
                let mut inferred = None;
                let mut output = Vec::with_capacity(params.len());
                for (axis, &dim) in params.iter().enumerate() {
                    let resolved = match dim {
                        -1 if inferred.is_none() => {
                            inferred = Some(axis);
                            1
                        }
                        0 if !allow_zero => *input.get(axis)?,
                        _ => usize::try_from(dim).ok()?,
                    };
                    output.push(resolved);
                }
                let known = output.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
                if let Some(axis) = inferred {
                    output[axis] = elements.checked_div(known)?;
                }
                (onnx_runtime_ir::checked_numel(&output)? == elements).then_some(output)
            }
        }
    }
}

pub(super) fn layout_words(elements: usize, dtype: DataType) -> Option<i32> {
    let words = match dtype {
        DataType::Float32 => elements,
        DataType::Int64 => elements.checked_mul(2)?,
        _ => return None,
    };
    (words > 0 && words <= (i32::MAX - 3) as usize).then_some(words as i32)
}

pub(super) struct WordLayoutKernel {
    pub(super) backend: Arc<Backend>,
    pub(super) compiled: Mutex<Option<(i32, DeviceGraph)>>,
    pub(super) layout: WordLayout,
}

fn layout_input_valid(input: &TensorView<'_>) -> bool {
    input.device.device_type.is_host_accessible() && input.is_contiguous() && !input.is_absent()
}

impl WordLayoutKernel {
    fn operands<'a>(&self, inputs: &[TensorView<'a>]) -> Result<(TensorView<'a>, &'a [i64])> {
        let arity_error = || {
            EpError::KernelFailed(
                "ML Drift layout copy input count does not match the compiled operator".into(),
            )
        };
        let (data, values) = match (self.layout.has_parameters(), inputs) {
            (false, [data]) => (data, &[][..]),
            (true, [data, params]) => {
                let &[count] = params.shape else {
                    return Err(EpError::KernelFailed(
                        "ML Drift layout requires a rank-one INT64 parameter tensor".into(),
                    ));
                };
                params.validate()?;
                let pointer = params.data_ptr::<i64>();
                if !layout_input_valid(params)
                    || params.dtype != DataType::Int64
                    || (count > 0 && (pointer.is_null() || !pointer.is_aligned()))
                {
                    return Err(EpError::KernelFailed(format!(
                        "ML Drift layout copy requires a dense host INT64 parameter vector of length {count}"
                    )));
                }
                let values = if count == 0 {
                    &[]
                } else {
                    // SAFETY: the contiguous parameter tensor has the validated INT64 length.
                    unsafe { std::slice::from_raw_parts(pointer, count) }
                };
                (data, values)
            }
            _ => return Err(arity_error()),
        };
        Ok((*data, values))
    }
}

impl Kernel for WordLayoutKernel {
    fn forwarded_input(
        &self,
        inputs: &[TensorView<'_>],
        output_shape: &[usize],
    ) -> Option<(usize, usize)> {
        let (data, params) = self.operands(inputs).ok()?;
        if !layout_input_valid(&data)
            || !matches!(
                data.dtype,
                DataType::Float32 | DataType::Int64 | DataType::Bool
            )
            || data.validate().is_err()
            || self.layout.output_shape(data.shape, params)? != output_shape
        {
            return None;
        }
        Some((0, 0))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift layout requires one output".into(),
            ));
        };
        let (data, values) = self.operands(inputs)?;
        if !layout_input_valid(&data)
            || output.dtype != data.dtype
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(
                "ML Drift layout copy requires dense host tensors".into(),
            ));
        }
        let expected = self
            .layout
            .output_shape(data.shape, values)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "ML Drift layout copy parameters describe an invalid output shape".into(),
                )
            })?;
        if output.shape != expected {
            return Err(EpError::KernelFailed(format!(
                "ML Drift layout copy output shape {:?} differs from {expected:?}",
                output.shape
            )));
        }
        data.validate()?;
        output.validate()?;
        let elements = onnx_runtime_ir::checked_numel(data.shape)
            .filter(|_| {
                matches!(
                    data.dtype,
                    DataType::Float32 | DataType::Int64 | DataType::Bool
                )
            })
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift layout copy cannot represent {:?} {:?}",
                    data.dtype, data.shape
                ))
            })?;
        if elements == 0 {
            return Ok(());
        }
        if data.dtype == DataType::Bool {
            let source = data.data_ptr::<u8>();
            let destination = output.data_ptr_mut::<u8>();
            if source.is_null() || destination.is_null() {
                return Err(EpError::KernelFailed(
                    "ML Drift BOOL layout needs live buffers".into(),
                ));
            }
            // SAFETY: validation proved the two dense byte spans and equal element counts.
            unsafe { std::ptr::copy(source, destination, elements) };
            return Ok(());
        }
        let words = layout_words(elements, data.dtype).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift layout copy shape {:?} exceeds the backend word limit",
                data.shape
            ))
        })?;
        let source = data.data_ptr::<u32>();
        let destination = output.data_ptr_mut::<u32>();
        if source.is_null()
            || !source.is_aligned()
            || destination.is_null()
            || !destination.is_aligned()
        {
            return Err(EpError::KernelFailed(
                "ML Drift layout copy requires aligned nonempty buffers".into(),
            ));
        }
        // Both ends of a layout-only copy are host-accessible. For a short
        // span, copying the preserved words avoids a synchronous GPU round trip.
        if words as usize <= MAX_HOST_LAYOUT_BYTES / size_of::<u32>() {
            // SAFETY: validation and the shape check above establish each
            // dense span. Copy permits aliased source/output views.
            unsafe { std::ptr::copy(source, destination, words as usize) };
            return Ok(());
        }
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift layout graph lock was poisoned".into()))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((count, graph)) if *count == words => graph,
            _ => {
                let handle = region::builder::copy_words(&self.backend.builder_api, words)?;
                &cache
                    .insert((
                        words,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: these layouts preserve the number and physical order of all
        // words. The backend copies exactly the compiled number of words.
        let status = unsafe {
            graph.handle.run(
                &[source.cast::<c_void>()],
                &[destination.cast::<c_void>()],
                &mut error,
            )
        };
        if status != 0 {
            return Err(diagnostic("execute layout copy", &error));
        }
        Ok(())
    }
}
