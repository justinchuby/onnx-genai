use super::*;

#[derive(Clone, Copy)]
pub(super) struct Trilu {
    pub(super) upper: bool,
    pub(super) has_diagonal: bool,
}

impl Trilu {
    pub(super) fn for_node(node: &Node, opset: u64) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "Trilu"
            || opset < 14
            || node.outputs.len() != 1
        {
            return None;
        }
        let has_diagonal = match node.inputs.as_slice() {
            [Some(_)] | [Some(_), None] => false,
            [Some(_), Some(_)] => true,
            _ => return None,
        };
        let upper = match node.attributes.len() {
            0 => true,
            1 => match node.attr("upper")?.as_int()? {
                0 => false,
                1 => true,
                _ => return None,
            },
            _ => return None,
        };
        Some(Self {
            upper,
            has_diagonal,
        })
    }

    pub(super) fn accepts_dtypes(self, dtypes: &[DataType]) -> bool {
        matches!(
            (self.has_diagonal, dtypes),
            (true, [_, DataType::Int64]) | (false, [_] | [_, _])
        )
    }

    pub(super) fn storage_bytes(
        self,
        [matrices, rows, columns]: [i32; 3],
        dtype: DataType,
    ) -> Option<usize> {
        let width = dtype.byte_size();
        // E8M0 has no zero encoding for masked elements.
        if matrices < 0
            || rows < 0
            || columns < 0
            || !matches!(width, 1 | 2 | 4 | 8 | 16)
            || dtype == DataType::Float8E8M0
            || (width != 4 && !cfg!(target_endian = "little"))
        {
            return None;
        }
        let bytes = (matrices as usize)
            .checked_mul(rows as usize)?
            .checked_mul(columns as usize)?
            .checked_mul(width)?;
        let words = bytes.checked_add(3)? / 4;
        (bytes <= isize::MAX as usize && words <= (i32::MAX - 3) as usize).then_some(bytes)
    }

    pub(super) fn geometry(self, shapes: &[Vec<usize>]) -> Option<[i32; 3]> {
        let shape = match (self.has_diagonal, shapes) {
            (true, [matrix, diagonal]) if diagonal.is_empty() => matrix,
            (false, [matrix]) => matrix,
            (false, [matrix, absent]) if absent.is_empty() => matrix,
            _ => return None,
        };
        if shape.len() < 2 {
            return None;
        }
        if shape.contains(&0) {
            return Some([0, 0, 0]);
        }
        let dimensions = checked_dims(shape)?;
        let [leading @ .., rows, columns] = dimensions.as_slice() else {
            return None;
        };
        Some([leading.iter().product(), *rows, *columns])
    }

    pub(super) fn diagonal(self, inputs: &[TensorView], rows: i32, columns: i32) -> Result<i32> {
        let bad_diagonal = || {
            EpError::KernelFailed(
                "ML Drift Trilu k must be an aligned dense host scalar INT64 tensor".into(),
            )
        };
        if !self.has_diagonal {
            return match inputs {
                [_] => Ok(0),
                [_, absent] if absent.is_absent() => Ok(0),
                _ => Err(bad_diagonal()),
            };
        }
        let [_, input] = inputs else {
            return Err(bad_diagonal());
        };
        let value = input.data_ptr::<i64>();
        if input.dtype != DataType::Int64
            || !input.shape.is_empty()
            || !input.device.device_type.is_host_accessible()
            || input.is_absent()
            || value.is_null()
            || !value.is_aligned()
        {
            return Err(bad_diagonal());
        }
        // SAFETY: the checked, live scalar contains one aligned INT64.
        let k = unsafe { *value };
        // Every actual col - row is strictly between these bounds. Clamping
        // outside them preserves both inequalities, including INT64 extrema.
        Ok(k.clamp(-i64::from(rows), i64::from(columns)) as i32)
    }
}

pub(super) struct TriluKernel {
    pub(super) graph: Option<DeviceGraph>,
    pub(super) packed_graph: Mutex<Option<(usize, DeviceGraph)>>,
    pub(super) spec: Trilu,
    pub(super) shape: Vec<usize>,
    pub(super) matrices: i32,
    pub(super) rows: i32,
    pub(super) columns: i32,
}

impl TriluKernel {
    unsafe fn dispatch(
        graph: &DeviceGraph,
        source: *const u32,
        destination: *mut u32,
        diagonal: i32,
    ) -> Result<()> {
        let mut error = [0; 1024];
        // SAFETY: the caller supplies live word-aligned buffers covering the graph's ports.
        let status = unsafe {
            graph.handle.run(
                &[
                    source.cast::<c_void>(),
                    (&raw const diagonal).cast::<c_void>(),
                ],
                &[destination.cast::<c_void>()],
                &mut error,
            )
        };
        if status != 0 {
            return Err(diagnostic("execute Trilu", &error));
        }
        Ok(())
    }
}

impl Kernel for TriluKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let (Some(input), [output]) = (inputs.first(), outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift Trilu requires one matrix input and output".into(),
            ));
        };
        let bytes = self
            .spec
            .storage_bytes([self.matrices, self.rows, self.columns], input.dtype)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift Trilu cannot represent {:?} input with shape {:?}; use a supported fixed-width dtype and smaller tensor",
                    input.dtype, self.shape
                ))
            })?;
        if output.dtype != input.dtype
            || input.shape != self.shape
            || output.shape != self.shape
            || !input.device.device_type.is_host_accessible()
            || !output.device.device_type.is_host_accessible()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || input.is_absent()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Trilu requires dense host input and output of the same dtype and shape {:?}; got {:?} and {:?}",
                self.shape, input.dtype, output.dtype,
            )));
        }
        input.validate()?;
        output.validate()?;
        let diagonal = self.spec.diagonal(inputs, self.rows, self.columns)?;
        if bytes == 0 {
            return Ok(());
        }
        let base_graph = self.graph.as_ref().ok_or_else(|| {
            EpError::KernelFailed(
                "ML Drift Trilu has no graph for a nonempty tensor; rebuild the Session and retry"
                    .into(),
            )
        })?;
        let source = input.data_ptr::<u8>();
        let destination = output.data_ptr_mut::<u8>();
        let width = input.dtype.byte_size();
        if width == 4 && source.cast::<u32>().is_aligned() && destination.cast::<u32>().is_aligned()
        {
            // SAFETY: validated four-byte tensors cover the existing graph's ports.
            return unsafe {
                Self::dispatch(base_graph, source.cast(), destination.cast(), diagonal)
            };
        }
        validate_disjoint_buffers("Trilu", source, bytes, destination, bytes)?;
        let mut packed = self.packed_graph.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift Trilu graph cache is poisoned; rebuild the Session and retry".into(),
            )
        })?;
        let graph = if width == 4 {
            base_graph
        } else {
            match packed.as_ref() {
                Some((cached_width, graph)) if *cached_width == width => graph,
                _ => {
                    let handle = trilu_shader::compile(
                        &base_graph.backend.builder_api,
                        [self.matrices, self.rows, self.columns],
                        width,
                        self.spec.upper,
                    )?;
                    &packed
                        .insert((
                            width,
                            DeviceGraph {
                                handle,
                                backend: Arc::clone(&base_graph.backend),
                            },
                        ))
                        .1
                }
            }
        };
        // SAFETY: validated host views cover the logical bytes and are disjoint;
        // staging pads partial words and the backend finishes synchronously.
        unsafe {
            let source = std::slice::from_raw_parts(source, bytes);
            word_buffer::with_word_buffers(source, destination, bytes, |source, destination| {
                Self::dispatch(graph, source, destination, diagonal)
            })
        }
    }
}
