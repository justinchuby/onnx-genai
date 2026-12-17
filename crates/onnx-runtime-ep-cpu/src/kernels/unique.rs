//! ONNX `Unique` (opset 11+) over flattened elements or slices along an axis.

use std::cmp::Ordering;

use onnx_runtime_ep_api::{
    EpError, HostOutputBytes, Kernel, KernelFactory, KernelSizedOutput, Result, TensorMut,
    TensorView,
};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::{elem_size, to_dense_bytes, try_resolve_axis, write_dense_bytes};
use crate::dtype::{unsupported_dtype, validate_host_output};

#[cfg(test)]
std::thread_local! {
    static UNIQUE_PLAN_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub struct UniqueKernel {
    axis: Option<i64>,
    sorted: bool,
    opset: u64,
}

pub struct UniqueFactory;

impl KernelFactory for UniqueFactory {
    fn unsupported_reason(
        &self,
        _node: &Node,
        opset: u64,
        _shapes: &[onnx_runtime_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        input_dtypes
            .first()
            .and_then(|&dtype| unsupported_dtype_for_opset(dtype, opset))
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(
            self.parse(node, node.local_opset().unwrap_or(11))?,
        ))
    }
}

impl UniqueFactory {
    /// Check the types supported by the shared grouping plan.
    pub fn supports(dtype: DataType, opset: u64) -> bool {
        unsupported_dtype_for_opset(dtype, opset).is_none() && ensure_supported_dtype(dtype).is_ok()
    }

    /// Parse attributes for CPU execution or a provider using the shared grouping plan.
    pub fn parse(&self, node: &Node, opset: u64) -> Result<UniqueKernel> {
        let axis = optional_int_attr(node, "axis")?;
        let sorted = match optional_int_attr(node, "sorted")?.unwrap_or(1) {
            0 => false,
            1 => true,
            value => {
                return Err(EpError::KernelFailed(format!(
                    "Unique: `sorted` must be 0 or 1, got {value}"
                )));
            }
        };
        Ok(UniqueKernel {
            axis,
            sorted,
            opset,
        })
    }
}

fn unsupported_dtype_for_opset(dtype: DataType, opset: u64) -> Option<String> {
    (dtype == DataType::BFloat16 && opset < 28).then(|| {
        format!("Unique: BFloat16 input requires opset 28 or later, got {opset}; export at opset 28 or use Float32")
    })
}

impl Kernel for UniqueKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        for output in outputs.iter().filter(|o| !o.is_absent()) {
            validate_host_output("Unique", output)?;
        }
        let requested_outputs: Vec<bool> =
            outputs.iter().map(|output| !output.is_absent()).collect();
        let owned = self.compute_owned_outputs(inputs, &requested_outputs)?;
        if owned.len() != outputs.len() {
            return Err(EpError::KernelFailed(format!(
                "Unique: internal output count mismatch: produced {}, expected {}",
                owned.len(),
                outputs.len()
            )));
        }

        for (slot, (output, value)) in outputs.iter_mut().zip(owned).enumerate() {
            let Some(value) = value else {
                if !output.is_absent() {
                    return Err(EpError::KernelFailed(format!(
                        "Unique: output slot {slot} was requested but not produced"
                    )));
                }
                continue;
            };
            validate_output(output, value.dtype, &value.shape, output_name(slot))?;
            write_dense_bytes(output, &value.bytes)?;
        }
        Ok(())
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested_outputs: &[bool],

        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        let _workspace = kernel_execution_context.workspace();

        self.compute_owned_outputs(inputs, requested_outputs)
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        input_idx == 0
    }
}

/// The first representatives of unique values or slices, in output order.
pub struct UniqueGather<'a> {
    pub input: &'a [u8],
    pub input_shape: &'a [usize],
    pub output_shape: &'a [usize],
    pub element_size: usize,
    pub axis: Option<usize>,
    pub indices: &'a [usize],
}

impl UniqueKernel {
    fn compute_owned_outputs(
        &self,
        inputs: &[TensorView],
        requested_outputs: &[bool],
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        self.compute_with_gather(inputs, requested_outputs, |plan| {
            Ok(gather_y(
                plan.input,
                plan.input_shape,
                plan.element_size,
                plan.axis,
                plan.indices,
            )
            .into())
        })
    }

    /// Form the shared ONNX grouping plan and let the provider materialize Y.
    /// Optional indices, inverse indices and counts use the same plan.
    pub fn compute_with_gather(
        &self,
        inputs: &[TensorView],
        requested_outputs: &[bool],
        gather: impl FnOnce(UniqueGather<'_>) -> Result<HostOutputBytes>,
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        if inputs.len() != 1 || !(1..=4).contains(&requested_outputs.len()) {
            return Err(EpError::KernelFailed(format!(
                "Unique: expected 1 input and 1..=4 output slots, got {} inputs and {} slots",
                inputs.len(),
                requested_outputs.len()
            )));
        }
        if !requested_outputs[0] {
            return Err(EpError::KernelFailed(
                "Unique: required output Y (slot 0) is absent".into(),
            ));
        }

        let input = &inputs[0];
        if !input.device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "Unique: kernel-sized output execution is host-only, but input 0 is on {:?}; \
                 place Unique on a host EP instead of copying device payloads implicitly",
                input.device
            )));
        }
        if let Some(reason) = unsupported_dtype_for_opset(input.dtype, self.opset) {
            return Err(EpError::KernelFailed(reason));
        }
        ensure_supported_dtype(input.dtype)?;

        let element_size = elem_size(input.dtype)?;
        let dense = to_dense_bytes(input)?;
        let need_inverse = requested_outputs.get(2).copied().unwrap_or(false);
        let plan = unique_plan(
            &dense,
            input.dtype,
            input.shape,
            element_size,
            self.axis,
            self.sorted,
            need_inverse,
        )?;
        let unique_len = plan.first_indices.len();
        let y_shape = match plan.axis {
            Some(axis) => {
                let mut shape = input.shape.to_vec();
                shape[axis] = unique_len;
                shape
            }
            None => vec![unique_len],
        };
        let values = gather(UniqueGather {
            input: &dense,
            input_shape: input.shape,
            output_shape: &y_shape,
            element_size,
            axis: plan.axis,
            indices: &plan.first_indices,
        })?;
        let mut values = Some(values);
        let mut outputs = Vec::with_capacity(requested_outputs.len());
        for (slot, &requested) in requested_outputs.iter().enumerate() {
            if !requested {
                outputs.push(None);
                continue;
            }
            let output = match slot {
                0 => KernelSizedOutput {
                    shape: y_shape.clone(),
                    dtype: input.dtype,
                    bytes: values.take().expect("Y is emitted once"),
                },
                1 => KernelSizedOutput {
                    shape: vec![unique_len],
                    dtype: DataType::Int64,
                    bytes: encode_i64(&plan.first_indices)?.into(),
                },
                2 => KernelSizedOutput {
                    shape: vec![plan.inverse_indices.len()],
                    dtype: DataType::Int64,
                    bytes: encode_i64(&plan.inverse_indices)?.into(),
                },
                3 => KernelSizedOutput {
                    shape: vec![unique_len],
                    dtype: DataType::Int64,
                    bytes: encode_i64(&plan.counts)?.into(),
                },
                _ => unreachable!("output slot count was checked"),
            };
            outputs.push(Some(output));
        }
        Ok(outputs)
    }
}

fn output_name(slot: usize) -> &'static str {
    match slot {
        0 => "Y",
        1 => "indices",
        2 => "inverse_indices",
        3 => "counts",
        _ => "unknown",
    }
}

struct UniquePlan {
    axis: Option<usize>,
    first_indices: Vec<usize>,
    inverse_indices: Vec<usize>,
    counts: Vec<usize>,
}

enum UniqueItems<'a> {
    /// Zero-copy view directly into `dense` (used for flat `axis == None` and
    /// for `axis.is_some()` whenever `outer == 1`).
    Slices { dense: &'a [u8], stride: usize },
    /// Single flat contiguous buffer storing each axis slice back-to-back
    /// (used only when `axis.is_some()` and `outer > 1`).
    Contiguous { buf: Vec<u8>, stride: usize },
}

impl<'a> UniqueItems<'a> {
    #[inline]
    fn get(&self, index: usize) -> &[u8] {
        match self {
            Self::Slices { dense, stride } => &dense[index * *stride..(index + 1) * *stride],
            Self::Contiguous { buf, stride } => &buf[index * *stride..(index + 1) * *stride],
        }
    }
}

fn unique_plan(
    dense: &[u8],
    dtype: DataType,
    shape: &[usize],
    element_size: usize,
    axis: Option<i64>,
    sorted: bool,
    need_inverse: bool,
) -> Result<UniquePlan> {
    #[cfg(test)]
    UNIQUE_PLAN_RUNS.with(|runs| runs.set(runs.get() + 1));

    let axis = axis
        .map(|axis| normalize_axis(axis, shape.len()))
        .transpose()?;
    let item_count = match axis {
        Some(axis) => shape[axis],
        None => onnx_runtime_ir::checked_numel(shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Unique: input shape {shape:?} overflows element count"
            ))
        })?,
    };
    if item_count == 0 {
        return Ok(UniquePlan {
            axis,
            first_indices: Vec::new(),
            inverse_indices: Vec::new(),
            counts: Vec::new(),
        });
    }
    if dense.is_empty() {
        // Non-zero slices along `axis`, but every slice has zero elements (another
        // dimension is 0). All empty slices are identical and form one group.
        let mut inverse_indices = Vec::new();
        if need_inverse {
            inverse_indices.try_reserve_exact(item_count).map_err(|_| {
                EpError::KernelFailed(format!(
                    "Unique: failed to allocate {item_count} inverse indices; reduce axis length"
                ))
            })?;
            inverse_indices.resize(item_count, 0);
        }
        return Ok(UniquePlan {
            axis,
            first_indices: vec![0],
            inverse_indices,
            counts: vec![item_count],
        });
    }
    let items = make_items(dense, shape, element_size, axis)?;

    let (first_indices, inverse_indices, counts) = unique_groups(&items, dtype, item_count, sorted);

    Ok(UniquePlan {
        axis,
        first_indices,
        inverse_indices,
        counts,
    })
}

fn unique_groups(
    items: &UniqueItems<'_>,
    dtype: DataType,
    item_count: usize,
    sorted: bool,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let compare = |a: usize, b: usize| compare_items(dtype, items.get(a), items.get(b));
    // Keep a total sort order, but do not merge BF16 NaNs (including in slices).
    let contains_bfloat16_nan = |index: usize| {
        dtype == DataType::BFloat16
            && items
                .get(index)
                .chunks_exact(2)
                .any(|bytes| half::bf16::from_le_bytes(bytes.try_into().unwrap()).is_nan())
    };
    let mut order: Vec<usize> = (0..item_count).collect();
    order.sort_unstable_by(|&a, &b| compare(a, b).then_with(|| a.cmp(&b)));

    let mut first_indices = Vec::new();
    let mut inverse_indices = vec![0; item_count];
    let mut counts = Vec::new();
    let mut previous_index: Option<usize> = None;
    for &index in &order {
        let new_group = previous_index.is_none_or(|previous| {
            compare(previous, index) != Ordering::Equal || contains_bfloat16_nan(index)
        });
        if new_group {
            first_indices.push(index);
            counts.push(0);
        } else if index < *first_indices.last().unwrap() {
            *first_indices.last_mut().unwrap() = index;
        }
        let group = counts.len() - 1;
        inverse_indices[index] = group;
        counts[group] += 1;
        previous_index = Some(index);
    }

    if !sorted {
        let mut group_order: Vec<usize> = (0..first_indices.len()).collect();
        group_order.sort_unstable_by_key(|&group| first_indices[group]);
        let mut sorted_to_unsorted = vec![0; group_order.len()];
        for (unsorted, &sorted) in group_order.iter().enumerate() {
            sorted_to_unsorted[sorted] = unsorted;
        }
        first_indices = group_order
            .iter()
            .map(|&group| first_indices[group])
            .collect();
        counts = group_order.iter().map(|&group| counts[group]).collect();
        for group in &mut inverse_indices {
            *group = sorted_to_unsorted[*group];
        }
    }

    (first_indices, inverse_indices, counts)
}

fn make_items<'a>(
    dense: &'a [u8],
    shape: &[usize],
    element_size: usize,
    axis: Option<usize>,
) -> Result<UniqueItems<'a>> {
    let Some(axis) = axis else {
        return Ok(UniqueItems::Slices {
            dense,
            stride: element_size,
        });
    };
    let axis_len = shape[axis];
    let inner = onnx_runtime_ir::checked_numel(&shape[axis + 1..]).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Unique: trailing shape {:?} overflows element count",
            &shape[axis + 1..]
        ))
    })?;
    let outer = onnx_runtime_ir::checked_numel(&shape[..axis]).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Unique: leading shape {:?} overflows element count",
            &shape[..axis]
        ))
    })?;
    let block_bytes = inner
        .checked_mul(element_size)
        .ok_or_else(|| EpError::KernelFailed("Unique: slice byte size overflows usize".into()))?;
    if outer == 1 {
        return Ok(UniqueItems::Slices {
            dense,
            stride: block_bytes,
        });
    }
    let item_bytes = outer
        .checked_mul(block_bytes)
        .ok_or_else(|| EpError::KernelFailed("Unique: item byte size overflows usize".into()))?;
    let total_bytes = axis_len.checked_mul(item_bytes).ok_or_else(|| {
        EpError::KernelFailed("Unique: grouping buffer size overflows usize".into())
    })?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(total_bytes).map_err(|_| {
        EpError::KernelFailed(format!(
            "Unique: failed to allocate {total_bytes} grouping bytes; reduce tensor shape"
        ))
    })?;
    buf.resize(total_bytes, 0);
    if block_bytes > 0 {
        for outer_index in 0..outer {
            for axis_index in 0..axis_len {
                let src_start = (outer_index * axis_len + axis_index) * block_bytes;
                let dst_start = axis_index * item_bytes + outer_index * block_bytes;
                buf[dst_start..dst_start + block_bytes]
                    .copy_from_slice(&dense[src_start..src_start + block_bytes]);
            }
        }
    }
    Ok(UniqueItems::Contiguous {
        buf,
        stride: item_bytes,
    })
}

fn gather_y(
    dense: &[u8],
    shape: &[usize],
    element_size: usize,
    axis: Option<usize>,
    first_indices: &[usize],
) -> Vec<u8> {
    if first_indices.is_empty() || dense.is_empty() {
        return Vec::new();
    }
    let Some(axis) = axis else {
        let mut output = Vec::with_capacity(first_indices.len() * element_size);
        for &index in first_indices {
            let start = index * element_size;
            output.extend_from_slice(&dense[start..start + element_size]);
        }
        return output;
    };
    let axis_len = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    let block_bytes = inner * element_size;
    let mut output = Vec::with_capacity(outer * first_indices.len() * block_bytes);
    for outer_index in 0..outer {
        for &axis_index in first_indices {
            let start = (outer_index * axis_len + axis_index) * block_bytes;
            output.extend_from_slice(&dense[start..start + block_bytes]);
        }
    }
    output
}

fn compare_items(dtype: DataType, a: &[u8], b: &[u8]) -> Ordering {
    let size = dtype.byte_size();
    for (a, b) in a.chunks_exact(size).zip(b.chunks_exact(size)) {
        let ordering = compare_element(dtype, a, b);
        if ordering != Ordering::Equal {
            return ordering;
        }
    }
    Ordering::Equal
}

fn compare_element(dtype: DataType, a: &[u8], b: &[u8]) -> Ordering {
    macro_rules! compare {
        ($ty:ty) => {{
            let a = <$ty>::from_le_bytes(a.try_into().unwrap());
            let b = <$ty>::from_le_bytes(b.try_into().unwrap());
            a.cmp(&b)
        }};
    }
    macro_rules! compare_float {
        ($ty:ty) => {{
            let a = <$ty>::from_le_bytes(a.try_into().unwrap());
            let b = <$ty>::from_le_bytes(b.try_into().unwrap());
            match (a.is_nan(), b.is_nan()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => a.partial_cmp(&b).unwrap(),
            }
        }};
    }
    match dtype {
        DataType::Bool | DataType::Uint8 => a[0].cmp(&b[0]),
        DataType::Int8 => (a[0] as i8).cmp(&(b[0] as i8)),
        DataType::Uint16 => compare!(u16),
        DataType::Int16 => compare!(i16),
        DataType::Uint32 => compare!(u32),
        DataType::Int32 => compare!(i32),
        DataType::Uint64 => compare!(u64),
        DataType::Int64 => compare!(i64),
        DataType::Float16 => {
            let a = half::f16::from_le_bytes(a.try_into().unwrap());
            let b = half::f16::from_le_bytes(b.try_into().unwrap());
            match (a.is_nan(), b.is_nan()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => a.partial_cmp(&b).unwrap(),
            }
        }
        DataType::BFloat16 => {
            let a = half::bf16::from_le_bytes(a.try_into().unwrap());
            let b = half::bf16::from_le_bytes(b.try_into().unwrap());
            match (a.is_nan(), b.is_nan()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => a.partial_cmp(&b).unwrap(),
            }
        }
        DataType::Float32 => compare_float!(f32),
        DataType::Float64 => compare_float!(f64),
        _ => unreachable!("unsupported Unique dtype was validated"),
    }
}

fn normalize_axis(axis: i64, rank: usize) -> Result<usize> {
    try_resolve_axis(axis, rank).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Unique: axis {axis} is out of range for rank {rank}"
        ))
    })
}

fn ensure_supported_dtype(dtype: DataType) -> Result<()> {
    match dtype {
        DataType::Bool
        | DataType::Uint8
        | DataType::Int8
        | DataType::Uint16
        | DataType::Int16
        | DataType::Uint32
        | DataType::Int32
        | DataType::Uint64
        | DataType::Int64
        | DataType::Float16
        | DataType::BFloat16
        | DataType::Float32
        | DataType::Float64 => Ok(()),
        _ => Err(unsupported_dtype("Unique", dtype)),
    }
}

fn validate_output(output: &TensorMut, dtype: DataType, shape: &[usize], name: &str) -> Result<()> {
    if output.dtype != dtype || output.shape != shape {
        return Err(EpError::KernelFailed(format!(
            "Unique: {name} must have dtype {dtype:?} and shape {shape:?}, got {:?}{:?}",
            output.dtype, output.shape
        )));
    }
    Ok(())
}

fn encode_i64(values: &[usize]) -> Result<Vec<u8>> {
    let capacity = values
        .len()
        .checked_mul(std::mem::size_of::<i64>())
        .ok_or_else(|| EpError::KernelFailed("Unique: int64 output byte length overflow".into()))?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(capacity).map_err(|_| {
        EpError::KernelFailed(format!(
            "Unique: failed to allocate {capacity} int64 output bytes; reduce tensor shape"
        ))
    })?;
    for &value in values {
        let value = i64::try_from(value)
            .map_err(|_| EpError::KernelFailed("Unique: index exceeds i64 range".into()))?;
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

fn optional_int_attr(node: &Node, name: &str) -> Result<Option<i64>> {
    match node.attr(name) {
        None => Ok(None),
        Some(Attribute::Int(value)) => Ok(Some(*value)),
        Some(_) => Err(EpError::KernelFailed(format!(
            "Unique: `{name}` must be an integer"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::ExecutionProvider;

    #[test]
    fn bfloat16_admission_starts_at_opset_28() {
        let provider = crate::provider::CpuExecutionProvider::new().unwrap();
        let node = Node::new(
            onnx_runtime_ir::NodeId(0),
            "Unique",
            vec![Some(onnx_runtime_ir::ValueId(0))],
            vec![onnx_runtime_ir::ValueId(1)],
        );
        let input = Owned::zeros(DataType::BFloat16, &[2]);
        for opset in [27, 28] {
            let claim = provider.supports_op(
                &node,
                opset,
                &[onnx_runtime_ir::static_shape([2])],
                &[DataType::BFloat16],
                &[onnx_runtime_ir::TensorLayout::contiguous()],
            );
            let output = provider
                .get_kernel(&node, &[vec![2]], opset)
                .unwrap()
                .execute_kernel_sized(
                    &[input.view()],
                    &[true],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
                );
            if opset == 27 {
                assert!(claim.reason().unwrap().contains("requires opset 28"));
                assert!(
                    output
                        .unwrap_err()
                        .to_string()
                        .contains("requires opset 28")
                );
            } else {
                assert!(claim.is_supported(), "{claim:?}");
                let output = output.unwrap();
                let y = output[0].as_ref().unwrap();
                assert_eq!(y.dtype, DataType::BFloat16);
                assert_eq!(y.shape, [1]);
            }
        }
    }

    fn output_f32(output: &KernelSizedOutput) -> Vec<f32> {
        output
            .bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect()
    }

    fn output_i64(output: &KernelSizedOutput) -> Vec<i64> {
        output
            .bytes
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn bfloat16_nans_have_distinct_indices_and_counts() {
        let input = Owned::bf16_bits(&[4], &[0x7fc1, 0x8000, 0x0000, 0x7fc1]);
        let outputs = UniqueKernel {
            axis: None,
            sorted: false,
            opset: 28,
        }
        .execute_kernel_sized(
            &[input.view()],
            &[true; 4],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
        let output = |index: usize| outputs[index].as_ref().unwrap();
        let expected = [0x7fc1u16, 0x8000, 0x7fc1]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(output(0).bytes.as_ref(), expected.as_slice());
        assert_eq!(output_i64(output(1)), [0, 1, 3]);
        assert_eq!(output_i64(output(2)), [0, 1, 1, 2]);
        assert_eq!(output_i64(output(3)), [1, 2, 1]);
    }

    #[test]
    fn sorts_axis_slices_lexicographically() {
        let input = Owned::f32(
            &[2, 4, 2],
            &[
                1., 1., 0., 1., 2., 1., 0., 1., 1., 1., 0., 1., 2., 1., 0., 1.,
            ],
        );
        let mut y = Owned::zeros_f32(&[2, 3, 2]);
        let mut indices = Owned::zeros(DataType::Int64, &[3]);
        let mut inverse = Owned::zeros(DataType::Int64, &[4]);
        let mut counts = Owned::zeros(DataType::Int64, &[3]);

        UniqueKernel {
            axis: Some(1),
            sorted: true,
            opset: 11,
        }
        .execute(
            &[input.view()],
            &mut [
                y.view_mut(),
                indices.view_mut(),
                inverse.view_mut(),
                counts.view_mut(),
            ],
        )
        .unwrap();

        assert_eq!(
            y.to_f32(),
            vec![0., 1., 1., 1., 2., 1., 0., 1., 1., 1., 2., 1.]
        );
        assert_eq!(indices.to_i64(), vec![1, 0, 2]);
        assert_eq!(inverse.to_i64(), vec![1, 0, 2, 0]);
        assert_eq!(counts.to_i64(), vec![2, 1, 1]);
    }

    #[test]
    fn unsorted_flattened_values_keep_first_appearance() {
        let input = Owned::f32(&[6], &[2., 1., 1., 3., 4., 3.]);
        let mut y = Owned::zeros_f32(&[4]);
        let mut indices = Owned::zeros(DataType::Int64, &[4]);
        let mut inverse = Owned::zeros(DataType::Int64, &[6]);
        let mut counts = Owned::zeros(DataType::Int64, &[4]);

        UniqueKernel {
            axis: None,
            sorted: false,
            opset: 11,
        }
        .execute(
            &[input.view()],
            &mut [
                y.view_mut(),
                indices.view_mut(),
                inverse.view_mut(),
                counts.view_mut(),
            ],
        )
        .unwrap();

        assert_eq!(y.to_f32(), vec![2., 1., 3., 4.]);
        assert_eq!(indices.to_i64(), vec![0, 1, 3, 4]);
        assert_eq!(inverse.to_i64(), vec![0, 1, 1, 2, 3, 2]);
        assert_eq!(counts.to_i64(), vec![1, 2, 2, 1]);
    }

    #[test]
    fn collapses_all_nan_payloads_and_signed_zero() {
        let first_nan = f32::from_bits(0x7fc0_0001);
        let second_nan = f32::from_bits(0x7fc0_1234);
        let input = Owned::f32(&[4], &[first_nan, second_nan, -0.0, 0.0]);
        let mut y = Owned::zeros_f32(&[2]);
        let mut indices = Owned::zeros(DataType::Int64, &[2]);
        let mut inverse = Owned::zeros(DataType::Int64, &[4]);
        let mut counts = Owned::zeros(DataType::Int64, &[2]);

        UniqueKernel {
            axis: None,
            sorted: true,
            opset: 11,
        }
        .execute(
            &[input.view()],
            &mut [
                y.view_mut(),
                indices.view_mut(),
                inverse.view_mut(),
                counts.view_mut(),
            ],
        )
        .unwrap();

        let values = y.to_f32();
        assert_eq!(values[0], -0.0);
        assert!(values[1].is_nan());
        assert_eq!(indices.to_i64(), vec![2, 0]);
        assert_eq!(inverse.to_i64(), vec![1, 1, 0, 0]);
        assert_eq!(counts.to_i64(), vec![2, 2]);
    }

    #[test]
    fn large_unique_input_uses_sort_and_linear_grouping() {
        let item_count = 50_000usize;
        let dense: Vec<u8> = (0..item_count)
            .rev()
            .flat_map(|value| (value as u64).to_le_bytes())
            .collect();
        let items = UniqueItems::Slices {
            dense: &dense,
            stride: 8,
        };

        let (indices, inverse, counts) = unique_groups(&items, DataType::Uint64, item_count, true);
        assert_eq!(indices.len(), item_count);
        assert_eq!(inverse.len(), item_count);
        assert!(counts.iter().all(|&count| count == 1));
        assert_eq!(indices[0], item_count - 1);
        assert_eq!(indices[item_count - 1], 0);
    }

    #[test]
    fn kernel_sized_all_outputs_plan_once_and_preserve_mixed_dtypes() {
        UNIQUE_PLAN_RUNS.with(|runs| runs.set(0));
        let input = Owned::f32(&[6], &[2., 1., 1., 3., 4., 3.]);
        let outputs = UniqueKernel {
            axis: None,
            sorted: false,
            opset: 11,
        }
        .execute_kernel_sized(
            &[input.view()],
            &[true, true, true, true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();

        assert_eq!(
            UNIQUE_PLAN_RUNS.with(std::cell::Cell::get),
            1,
            "one deferred execution must run Unique planning exactly once"
        );
        let outputs: Vec<_> = outputs
            .iter()
            .map(|output| output.as_ref().unwrap())
            .collect();
        assert_eq!(outputs[0].shape, [4]);
        assert_eq!(outputs[0].dtype, DataType::Float32);
        assert_eq!(output_f32(outputs[0]), [2., 1., 3., 4.]);
        assert_eq!(outputs[1].dtype, DataType::Int64);
        assert_eq!(output_i64(outputs[1]), [0, 1, 3, 4]);
        assert_eq!(outputs[2].shape, [6]);
        assert_eq!(output_i64(outputs[2]), [0, 1, 1, 2, 3, 2]);
        assert_eq!(output_i64(outputs[3]), [1, 2, 2, 1]);
    }

    #[test]
    fn kernel_sized_optional_subset_does_not_materialize_absent_slots() {
        let input = Owned::f32(&[5], &[3., 1., 3., 2., 1.]);
        let outputs = UniqueKernel {
            axis: None,
            sorted: true,
            opset: 11,
        }
        .execute_kernel_sized(
            &[input.view()],
            &[true, false, true, false],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();

        assert_eq!(output_f32(outputs[0].as_ref().unwrap()), [1., 2., 3.]);
        assert!(outputs[1].is_none());
        assert_eq!(output_i64(outputs[2].as_ref().unwrap()), [2, 0, 2, 1, 0]);
        assert!(outputs[3].is_none());
    }

    #[test]
    fn kernel_sized_empty_all_equal_and_all_distinct() {
        for (values, expected) in [
            (&[][..], &[][..]),
            (&[7., 7., 7.][..], &[7.][..]),
            (&[3., 1., 2.][..], &[1., 2., 3.][..]),
        ] {
            let input = Owned::f32(&[values.len()], values);
            let outputs = UniqueKernel {
                axis: None,
                sorted: true,
                opset: 11,
            }
            .execute_kernel_sized(
                &[input.view()],
                &[true],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
            )
            .unwrap();
            assert_eq!(output_f32(outputs[0].as_ref().unwrap()), expected);
        }
    }

    #[test]
    fn kernel_sized_accepts_strided_input() {
        let input = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]).with_view(&[3, 2], &[1, 3]);
        let outputs = UniqueKernel {
            axis: None,
            sorted: false,
            opset: 11,
        }
        .execute_kernel_sized(
            &[input.view()],
            &[true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
        assert_eq!(
            output_f32(outputs[0].as_ref().unwrap()),
            [1., 4., 2., 5., 3., 6.]
        );
    }

    #[test]
    fn kernel_sized_rejects_device_input_before_planning() {
        use onnx_runtime_ep_api::DevicePtr;
        use onnx_runtime_ir::DeviceId;

        UNIQUE_PLAN_RUNS.with(|runs| runs.set(0));
        let values = [1.0f32, 2.0];
        let view = TensorView::new(
            DevicePtr(values.as_ptr().cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cuda(0),
        );
        let error = UniqueKernel {
            axis: None,
            sorted: true,
            opset: 11,
        }
        .execute_kernel_sized(
            &[view],
            &[true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap_err();
        assert!(error.to_string().contains("host-only"));
        assert_eq!(UNIQUE_PLAN_RUNS.with(std::cell::Cell::get), 0);
    }

    #[test]
    fn unique_zero_copy_slices_axis_overflow_and_host_output_miri() {
        use onnx_runtime_ep_api::DevicePtrMut;
        use onnx_runtime_ir::DeviceId;

        // 1. Flat (axis=None) and outer>1 axis=1 both produce exact groups without per-item Vecs.
        let flat = Owned::f32(&[5], &[3.0, 1.0, 3.0, 2.0, 1.0]);
        let mut y = Owned::zeros_f32(&[3]);
        UniqueKernel {
            axis: None,
            sorted: true,
            opset: 11,
        }
        .execute(&[flat.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_f32(), [1.0, 2.0, 3.0]);

        let tensor = Owned::i32(&[2, 3, 2], &[1, 2, 3, 4, 1, 2, 5, 6, 7, 8, 5, 6]);
        let mut y_ax = Owned::zeros(DataType::Int32, &[2, 2, 2]);
        UniqueKernel {
            axis: Some(1),
            sorted: false,
            opset: 11,
        }
        .execute(&[tensor.view()], &mut [y_ax.view_mut()])
        .unwrap();
        assert_eq!(y_ax.to_i32(), [1, 2, 3, 4, 5, 6, 7, 8]);

        // 2. Extreme negative axis (i64::MIN) rejected cleanly without overflow.
        assert!(
            UniqueKernel {
                axis: Some(i64::MIN),
                sorted: true,
                opset: 11,
            }
            .execute(&[flat.view()], &mut [y.view_mut()])
            .is_err()
        );

        // 3. Non-host output rejected before planning.
        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[3],
            &[1],
            DeviceId::cuda(0),
        );
        assert!(
            UniqueKernel {
                axis: None,
                sorted: true,
                opset: 11,
            }
            .execute(&[flat.view()], std::slice::from_mut(&mut gpu_out))
            .is_err()
        );

        // 4. Empty tensors along axis:
        //    (a) zero slices with huge trailing dim must not overflow slice byte size.
        let big_dim = 1usize << (usize::BITS - 3);
        let zero_slices_shape = [0usize, big_dim];
        let zero_slices_strides = [big_dim as i64, 1];
        let zero_slices = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::NonNull::<f64>::dangling().as_ptr().cast()),
            DataType::Float64,
            &zero_slices_shape,
            &zero_slices_strides,
            DeviceId::cpu(),
        );
        let out_zero = UniqueKernel {
            axis: Some(0),
            sorted: true,
            opset: 11,
        }
        .execute_kernel_sized(
            &[zero_slices],
            &[true, true, true, true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
        assert_eq!(out_zero[0].as_ref().unwrap().shape, [0, big_dim]);
        assert!(output_i64(out_zero[1].as_ref().unwrap()).is_empty());
        assert!(output_i64(out_zero[2].as_ref().unwrap()).is_empty());
        assert!(output_i64(out_zero[3].as_ref().unwrap()).is_empty());

        //    (b) huge number of empty slices collapses to 1 group without allocating O(N) when
        //        inverse_indices is not requested.
        let many_slices = usize::try_from(i64::MAX).unwrap_or(usize::MAX >> 1);
        let many_empty_shape = [many_slices, 0usize];
        let many_empty_strides = [0i64, 1];
        let many_empty = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &many_empty_shape,
            &many_empty_strides,
            DeviceId::cpu(),
        );
        let out_many = UniqueKernel {
            axis: Some(0),
            sorted: true,
            opset: 11,
        }
        .execute_kernel_sized(
            &[many_empty],
            &[true, true, false, true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
        assert_eq!(out_many[0].as_ref().unwrap().shape, [1, 0]);
        assert_eq!(output_i64(out_many[1].as_ref().unwrap()), [0]);
        assert!(out_many[2].is_none());
        assert_eq!(
            output_i64(out_many[3].as_ref().unwrap()),
            [many_slices as i64]
        );

        //    (c) small number of empty slices with inverse_indices requested produces all zeros.
        let small_empty = Owned::f32(&[4, 0], &[]);
        let out_small = UniqueKernel {
            axis: Some(0),
            sorted: false,
            opset: 11,
        }
        .execute_kernel_sized(
            &[small_empty.view()],
            &[true, true, true, true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
        assert_eq!(out_small[0].as_ref().unwrap().shape, [1, 0]);
        assert_eq!(output_i64(out_small[1].as_ref().unwrap()), [0]);
        assert_eq!(output_i64(out_small[2].as_ref().unwrap()), [0, 0, 0, 0]);
        assert_eq!(output_i64(out_small[3].as_ref().unwrap()), [4]);
    }
}
