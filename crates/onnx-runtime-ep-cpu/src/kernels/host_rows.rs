//! Validated borrowed/snapshotted Host f32 rows (widening f16/bf16 on demand),
//! independent of an operator.
use crate::{dtype::to_dense_f32_widen_into, strided::validate_host_storage};
use onnx_runtime_ep_api::{DevicePtr, EpError, Result, TensorView};
use onnx_runtime_ir::DataType;
fn fail(op: &str, detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{op}: {detail}"))
}
/// Validate host storage for a float compute tensor (`Float32`, `Float16`, or `BFloat16`).
pub(super) fn validate_float_host_storage(
    op: &'static str,
    name: &'static str,
    view: &TensorView<'_>,
) -> Result<()> {
    match view.dtype {
        DataType::Float32 => validate_host_storage::<f32>(op, name, view).map(|_| ()),
        DataType::Float16 => validate_host_storage::<half::f16>(op, name, view).map(|_| ()),
        DataType::BFloat16 => validate_host_storage::<half::bf16>(op, name, view).map(|_| ()),
        other => Err(fail(
            op,
            format!(
                "{name} has unsupported dtype {other:?}; bind FLOAT, FLOAT16, or BFLOAT16 storage"
            ),
        )),
    }
}
/// Validated fixed-width rows over rank >= 1 input. Borrowing depends on
/// `Float32` row contiguity, not contiguity of the complete tensor; `Float16`
/// and `BFloat16` rows widen into caller scratch via `to_dense_into`.
pub(super) struct Rows<'a> {
    op: &'static str,
    view: &'a TensorView<'a>,
    origin: *const u8,
    elem_bytes: usize,
    outer: [isize; 2],
    leading_last: usize,
    count: usize,
    shape: [usize; 1],
    stride: [i64; 1],
    borrowed: bool,
    name: &'static str,
}
impl<'a> Rows<'a> {
    pub(super) fn new(
        op: &'static str,
        name: &'static str,
        view: &'a TensorView<'a>,
    ) -> Result<Self> {
        validate_float_host_storage(op, name, view)?;
        if view.shape.is_empty() || view.shape.contains(&0) {
            return Err(fail(
                op,
                format!(
                    "{name} shape {:?} must have positive row geometry; bind valid activation/router rows",
                    view.shape
                ),
            ));
        }
        let rank = view.shape.len();
        let width = view.shape[rank - 1];
        let count = view.shape[..rank - 1].iter().product();
        let step = |axis: usize| {
            if view.shape[axis] == 1 {
                0
            } else {
                view.strides[axis] as isize
            }
        };
        let (outer, leading_last) = match rank {
            1 => ([0, 0], 1),
            2 => ([step(0), 0], 1),
            3 => ([step(0), step(1)], view.shape[1]),
            _ => {
                if !view.is_contiguous() {
                    return Err(fail(
                        op,
                        format!(
                            "{name} shape {:?} with rank {rank} must be contiguous; make leading axes contiguous",
                            view.shape
                        ),
                    ));
                }
                ([width as isize, 0], 1)
            }
        };
        let elem_bytes = view.dtype.byte_size();
        let origin = view.data_ptr::<u8>();
        let borrowed = view.dtype == DataType::Float32
            && origin.cast::<f32>().is_aligned()
            && (width == 1 || view.strides[rank - 1] == 1);
        Ok(Self {
            op,
            view,
            origin,
            elem_bytes,
            outer,
            leading_last,
            count,
            shape: [width],
            stride: [view.strides[rank - 1]],
            borrowed,
            name,
        })
    }
    pub(super) fn scratch_len(&self) -> usize {
        if self.borrowed { 0 } else { self.shape[0] }
    }
    /// Borrow a contiguous row without temporary snapshot storage.
    pub(super) fn borrowed_row(&self, row: usize) -> Result<&[f32]> {
        if !self.borrowed || row >= self.count {
            return Err(fail(
                self.op,
                format!(
                    "{} row {row} cannot be borrowed within {} rows; use the prepared row snapshot for strided, half-precision, or unaligned inputs",
                    self.name, self.count
                ),
            ));
        }
        let origin = self.row_origin(row).cast::<f32>();
        // SAFETY: validated Host span, Float32 dtype, row bounds, contiguous
        // last axis and aligned origin prove this immutable row for the input's lifetime.
        Ok(unsafe { std::slice::from_raw_parts(origin, self.shape[0]) })
    }
    fn row_origin(&self, row: usize) -> *const u8 {
        let elem_offset = (row / self.leading_last) as isize * self.outer[0]
            + (row % self.leading_last) as isize * self.outer[1];
        // SAFETY: callers check row bounds; Host span validation bounds all
        // row offsets, and the tensor owner supplies live backing.
        unsafe { self.origin.offset(elem_offset * self.elem_bytes as isize) }
    }
    pub(super) fn get<'r>(&'r self, row: usize, scratch: &'r mut [f32]) -> Result<&'r [f32]> {
        if row >= self.count || scratch.len() != self.scratch_len() {
            return Err(fail(
                self.op,
                format!(
                    "{} row {row} needs {} scratch elements within {} rows, received {}; refresh workspace for the actual bindings",
                    self.name,
                    self.scratch_len(),
                    self.count,
                    scratch.len()
                ),
            ));
        }
        if self.borrowed {
            self.borrowed_row(row)
        } else {
            let view = TensorView::new(
                DevicePtr(self.row_origin(row).cast()),
                self.view.dtype,
                &self.shape,
                &self.stride,
                self.view.device,
            );
            to_dense_f32_widen_into(self.op, &view, scratch)?;
            Ok(scratch)
        }
    }
}

/// Borrowed or admitted dense activation rows shared by routed projections.
pub(super) enum TileRows<'a, 'input> {
    Repeated {
        rows: &'a Rows<'input>,
        repeat: usize,
        width: usize,
    },
    Borrowed {
        rows: &'a Rows<'input>,
        start: usize,
        width: usize,
    },
    Dense {
        values: &'a [f32],
        width: usize,
    },
}
impl TileRows<'_, '_> {
    pub(super) fn width(&self) -> usize {
        match self {
            Self::Borrowed { width, .. }
            | Self::Dense { width, .. }
            | Self::Repeated { width, .. } => *width,
        }
    }
    pub(super) fn get(&self, index: usize) -> Result<&[f32]> {
        match self {
            Self::Repeated { rows, repeat, .. } => rows.borrowed_row(index / repeat),
            Self::Borrowed { rows, start, .. } => rows.borrowed_row(start + index),
            Self::Dense { values, width } => Ok(&values[index * width..(index + 1) * width]),
        }
    }
}
