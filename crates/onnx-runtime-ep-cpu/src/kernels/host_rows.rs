//! Validated borrowed/snapshotted Host f32 rows, independent of an operator.
use crate::{dtype::to_dense_into, strided::HostRead};
use onnx_runtime_ep_api::{DevicePtr, EpError, Result, TensorView};
fn fail(op: &str, detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{op}: {detail}"))
}
/// Validated fixed-width rows over rank-two or rank-three input. Borrowing
/// depends on row contiguity, not contiguity of the complete tensor.
pub(super) struct Rows<'a> {
    op: &'static str,
    dtype: onnx_runtime_ir::DataType,
    device: onnx_runtime_ir::DeviceId,
    origin: HostRead<'a, f32>,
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
        let origin = HostRead::<f32>::new(op, name, view)?;
        if !(2..=3).contains(&view.shape.len()) || view.shape.contains(&0) {
            return Err(fail(
                op,
                format!(
                    "{name} shape {:?} must have positive rank-two/three row geometry; bind valid activation/router rows",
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
        let (outer, leading_last) = if rank == 2 {
            ([step(0), 0], 1)
        } else {
            ([step(0), step(1)], view.shape[1])
        };
        let borrowed = origin.as_ptr().is_aligned() && (width == 1 || view.strides[rank - 1] == 1);
        Ok(Self {
            op,
            dtype: view.dtype,
            device: view.device,
            origin,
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
                    "{} row {row} cannot be borrowed within {} rows; use the prepared row snapshot for strided or unaligned inputs",
                    self.name, self.count
                ),
            ));
        }
        let origin = self.row_origin(row);
        // SAFETY: validated Host span, row bounds, contiguous last axis and
        // aligned origin prove this immutable row for the input's lifetime.
        Ok(unsafe { std::slice::from_raw_parts(origin, self.shape[0]) })
    }
    fn row_origin(&self, row: usize) -> *const f32 {
        let offset = (row / self.leading_last) as isize * self.outer[0]
            + (row % self.leading_last) as isize * self.outer[1];
        // SAFETY: callers check row bounds; Host span validation bounds all
        // row offsets, and the tensor owner supplies live backing.
        unsafe { self.origin.as_ptr().offset(offset) }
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
                self.dtype,
                &self.shape,
                &self.stride,
                self.device,
            );
            to_dense_into(self.op, &view, scratch)?;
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
