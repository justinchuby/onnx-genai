use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{
    DataType, DeviceId, Shape, TensorLayout,
    dequantize_packed::{Format, Metadata},
    dequantize_packed_gather,
    gguf_functions::PackedGetRows,
};

use crate::hip::{CopyKind, HipDevice, HipKernel, overlaps, ptr_arg};

const THREADS: u32 = 256;

fn invalid(message: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU packed GetRows: {message}"))
}

pub(crate) struct Geometry(Metadata);

impl Geometry {
    pub(crate) fn from_spec(spec: PackedGetRows) -> Result<Self> {
        if !matches!(spec.format, Format::Q8_0 | Format::Q5_0)
            || spec.batch_dims != 0
            || spec.output_dtype != DataType::Float32
            || spec.shape.len() != 2
        {
            return Err(invalid(format!(
                "got format {}, table shape {:?}, batch_dims={} and result {:?}; bind a rank-2 Q8_0 or Q5_0 table with batch_dims=0 and FP32 result, or select a provider supporting this layout",
                spec.format.name(),
                spec.shape,
                spec.batch_dims,
                spec.output_dtype
            )));
        }
        let shape = spec
            .shape
            .into_iter()
            .map(usize::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|error| invalid(format!("table dimensions must fit usize: {error}")))?;
        let metadata =
            Metadata::from_parts(spec.format, shape, spec.output_dtype).map_err(invalid)?;
        dequantize_packed_gather::row_geometry(&metadata).map_err(invalid)?;
        Ok(Self(metadata))
    }

    pub(crate) fn check_inputs(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        let (
            [table, ids],
            [DataType::Uint8, DataType::Int32 | DataType::Int64],
            [table_layout, ids_layout],
        ) = (shapes, dtypes, layouts)
        else {
            return Err(invalid("bind a UINT8 packed table and INT32 or INT64 ids"));
        };
        if !matches!(table.as_slice(), [bytes] if bytes.as_static() == Some(self.0.packed_bytes()))
            || !table_layout.is_contiguous(&[self.0.packed_bytes()])
            || !(ids_layout.strides.is_none()
                || nxrt_ir::as_static_shape(ids)
                    .is_some_and(|shape| ids_layout.is_contiguous(&shape)))
        {
            return Err(invalid(format!(
                "expected dense ids and a contiguous table of {} packed bytes, got {table:?} and ids {ids:?}; preserve the original GGUF blocks",
                self.0.packed_bytes()
            )));
        }
        Ok(())
    }
}

struct StatusFlag {
    hip: Arc<HipDevice>,
    address: NonNull<c_void>,
}

// SAFETY: The flag is an opaque allocation on the retained HIP device;
// all access and destruction is serialized by the owning kernel's mutex.
unsafe impl Send for StatusFlag {}

impl Drop for StatusFlag {
    fn drop(&mut self) {
        // SAFETY: This flag uniquely owns the allocation; its uses are synchronous.
        if let Err(error) = unsafe { self.hip.free(self.address.as_ptr()) } {
            tracing::error!(%error, "AMD GPU packed GetRows status release failed");
        }
    }
}

pub(crate) struct GetRows {
    geometry: Geometry,
    kernel: Arc<HipKernel>,
    device: DeviceId,
    status: Mutex<StatusFlag>,
}

impl GetRows {
    pub(crate) fn new(
        geometry: Geometry,
        kernel: Arc<HipKernel>,
        hip: Arc<HipDevice>,
        device: DeviceId,
    ) -> Result<Self> {
        let address = hip.allocate(size_of::<u32>())?;
        Ok(Self {
            geometry,
            kernel,
            device,
            status: Mutex::new(StatusFlag { hip, address }),
        })
    }
}

impl Kernel for GetRows {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([table, ids], [output]) = (inputs, outputs) else {
            return Err(invalid("bind two inputs and one writable output"));
        };
        let layout = dequantize_packed_gather::layout(
            &self.geometry.0,
            0,
            table.dtype,
            table.shape,
            ids.dtype,
            ids.shape,
            output.dtype,
            output.shape,
        )
        .map_err(invalid)?;
        table.validate()?;
        ids.validate()?;
        output.validate()?;
        if table.device != self.device
            || ids.device != self.device
            || output.device != self.device
            || !table.is_contiguous()
            || !ids.is_contiguous()
            || !output.is_contiguous()
            || output.is_absent()
            || table.is_absent()
            || (layout.lanes != 0 && ids.is_absent())
        {
            return Err(invalid(format!(
                "bind contiguous present tensors on {:?}",
                self.device
            )));
        }
        if layout.lanes == 0 {
            return Ok(());
        }
        let mut table_ptr = table.data_ptr::<c_void>();
        let mut ids_ptr = ids.data_ptr::<c_void>();
        let mut output_ptr = output.data_ptr_mut::<c_void>();
        let dst = output_ptr.addr();
        for (src, bytes) in [
            (table_ptr.addr(), table.byte_size()),
            (ids_ptr.addr(), ids.byte_size()),
        ] {
            if overlaps(src, bytes, dst, output.byte_size()) {
                return Err(invalid(
                    "output overlaps an input; bind disjoint device buffers",
                ));
            }
        }
        let flag = self
            .status
            .lock()
            .map_err(|_| invalid("index validation lock was poisoned; rebuild the session"))?;
        let mut flag_ptr = flag.address.as_ptr();
        let mut lanes = layout.lanes as u64;
        let mut width = layout.row_elements as u64;
        let mut rows = layout.rows as i64;
        let (block_width, block_bytes) = self.geometry.0.format().block();
        let mut block_width = block_width as u32;
        let mut block_bytes = block_bytes as u32;
        let mut table_is_q5 = i32::from(self.geometry.0.format() == Format::Q5_0);
        let mut ids_are_i64 = i32::from(ids.dtype == DataType::Int64);
        let mut args = [
            ptr_arg(&mut table_ptr),
            ptr_arg(&mut ids_ptr),
            ptr_arg(&mut output_ptr),
            ptr_arg(&mut lanes),
            ptr_arg(&mut width),
            ptr_arg(&mut rows),
            ptr_arg(&mut block_width),
            ptr_arg(&mut block_bytes),
            ptr_arg(&mut table_is_q5),
            ptr_arg(&mut ids_are_i64),
            ptr_arg(&mut flag_ptr),
        ];
        let blocks = layout
            .lanes
            .div_ceil(THREADS as usize)
            .min((u32::MAX / THREADS) as usize) as u32;
        let mut failed = 0_u32;
        // SAFETY: Device extents are validated, input/output borrows cover the
        // synchronized launch, and this invocation exclusively owns the flag.
        unsafe {
            flag.hip.copy(
                std::ptr::from_ref(&failed).cast(),
                flag_ptr,
                size_of::<u32>(),
                CopyKind::HostToDevice,
            )?;
            self.kernel.launch(blocks, THREADS, &mut args)?;
            flag.hip.copy(
                flag_ptr,
                std::ptr::from_mut(&mut failed).cast(),
                size_of::<u32>(),
                CopyKind::DeviceToHost,
            )?;
        }

        if failed != 0 {
            return Err(EpError::InvalidTensorData {
                reason: format!(
                    "AMD GPU {} GetRows: index outside [{}, {}); supply valid embedding IDs",
                    self.geometry.0.format().name(),
                    -rows,
                    rows
                ),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_rows_admits_only_implemented_format_geometry() {
        let spec = |format, width| PackedGetRows {
            format,
            shape: vec![7, width],
            batch_dims: 0,
            output_dtype: DataType::Float32,
        };
        assert!(Geometry::from_spec(spec(Format::Q8_0, 576)).is_ok());
        assert!(Geometry::from_spec(spec(Format::Q5_0, 896)).is_ok());
        assert!(Geometry::from_spec(spec(Format::Q5_0, 897)).is_err());
        assert!(Geometry::from_spec(spec(Format::Q4K, 1024)).is_err());
        assert!(Geometry::from_spec(spec(Format::Q5_1, 896)).is_err());
    }
}
