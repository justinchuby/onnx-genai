//! A v1 executable whose complete device state is exclusively moved by Session.

use super::{
    Api, Buffer, Device, Dispatch, Result,
    builder::{Builder, Executable, Value},
    ffi, invalid,
};

pub(crate) struct SessionGraph {
    executable: Executable,
    output: Buffer<'static>,
    device: Device,
    output_bytes: usize,
}

// SAFETY: the constructor checks the native thread-transfer contract. Every
// child and Rc reference is confined to this non-clonable object. The device
// and all children move together and execution requires exclusive access.
unsafe impl Send for SessionGraph {}

impl SessionGraph {
    pub(crate) fn prepare(
        api: &Api,
        output_bytes: usize,
        build: impl FnOnce(&mut Builder) -> Result<Value>,
    ) -> Result<Option<Self>> {
        let device = Device::open_device(api.clone(), 0)?;
        let required = ffi::NXRT_DRIFT_FFI_THREAD_TRANSFER
            | ffi::NXRT_DRIFT_FFI_HOST_VISIBLE
            | ffi::NXRT_DRIFT_FFI_IMPORT_HOST;
        if device.info()?.capabilities & u64::from(required) != u64::from(required) {
            return Ok(None);
        }
        let mut builder = device.builder()?;
        let output = build(&mut builder)?;
        let executable = builder.compile(&[output])?;
        let output = device.allocate(output_bytes, true)?;
        Ok(Some(Self {
            executable,
            output,
            device,
            output_bytes,
        }))
    }

    pub(crate) fn run(&mut self, inputs: &[&[u8]]) -> Result<()> {
        let buffers = inputs
            .iter()
            .map(|input| self.device.import(input))
            .collect::<Result<Vec<_>>>()?;
        let spans = buffers
            .iter()
            .zip(inputs)
            .map(|(buffer, bytes)| buffer.span(0..bytes.len()))
            .collect::<Result<Vec<_>>>()?;
        self.device.execute(&[Dispatch {
            executable: &self.executable,
            inputs: &spans,
            outputs: &[self.output.span(0..self.output_bytes)?],
        }])
    }

    pub(crate) fn read_output(&mut self, destination: &mut [u8]) -> Result<()> {
        if destination.len() != self.output_bytes {
            return Err(invalid(format!(
                "output has {} bytes, expected {}",
                destination.len(),
                self.output_bytes
            )));
        }
        destination.copy_from_slice(self.output.host_bytes()?);
        Ok(())
    }
}
