//! Reuse an exact-shape Rust kernel across runtime geometry changes.

use std::sync::Mutex;

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};

pub(super) fn prepare<F>(name: &'static str, compile: F) -> Box<dyn Kernel>
where
    F: Fn(&[Vec<usize>]) -> Result<Box<dyn Kernel>> + Send + 'static,
{
    prepare_mapped(name, &[], compile)
}

pub(super) fn prepare_mapped<F>(
    name: &'static str,
    mapped_slots: &'static [usize],
    compile: F,
) -> Box<dyn Kernel>
where
    F: Fn(&[Vec<usize>]) -> Result<Box<dyn Kernel>> + Send + 'static,
{
    Box::new(RuntimeGeometry {
        name,
        mapped_slots,
        compile,
        constants: Vec::new(),
        cache: Mutex::new(None),
    })
}

type GeometryKernel = (Vec<Vec<usize>>, Box<dyn Kernel>);

struct RuntimeGeometry<F> {
    name: &'static str,
    mapped_slots: &'static [usize],
    compile: F,
    constants: Vec<bool>,
    cache: Mutex<Option<GeometryKernel>>,
}

impl<F> Kernel for RuntimeGeometry<F>
where
    F: Fn(&[Vec<usize>]) -> Result<Box<dyn Kernel>> + Send + 'static,
{
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.constants = constants.to_vec();
        if let Ok(cache) = self.cache.get_mut() {
            *cache = None;
        }
    }

    fn mapped_input_slots(&self) -> &[usize] {
        self.mapped_slots
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let mut cache = self.cache.lock().map_err(|_| {
            EpError::KernelFailed(format!("ML Drift {} shape cache is poisoned", self.name))
        })?;
        if let Some((_, kernel)) = cache.as_ref().filter(|(shapes, _)| {
            shapes
                .iter()
                .map(Vec::as_slice)
                .eq(inputs.iter().map(|input| input.shape))
        }) {
            return kernel.execute(inputs, outputs);
        }
        let shapes = inputs
            .iter()
            .map(|input| input.shape.to_vec())
            .collect::<Vec<_>>();
        let mut kernel = (self.compile)(&shapes)?;
        kernel.set_constant_inputs(&self.constants);
        cache.insert((shapes, kernel)).1.execute(inputs, outputs)
    }
}
