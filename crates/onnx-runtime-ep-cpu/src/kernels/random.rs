use std::mem::MaybeUninit;
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use half::{bf16, f16};
use onnx_runtime_ep_api::random::{Distribution, Generator};
use onnx_runtime_ep_api::{
    EpError, HostKernelData, HostKernelInput, HostKernelOutput, Kernel, KernelFactory, Result,
    TensorMut, TensorView,
};
use onnx_runtime_ir::{DataType, Node};

use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, validate_host_output, write_dense,
};

#[cfg(not(miri))]
const MIN_PARALLEL_RANDOM_ELEMS: usize = 16 * 1024;
#[cfg(miri)]
const MIN_PARALLEL_RANDOM_ELEMS: usize = 32;

#[cfg(not(miri))]
const RANDOM_TASK_WORK_ELEMS: usize = 8 * 1024;
#[cfg(miri)]
const RANDOM_TASK_WORK_ELEMS: usize = 16;

#[cfg(test)]
static PARALLEL_RANDOM_NATIVE_DISPATCHES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_parallel_random_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if backend == crate::task_runtime::Backend::Native {
        PARALLEL_RANDOM_NATIVE_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

pub struct RandomFactory(pub u64);

impl KernelFactory for RandomFactory {
    fn create_node_run_state(
        &self,
        _node: &Node,
    ) -> Result<Option<Box<dyn onnx_runtime_ep_api::NodeRunState>>> {
        Ok(Some(Generator::initial_node_run_state()))
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(RandomKernel(Generator::from_node(node, self.0)?)))
    }
}

struct RandomKernel(Generator);

trait RandomElem: NumericElem + Copy + Send {
    fn from_sample(sample: f64) -> Self;
}

impl RandomElem for f16 {
    #[inline]
    fn from_sample(sample: f64) -> Self {
        f16::from_f64(sample)
    }
}

impl RandomElem for bf16 {
    #[inline]
    fn from_sample(sample: f64) -> Self {
        bf16::from_f64(sample)
    }
}

impl RandomElem for f32 {
    #[inline]
    fn from_sample(sample: f64) -> Self {
        sample as f32
    }
}

impl RandomElem for f64 {
    #[inline]
    fn from_sample(sample: f64) -> Self {
        sample
    }
}

fn fill_random<T: RandomElem>(
    distribution: Distribution,
    key: u64,
    base_counter: u64,
    dst: &mut [MaybeUninit<T>],
) {
    let count = dst.len();
    let step = distribution.words_per_sample();
    if count >= MIN_PARALLEL_RANDOM_ELEMS && crate::task_runtime::caller_has_standard_fp_mode() {
        let min_elems = RANDOM_TASK_WORK_ELEMS.clamp(1, count);
        if count / min_elems >= 2 {
            let backend = crate::task_runtime::chunk_runs_mut(dst, 1, min_elems, |start, run| {
                let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                let mut counter = base_counter.wrapping_add((start as u64).wrapping_mul(step));
                for slot in run.iter_mut() {
                    slot.write(T::from_sample(distribution.sample(key, counter)));
                    counter = counter.wrapping_add(step);
                }
            });
            record_parallel_random_dispatch(backend);
            return;
        }
    }
    let mut counter = base_counter;
    for slot in dst.iter_mut() {
        slot.write(T::from_sample(distribution.sample(key, counter)));
        counter = counter.wrapping_add(step);
    }
}

impl RandomKernel {
    fn write_typed<T: RandomElem>(&self, output: &mut TensorMut, count: usize) -> Result<()> {
        let distribution = self.0.distribution;
        if output_direct_write_eligible_typed::<T>(output, count, &[]) {
            let (key, counter) = self.0.reserve(count)?;
            // SAFETY: `output_direct_write_eligible_typed` proved aligned, contiguous
            // host storage of `count` writable `T`s; random generation reads no tensor input.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), count)
            };
            fill_random::<T>(distribution, key, counter, dst);
            return Ok(());
        }
        // Reserve staging capacity before committing RNG words so an allocation
        // failure leaves the generator counter untouched.
        let mut staged: Vec<T> = Vec::new();
        staged.try_reserve_exact(count).map_err(|_| {
            EpError::KernelFailed(format!(
                "Random: failed to allocate {count} output elements; reduce output shape"
            ))
        })?;
        let (key, counter) = self.0.reserve(count)?;
        fill_random::<T>(
            distribution,
            key,
            counter,
            &mut staged.spare_capacity_mut()[..count],
        );
        // SAFETY: `fill_random` initialized all `count` slots.
        unsafe { staged.set_len(count) };
        write_dense::<T>(output, &staged)
    }

    fn generate(&self, dtype: DataType, count: usize) -> Result<Vec<u8>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let size = dtype.byte_size();
        let total_bytes = count.checked_mul(size).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Random: output byte size overflows usize for {count} elements of {dtype:?}"
            ))
        })?;
        let mut data = Vec::new();
        data.try_reserve_exact(total_bytes).map_err(|_| {
            EpError::KernelFailed(format!(
                "Random: failed to allocate {total_bytes} output bytes; reduce output shape"
            ))
        })?;
        data.resize(total_bytes, 0);
        let (key, mut counter) = self.0.reserve(count)?;
        let distribution = self.0.distribution;
        let step = distribution.words_per_sample();
        for bytes in data.chunks_exact_mut(size) {
            let sample = distribution.sample(key, counter);
            match dtype {
                DataType::Float16 => bytes.copy_from_slice(&f16::from_f64(sample).to_le_bytes()),
                DataType::BFloat16 => bytes.copy_from_slice(&bf16::from_f64(sample).to_le_bytes()),
                DataType::Float32 => bytes.copy_from_slice(&(sample as f32).to_le_bytes()),
                DataType::Float64 => bytes.copy_from_slice(&sample.to_le_bytes()),
                _ => unreachable!("output dtype was validated"),
            }
            counter = counter.wrapping_add(step);
        }
        Ok(data)
    }
}

impl Kernel for RandomKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let count = self.0.check_output(inputs, outputs)?;
        let output = &mut outputs[0];
        validate_host_output("Random", output)?;
        if count == 0 {
            return Ok(());
        }
        #[cfg(target_endian = "big")]
        {
            return super::write_dense_bytes(output, &self.generate(output.dtype, count)?);
        }
        #[cfg(target_endian = "little")]
        match output.dtype {
            DataType::Float16 => self.write_typed::<f16>(output, count),
            DataType::BFloat16 => self.write_typed::<bf16>(output, count),
            DataType::Float32 => self.write_typed::<f32>(output, count),
            DataType::Float64 => self.write_typed::<f64>(output, count),
            other => Err(crate::dtype::unsupported_dtype("Random", other)),
        }
    }

    fn execute_managed_host(
        &self,
        inputs: &[HostKernelInput<'_>],
    ) -> Result<Vec<HostKernelOutput>> {
        let [HostKernelInput::Strings(input)] = inputs else {
            return Err(EpError::KernelFailed(
                "Random*Like: bind exactly one managed string input to supply the output shape"
                    .into(),
            ));
        };
        let (dtype, count) = self.0.host_string_output(input.shape)?;
        Ok(vec![HostKernelOutput {
            shape: input.shape.to_vec(),
            data: HostKernelData::Raw {
                dtype,
                bytes: self.generate(dtype, count)?,
            },
        }])
    }

    fn bind_node_run_state(
        &mut self,
        bind: &mut dyn FnMut(
            Arc<dyn onnx_runtime_ep_api::NodeRunState>,
        ) -> Arc<dyn onnx_runtime_ep_api::NodeRunState>,
    ) -> Result<()> {
        self.0.bind_node_run_state(bind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::{DeviceId, DevicePtrMut};
    use onnx_runtime_ir::{Attribute, NodeId, ValueId};

    #[test]
    fn random_parallel_uninit_deterministic_and_host_miri() {
        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel Random Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        let n = if cfg!(miri) { 96usize } else { 32_768usize };
        let mut node = Node::new(NodeId(0), "RandomNormal", vec![], vec![ValueId(0)]);
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![n as i64]));
        node.attributes
            .insert("seed".into(), Attribute::Float(42.0));
        node.attributes.insert("dtype".into(), Attribute::Int(1)); // Float32

        let k_par = RandomKernel(Generator::from_node(&node, 22).unwrap());
        let k_ref = RandomKernel(Generator::from_node(&node, 22).unwrap());
        let expected_bytes = k_ref.generate(DataType::Float32, n).unwrap();

        let shape = [n];
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); n];
        let mut out_mut = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let before = PARALLEL_RANDOM_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        k_par
            .execute(&[], std::slice::from_mut(&mut out_mut))
            .unwrap();
        let after = PARALLEL_RANDOM_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "Random expected Backend::Native parallel dispatch"
            );
        }
        for (i, slot) in uninit.iter().enumerate() {
            let got = unsafe { slot.assume_init() }.to_le_bytes();
            assert_eq!(got, expected_bytes[i * 4..(i + 1) * 4]);
        }

        // Reject non-host output cleanly.
        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &shape,
            &[1],
            DeviceId::cuda(0),
        );
        assert!(
            k_par
                .execute(&[], std::slice::from_mut(&mut gpu_out))
                .is_err()
        );
    }
}
