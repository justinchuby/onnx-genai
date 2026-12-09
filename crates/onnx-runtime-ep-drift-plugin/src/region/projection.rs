//! MatMul geometry and the host-side ONNX IO to Drift OHWI conversion.

use std::ffi::c_void;

use onnx_runtime_ep_api::{EpError, Result};

use super::plan::elements;

type Shape = [i32; 4];

pub(super) struct Geometry {
    pub(super) left: Shape,
    pub(super) right: Shape,
    pub(super) output: Shape,
}

impl Geometry {
    pub(super) fn new(
        geometry: [i32; 8],
        left: Shape,
        right: Shape,
        output: Shape,
    ) -> Result<Self> {
        let [batch, right_batch, rows, inner, columns, ..] = geometry;
        let invalid = || {
            EpError::KernelFailed(format!(
                "ML Drift MatMul input shapes {left:?}, {right:?} and output {output:?} disagree with batch {batch}/{right_batch}, rows {rows}, inner {inner}, and columns {columns}; use equal batches or shared weights and compatible element counts"
            ))
        };
        if right_batch != 1 && right_batch != batch {
            return Err(invalid());
        }
        let dimensions = Self {
            left: [1, batch, rows, inner],
            right: [1, right_batch, inner, columns],
            output: [1, batch, rows, columns],
        };
        for (canonical, supplied) in [
            (dimensions.left, left),
            (dimensions.right, right),
            (dimensions.output, output),
        ] {
            if elements(canonical)
                .filter(|&count| Some(count) == elements(supplied))
                .is_none()
            {
                return Err(invalid());
            }
        }
        Ok(dimensions)
    }

    pub(super) fn uses_direct_shader(&self) -> bool {
        self.left[2] <= 4 && self.left[3] <= 128 && self.output[3] <= 128
    }
}

pub(super) struct Weights<'a> {
    pub(super) source: &'a [f32],
    pub(super) input_channels: usize,
    pub(super) output_channels: usize,
}

pub(super) type FillWeights = unsafe extern "C" fn(*mut c_void, *mut f32, usize) -> i32;

/// # Safety
/// The opaque context refers to a live `Weights`, and `destination` is a
/// newly allocated, writable slice of `count` floats, disjoint from its source.
pub(super) unsafe extern "C" fn fill_ohwi(
    context: *mut c_void,
    destination: *mut f32,
    count: usize,
) -> i32 {
    // SAFETY: the binding lends the immutable context for this synchronous call.
    let Some(weights) = (unsafe { context.cast::<Weights<'_>>().as_ref() }) else {
        return -1;
    };
    if destination.is_null()
        || !destination.is_aligned()
        || count > isize::MAX as usize / size_of::<f32>()
        || weights.input_channels.checked_mul(weights.output_channels) != Some(count)
        || weights.source.len() != count
    {
        return -1;
    }
    // SAFETY: the native primitive allocated this non-overlapping extent.
    let destination = unsafe { std::slice::from_raw_parts_mut(destination, count) };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // Keep both the source and destination cache lines hot for wide projections.
        const TILE: usize = 32;
        let inputs = weights.input_channels;
        let outputs = weights.output_channels;
        for input_start in (0..inputs).step_by(TILE) {
            for output_start in (0..outputs).step_by(TILE) {
                let input_end = (input_start + TILE).min(inputs);
                let output_end = (output_start + TILE).min(outputs);
                for output in output_start..output_end {
                    let target = &mut destination[output * inputs..(output + 1) * inputs];
                    for (input, element) in target
                        .iter_mut()
                        .enumerate()
                        .take(input_end)
                        .skip(input_start)
                    {
                        *element = weights.source[input * outputs + output];
                    }
                }
            }
        }
    }));
    if outcome.is_ok() { 0 } else { -1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_ohwi_directly_across_partial_tiles() {
        let (inputs, outputs) = (33, 35);
        let source: Vec<_> = (0..inputs * outputs).map(|i| i as f32).collect();
        let mut destination = vec![f32::NAN; source.len()];
        let weights = Weights {
            source: &source,
            input_channels: inputs,
            output_channels: outputs,
        };
        let handle = std::ptr::from_ref(&weights).cast_mut().cast();
        // SAFETY: both slices are live and disjoint, and handle points at weights.
        let status = unsafe { fill_ohwi(handle, destination.as_mut_ptr(), destination.len()) };
        assert_eq!(status, 0);
        for output in 0..outputs {
            for input in 0..inputs {
                assert_eq!(
                    destination[output * inputs + input],
                    source[input * outputs + output]
                );
            }
        }
        // SAFETY: the supplied short extent is still within destination.
        assert_eq!(
            unsafe { fill_ohwi(handle, destination.as_mut_ptr(), destination.len() - 1) },
            -1
        );
    }

    #[test]
    fn validates_matrices_and_preserves_the_small_kernel_boundary() {
        let plan = Geometry::new(
            [2, 1, 4, 128, 7, 0, 0, 0],
            [1, 2, 4, 128],
            [1, 1, 128, 7],
            [1, 1, 8, 7],
        )
        .unwrap();
        assert_eq!(plan.output, [1, 2, 4, 7]);
        assert!(plan.uses_direct_shader());
        let plan = Geometry::new(
            [2, 2, 5, 128, 7, 0, 0, 0],
            [1, 2, 5, 128],
            [1, 2, 128, 7],
            [1, 2, 5, 7],
        )
        .unwrap();
        assert!(!plan.uses_direct_shader());
        assert!(
            Geometry::new(
                [2, 3, 4, 128, 7, 0, 0, 0],
                [1, 2, 4, 128],
                [1, 3, 128, 7],
                [1, 2, 4, 7],
            )
            .is_err()
        );
    }
}
