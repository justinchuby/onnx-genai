//! Resolve ONNX region layout policies into Drift's positional descriptors.

use onnx_runtime_ep_api::{EpError, Result};

type Shape = [i32; 4];

pub(crate) const SWAP_WIDTH_CHANNELS: [u32; 4] = [0, 1, 3, 2];

pub(crate) fn needs_spatial_slice(channel_step: i32, channels: i32) -> bool {
    // Reversed partial channel vectors can read padding lanes before index zero.
    channel_step < 0 && channels > 1 && channels % 4 != 0
}

pub(super) struct Slice {
    pub(super) starts: Shape,
    pub(super) ends: Shape,
    pub(super) steps: Shape,
    pub(super) output: Shape,
    pub(super) swap: bool,
}

impl Slice {
    pub(super) fn new(input: Shape, output: Shape, geometry: [i32; 8]) -> Result<Self> {
        let mut slice = Self {
            starts: [0; 4],
            ends: [0; 4],
            steps: [0; 4],
            output,
            swap: false,
        };
        for axis in 0..4 {
            let start = i64::from(geometry[axis]);
            let step = i64::from(geometry[axis + 4]);
            let count = i64::from(output[axis]);
            let extent = i64::from(input[axis]);
            let last = start + step * (count - 1);
            if count <= 0
                || step == 0
                || !(0..extent).contains(&start)
                || !(0..extent).contains(&last)
            {
                return Err(invalid(format!(
                    "Slice axis {axis} selects coordinates {start} through {last} with step {step}; use a nonempty selection inside extent {extent}"
                )));
            }
            slice.starts[axis] = start as i32;
            slice.steps[axis] = if count == 1 { 1 } else { step as i32 };
            slice.ends[axis] = if step > 0 || count == 1 {
                (last + 1) as i32
            } else if start == 0 {
                // Drift interprets a zero end as relative to the dimension.
                -input[axis]
            } else {
                start as i32
            };
        }
        // Reverse channel slices with a partial vector would let padding lanes
        // read before zero. Run the slice on a spatial axis in that case.
        slice.swap = needs_spatial_slice(slice.steps[3], output[3]);
        if slice.swap {
            for dims in [
                &mut slice.starts,
                &mut slice.ends,
                &mut slice.steps,
                &mut slice.output,
            ] {
                dims.swap(2, 3);
            }
        }
        let padded_channel = (i64::from(slice.output[3]) + 3) / 4 * 4 - 1;
        if slice.steps[3] > 0
            && padded_channel * i64::from(slice.steps[3]) + i64::from(slice.starts[3])
                > i64::from(i32::MAX)
        {
            return Err(invalid(
                "Slice channel stride exceeds padded GPU indexing; reduce the stride or extent",
            ));
        }
        Ok(slice)
    }
}

#[derive(Clone, Copy)]
pub(super) enum PadMode {
    Constant,
    Reflect,
    Edge,
    Wrap,
}

pub(super) struct Pad {
    pub(super) before: Shape,
    pub(super) after: Shape,
}

impl Pad {
    pub(super) fn new(
        mode: PadMode,
        input: Shape,
        output: Shape,
        geometry: [i32; 8],
    ) -> Result<Self> {
        let before = std::array::from_fn(|axis| geometry[axis]);
        let after = std::array::from_fn(|axis| geometry[axis + 4]);
        for axis in 0..4 {
            if before[axis] < 0
                || after[axis] < 0
                || i64::from(input[axis]) + i64::from(before[axis]) + i64::from(after[axis])
                    != i64::from(output[axis])
                || (matches!(mode, PadMode::Reflect)
                    && (before[axis] >= input[axis] || after[axis] >= input[axis]))
            {
                return Err(invalid(format!(
                    "Pad axis {axis} cannot extend input {} by {} and {} to output {}; use matching extents and reflection pads smaller than the input",
                    input[axis], before[axis], after[axis], output[axis]
                )));
            }
        }
        Ok(Self { before, after })
    }
}

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift layout: {detail}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversal_on_a_partial_channel_vector_is_sliced_as_width() {
        let resolved = Slice::new([1, 1, 2, 5], [1, 1, 2, 3], [0, 0, 0, 4, 1, 1, 1, -2]).unwrap();
        assert!(resolved.swap);
        assert_eq!(resolved.starts, [0, 0, 4, 0]);
        assert_eq!(resolved.ends, [1, 1, 4, 2]);
        assert_eq!(resolved.steps, [1, 1, -2, 1]);
        assert_eq!(resolved.output, [1, 1, 3, 2]);
        assert!(Slice::new([1, 1, 2, 5], [1, 1, 2, 4], [0, 0, 0, 4, 1, 1, 1, -2]).is_err());
    }

    #[test]
    fn pad_requires_declared_output_and_checks_reflection_extent() {
        let geometry = [0, 0, 0, 3, 0, 0, 0, 1];
        let pad = Pad::new(PadMode::Wrap, [1, 1, 1, 2], [1, 1, 1, 6], geometry).unwrap();
        assert_eq!(pad.before, [0, 0, 0, 3]);
        assert_eq!(pad.after, [0, 0, 0, 1]);
        assert!(Pad::new(PadMode::Reflect, [1, 1, 1, 2], [1, 1, 1, 6], geometry).is_err());
        assert!(Pad::new(PadMode::Edge, [1, 1, 1, 2], [1, 1, 1, 5], geometry).is_err());
    }
}
