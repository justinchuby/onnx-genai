//! Shared ONNX `Conv` dtype contracts.

use crate::DataType;

/// Schema boundary used when advertising kernels through schema-governed ABIs.
///
/// Standalone execution may accept supported dtypes on earlier revisions when
/// their operator semantics are unchanged.
pub const SCHEMA_BF16_SINCE_OPSET: u64 = 22;
pub const SCHEMA_PRE_BF16_DTYPES: &[DataType] = &[DataType::Float32, DataType::Float16];
pub const DTYPES: &[DataType] = &[DataType::Float32, DataType::Float16, DataType::BFloat16];

/// Explicit two-dimensional transposed convolution with unit dilation.
#[derive(Clone, Copy, Debug)]
pub struct Transpose2d {
    pub strides: [i32; 2],
    pub pads: [i32; 4],
    pub output_padding: [i32; 2],
    pub group: usize,
    kernel: Option<[i32; 2]>,
}

impl Transpose2d {
    pub fn parse(node: &crate::Node) -> Result<Self, &'static str> {
        if node.op_type != "ConvTranspose" || !node.is_default_domain() {
            return Err("expected the standard ConvTranspose operator");
        }
        let mut spec = Self {
            strides: [1, 1],
            pads: [0; 4],
            output_padding: [0; 2],
            group: 1,
            kernel: None,
        };
        for (key, value) in &node.attributes {
            match key.as_str() {
                "auto_pad" if value.as_str() == Some("NOTSET") => {}
                "dilations" if value.as_ints() == Some(&[1, 1]) => {}
                "kernel_shape" => spec.kernel = Some(spatial_values(value, 1)?),
                "strides" => spec.strides = spatial_values(value, 1)?,
                "pads" => spec.pads = spatial_values(value, 0)?,
                "output_padding" => spec.output_padding = spatial_values(value, 0)?,
                "group" => {
                    spec.group = value
                        .as_int()
                        .and_then(|value| usize::try_from(value).ok())
                        .filter(|&value| value > 0)
                        .ok_or("ConvTranspose group must be positive")?
                }
                _ => {
                    return Err(
                        "ConvTranspose requires explicit padding, unit dilation, and inferred output shape",
                    );
                }
            }
        }
        if spec
            .output_padding
            .iter()
            .zip(spec.strides)
            .any(|(&padding, stride)| padding >= stride)
        {
            return Err("ConvTranspose output padding must be smaller than stride");
        }
        Ok(spec)
    }

    pub fn output_shape(
        self,
        input: &[usize],
        weights: &[usize],
    ) -> Result<[usize; 4], &'static str> {
        let [batch, channels, height, width] = *input else {
            return Err("ConvTranspose input must be rank-four NCHW");
        };
        let [expected_channels, per_group, kh, kw] = *weights else {
            return Err("ConvTranspose weights must be rank four");
        };
        if channels != expected_channels || !channels.is_multiple_of(self.group) {
            return Err(
                "ConvTranspose input channels must match weights and be divisible by group",
            );
        }
        if self
            .kernel
            .is_some_and(|kernel| kernel.map(|x| x as usize) != [kh, kw])
        {
            return Err("ConvTranspose kernel_shape differs from the weights");
        }
        let filters = per_group
            .checked_mul(self.group)
            .ok_or("ConvTranspose filter count overflows")?;
        let mut out = [batch, filters, 0, 0];
        for (axis, (input, kernel)) in [height, width].into_iter().zip([kh, kw]).enumerate() {
            let extent = (input as i128 - 1) * i128::from(self.strides[axis])
                + kernel as i128
                + i128::from(self.output_padding[axis])
                - i128::from(self.pads[axis])
                - i128::from(self.pads[axis + 2]);
            out[axis + 2] =
                usize::try_from(extent).map_err(|_| "ConvTranspose spatial extent is invalid")?;
        }
        Ok(out)
    }
}

fn spatial_values<const N: usize>(
    value: &crate::Attribute,
    minimum: i32,
) -> Result<[i32; N], &'static str> {
    let input: &[i64; N] = value
        .as_ints()
        .and_then(|values| values.try_into().ok())
        .ok_or("ConvTranspose spatial attribute has the wrong rank")?;
    let mut output = [0; N];
    for (dst, &src) in output.iter_mut().zip(input) {
        *dst = i32::try_from(src)
            .ok()
            .filter(|&value| value >= minimum)
            .ok_or("ConvTranspose spatial attribute exceeds the supported integer range")?;
    }
    Ok(output)
}
