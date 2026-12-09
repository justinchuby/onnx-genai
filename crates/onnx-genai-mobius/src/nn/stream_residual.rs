//! Group-normalized stream mixing and gated residual injection.
//! Equations follow Qwen4 HF 08641c5; source scale convention is explicit.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleConvention {
    Effective,
    OffsetOne,
}

fn layout(op: &OpBuilder<'_>, value: &Value, width: usize) -> Result<(DataType, usize)> {
    let info = op.type_info(value)?.ok_or_else(|| invalid("stream input requires known rank, dtype and final width; declare its task input contract"))?;
    compute_dtype(info.dtype)?;
    if info.rank() == 0 || info.shape.last().and_then(|d| d.as_const()) != i64::try_from(width).ok()
    {
        return Err(invalid(format!(
            "stream input must have positive rank and final width {width}; got {:?}",
            info.shape
        )));
    }
    Ok((info.dtype, info.rank()))
}
fn split_last(op: &mut OpBuilder<'_>, value: &Value, groups: usize, width: usize) -> Result<Value> {
    let shape = op.shape(value)?;
    let prefix = op.onnx(
        "Slice",
        &[(&shape).into(), Input::Ints(&[0]), Input::Ints(&[-1])],
        &[],
    )?;
    let tail = [
        i64::try_from(groups).map_err(|_| invalid("stream count exceeds int64"))?,
        i64::try_from(width).map_err(|_| invalid("stream width exceeds int64"))?,
    ];
    let shape = op.onnx(
        "Concat",
        &[(&prefix).into(), Input::Ints(&tail)],
        &[("axis", Attribute::Int(0))],
    )?;
    op.reshape(value, &shape)
}
fn divide_count(
    op: &mut OpBuilder<'_>,
    value: &Value,
    count: usize,
    dtype: DataType,
) -> Result<Value> {
    let float = op.cast(value, DataType::Float32)?;
    let result = op.onnx("Div", &[(&float).into(), Input::F32(count as f32)], &[])?;
    op.cast(&result, dtype)
}
fn mean(op: &mut OpBuilder<'_>, value: &Value, axis: i64, keep: bool) -> Result<Value> {
    op.onnx(
        "ReduceMean",
        &[value.into(), Input::Ints(&[axis])],
        &[("keepdims", Attribute::Int(i64::from(keep)))],
    )
}

#[derive(Clone)]
pub struct GroupedRmsNorm {
    scale: Parameter,
    group_width: usize,
    epsilon: f32,
    convention: ScaleConvention,
    width: usize,
}
impl GroupedRmsNorm {
    pub fn new(
        scale: Parameter,
        group_width: usize,
        epsilon: f32,
        convention: ScaleConvention,
    ) -> Result<Self> {
        scale.validate_geometry()?;
        let shape = &scale.binding().logical_shape;
        let width = match shape.as_slice() {
            [width] => *width,
            [groups, width] if *width == group_width => groups
                .checked_mul(*width)
                .ok_or_else(|| invalid("grouped RMS scale element count overflows usize"))?,
            _ => {
                return Err(invalid(
                    "grouped RMS scale requires original [width] or [groups,group_width] geometry",
                ));
            }
        };
        if width == 0
            || group_width == 0
            || !width.is_multiple_of(group_width)
            || !epsilon.is_finite()
            || epsilon <= 0.
            || i64::try_from(width).is_err()
        {
            return Err(invalid(
                "grouped RMS scale requires positive INT64 width divisible by group_width and positive finite epsilon",
            ));
        }
        Ok(Self {
            scale,
            group_width,
            epsilon,
            convention,
            width,
        })
    }
}
impl Module for GroupedRmsNorm {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        let (dtype, rank) = layout(op, &input, self.width)?;
        let groups = (self.width / self.group_width) as i64;
        let width = self.group_width as i64;
        let mut grouped_shape = vec![0; rank - 1];
        grouped_shape.extend([groups, width]);
        let float = op.cast(&input, DataType::Float32)?;
        let grouped = op.reshape_to(&float, &grouped_shape)?;
        let scale = read_parameter(op, &self.scale, DataType::Float32)?;
        let scale = op.reshape_to(&scale, &[groups, width])?;
        let scale = match self.convention {
            ScaleConvention::Effective => scale,
            ScaleConvention::OffsetOne => {
                op.onnx("Add", &[(&scale).into(), Input::F32(1.)], &[])?
            }
        };
        let normalized = op.onnx(
            "RMSNormalization",
            &[(&grouped).into(), (&scale).into()],
            &[
                ("axis", Attribute::Int(-1)),
                ("epsilon", Attribute::Float(self.epsilon)),
            ],
        )?;
        let mut flat_shape = vec![0; rank - 1];
        flat_shape.push(self.width as i64);
        let output = op.reshape_to(&normalized, &flat_shape)?;
        op.cast(&output, dtype)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StreamGeometry {
    streams: usize,
    hidden: usize,
    lowrank: usize,
    width: usize,
}
impl StreamGeometry {
    pub fn new(streams: usize, hidden: usize, lowrank: usize) -> Result<Self> {
        let width = streams
            .checked_mul(hidden)
            .ok_or_else(|| invalid("stream count times hidden width overflowed"))?;
        if streams == 0
            || hidden == 0
            || lowrank == 0
            || i64::try_from(width).is_err()
            || i64::try_from(lowrank).is_err()
        {
            return Err(invalid(
                "stream, hidden and lowrank dimensions must be positive and fit int64",
            ));
        }
        Ok(Self {
            streams,
            hidden,
            lowrank,
            width,
        })
    }
    pub fn streams(&self) -> usize {
        self.streams
    }
    pub fn hidden(&self) -> usize {
        self.hidden
    }
    pub fn lowrank(&self) -> usize {
        self.lowrank
    }
    pub fn width(&self) -> usize {
        self.width
    }
}

#[derive(Clone)]
pub struct StreamMixer {
    geometry: StreamGeometry,
    norm: GroupedRmsNorm,
    down: StreamDown,
    up: Linear,
}
#[derive(Clone)]
enum StreamDown {
    Separate(Linear),
    Combined(Linear),
}
impl StreamDown {
    fn linear(&self) -> &Linear {
        match self {
            Self::Separate(linear) | Self::Combined(linear) => linear,
        }
    }
}
impl StreamMixer {
    pub fn new(
        geometry: StreamGeometry,
        norm: GroupedRmsNorm,
        down: Linear,
        up: Linear,
    ) -> Result<Self> {
        Self::with_projection(geometry, norm, StreamDown::Separate(down), up)
    }
    fn with_projection(
        geometry: StreamGeometry,
        norm: GroupedRmsNorm,
        down: StreamDown,
        up: Linear,
    ) -> Result<Self> {
        let rows = match &down {
            StreamDown::Separate(_) => geometry.lowrank,
            StreamDown::Combined(_) => geometry
                .lowrank
                .checked_add(geometry.streams)
                .filter(|&n| i64::try_from(n).is_ok())
                .ok_or_else(|| invalid("combined stream lowrank+inject width exceeds INT64"))?,
        };
        let linear = down.linear();
        if norm.width != geometry.width
            || norm.group_width != geometry.hidden
            || linear.input_width() != geometry.width
            || linear.output_width() != rows
            || up.input_width() != geometry.lowrank
            || up.output_width() != geometry.width
            || linear.dtype != up.dtype
            || linear.bias.is_some()
            || up.bias.is_some()
        {
            return Err(invalid(
                "stream mixer requires grouped norm [streams,hidden] and bias-free width→lowrank→width linears of one compute dtype",
            ));
        }
        Ok(Self {
            geometry,
            norm,
            down,
            up,
        })
    }
    pub fn geometry(&self) -> StreamGeometry {
        self.geometry
    }
    pub fn compute_dtype(&self) -> DataType {
        self.up.dtype
    }
    fn mix(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<(Value, Value, Option<Value>)> {
        let (dtype, _) = layout(op, &input, self.geometry.width)?;
        if dtype != self.down.linear().dtype {
            return Err(invalid(
                "stream input dtype must match its declared linear compute dtype",
            ));
        }
        let normalized = self.norm.forward(op, input)?;
        let projected = self.down.linear().forward(op, normalized.clone())?;
        let (down, injection) = match &self.down {
            StreamDown::Separate(_) => (projected, None),
            StreamDown::Combined(_) => {
                let mut parts = super::projection_views::split_last(
                    op,
                    &projected,
                    &[self.geometry.lowrank, self.geometry.streams],
                )?
                .into_iter();
                let down = parts
                    .next()
                    .ok_or_else(|| invalid("combined stream projection omitted lowrank"))?;
                let injection = parts
                    .next()
                    .ok_or_else(|| invalid("combined stream projection omitted injection"))?;
                (down, Some(injection))
            }
        };
        let down = divide_count(op, &down, self.geometry.streams, dtype)?;
        let activated = Activation::Silu.forward(op, down)?;
        let up = self.up.forward(op, activated)?;
        let gates = op.unary("Sigmoid", &up)?;
        let product = op.mul(&gates, &normalized)?;
        let product = split_last(op, &product, self.geometry.streams, self.geometry.hidden)?;
        // PyTorch half mean accumulates in FP32 and rounds once back to source dtype.
        let product = op.cast(&product, DataType::Float32)?;
        let mixed = mean(op, &product, -2, false)?;
        Ok((op.cast(&mixed, dtype)?, normalized, injection))
    }
}
impl Module for StreamMixer {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        Ok(self.mix(op, input)?.0)
    }
}

#[derive(Clone)]
pub struct GatedResidual {
    mixer: StreamMixer,
    inject: ResidualInjection,
}
#[derive(Clone)]
enum ResidualInjection {
    Separate(Linear),
    Combined,
}
pub struct ResidualInput {
    pub mixed: Value,
    pub context: ResidualContext,
}
pub struct ResidualContext {
    original: Value,
    normalized: Value,
    injection: Value,
    geometry: StreamGeometry,
    dtype: DataType,
    rank: usize,
}
impl GatedResidual {
    pub fn new(mixer: StreamMixer, inject: Linear) -> Result<Self> {
        if inject.input_width() != mixer.geometry.width
            || inject.output_width() != mixer.geometry.streams
            || inject.dtype != mixer.down.linear().dtype
            || inject.bias.is_some()
        {
            return Err(invalid(
                "residual injector must be bias-free width→streams with the mixer compute dtype",
            ));
        }
        if !matches!(mixer.down, StreamDown::Separate(_)) {
            return Err(invalid(
                "separate residual constructor requires a separate stream projection",
            ));
        }
        Ok(Self {
            mixer,
            inject: ResidualInjection::Separate(inject),
        })
    }
    /// A single original [lowrank+streams, streams*hidden] projection. Its
    /// activations are split once; source parameter geometry is never altered.
    pub fn from_combined(
        geometry: StreamGeometry,
        norm: GroupedRmsNorm,
        down_inject: Linear,
        up: Linear,
    ) -> Result<Self> {
        let mixer =
            StreamMixer::with_projection(geometry, norm, StreamDown::Combined(down_inject), up)?;
        Ok(Self {
            mixer,
            inject: ResidualInjection::Combined,
        })
    }
    pub fn geometry(&self) -> StreamGeometry {
        self.mixer.geometry
    }
    pub fn compute_dtype(&self) -> DataType {
        self.mixer.compute_dtype()
    }
}
impl Module for GatedResidual {
    type Inputs = Value;
    type Outputs = ResidualInput;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<ResidualInput> {
        let (dtype, rank) = layout(op, &input, self.mixer.geometry.width)?;
        if dtype != self.mixer.compute_dtype() {
            return Err(invalid(
                "residual input dtype differs from declared computation dtype",
            ));
        }
        let (mixed, normalized, combined) = self.mixer.mix(op, input.clone())?;
        let projected = match (&self.inject, combined) {
            (ResidualInjection::Separate(inject), None) => {
                inject.forward(op, normalized.clone())?
            }
            (ResidualInjection::Combined, Some(projected)) => projected,
            _ => {
                return Err(invalid(
                    "private residual projection/injection forms disagree",
                ));
            }
        };
        let divided = divide_count(op, &projected, self.mixer.geometry.streams, dtype)?;
        let gate = op.unary("Sigmoid", &divided)?;
        let float = op.cast(&gate, DataType::Float32)?;
        let injection = op.onnx("Mul", &[(&float).into(), Input::F32(2.)], &[])?;
        let injection = op.cast(&injection, dtype)?;
        Ok(ResidualInput {
            mixed,
            context: ResidualContext {
                original: input,
                normalized,
                injection,
                geometry: self.mixer.geometry,
                dtype,
                rank,
            },
        })
    }
}
impl ResidualContext {
    pub fn normalized(&self) -> &Value {
        &self.normalized
    }
    pub fn injection_weights(&self) -> &Value {
        &self.injection
    }
    pub fn combine(self, op: &mut OpBuilder<'_>, block: Value) -> Result<Value> {
        // Check every owned edge before committing even a constant or Shape node.
        for value in [&block, &self.original, &self.normalized, &self.injection] {
            op.type_info(value)?;
        }
        for (value, width) in [
            (&block, self.geometry.hidden),
            (&self.original, self.geometry.width),
            (&self.normalized, self.geometry.width),
            (&self.injection, self.geometry.streams),
        ] {
            if layout(op, value, width)? != (self.dtype, self.rank) {
                return Err(invalid(
                    "residual block and context must have matching rank and compute dtype; use the context from this graph and block",
                ));
            }
        }
        let original_shape = &op.type_info(&self.original)?.expect("layout checked").shape;
        for value in [&block, &self.normalized, &self.injection] {
            let shape = &op.type_info(value)?.expect("layout checked").shape;
            if shape[..self.rank - 1] != original_shape[..self.rank - 1] {
                return Err(invalid(
                    "residual block and context leading dimensions must match exactly; do not broadcast another batch or sequence into this context",
                ));
            }
        }
        let block = op.onnx("Unsqueeze", &[(&block).into(), Input::Ints(&[-2])], &[])?;
        let gate = op.onnx(
            "Unsqueeze",
            &[(&self.injection).into(), Input::Ints(&[-1])],
            &[],
        )?;
        let injection = op.mul(&block, &gate)?;
        let shape = op.shape(&self.original)?;
        let injection = op.reshape(&injection, &shape)?;
        op.add(&self.original, &injection)
    }
}
