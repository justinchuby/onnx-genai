//! Descriptor-only QMoE sources; all non-borrowed payloads share one operation loan.
use super::super::{
    decoded_projection::ProjectionScratch, packed_bytes::PackedByteSource,
    projection_input::ProjectionInput,
};
use super::error;
use onnx_runtime_ep_api::{Result, TensorMetadata, TensorView};
use onnx_runtime_ir::DataType;
use std::alloc::Layout;

pub(super) const COUNT: usize = 15;
const NAMES: [&str; COUNT] = [
    "input",
    "router_probs",
    "fc1_experts_weights",
    "fc1_scales",
    "fc1_experts_bias",
    "fc2_experts_weights",
    "fc2_scales",
    "fc2_experts_bias",
    "fc3_experts_weights",
    "fc3_scales",
    "fc3_experts_bias",
    "fc1_zero_points",
    "fc2_zero_points",
    "fc3_zero_points",
    "router_weights",
];
enum Source<'a> {
    Float(ProjectionInput<'a>),
    Bytes(PackedByteSource<'a>),
}
#[derive(Clone, Copy)]
enum Value<'a> {
    Float(&'a [f32]),
    Bytes(&'a [u8]),
}
pub(super) struct Inputs<'a> {
    sources: [Option<Source<'a>>; COUNT],
}
pub(super) enum Bank {
    First,
    Second,
    Third,
}
pub(super) struct BankValues<'a> {
    pub(super) packed: &'a [u8],
    pub(super) scales: &'a [f32],
    pub(super) zero_points: Option<&'a [u8]>,
}
pub(super) struct Values<'a> {
    values: [Option<Value<'a>>; COUNT],
}
impl<'a> Inputs<'a> {
    pub(super) fn new(inputs: &'a [TensorView<'a>]) -> Result<Self> {
        let mut sources = std::array::from_fn(|_| None);
        for (slot, source) in sources.iter_mut().enumerate() {
            let view = inputs.get(slot).filter(|view| !view.is_absent());
            let Some(view) = view else {
                if matches!(slot, 0 | 1 | 2 | 3 | 5 | 6) {
                    return Err(error(format!(
                        "required input {slot} ('{}') has no readable view; bind Host storage before workspace preparation",
                        NAMES[slot]
                    )));
                }
                continue;
            };
            let bytes = matches!(slot, 2 | 5 | 8 | 11 | 12 | 13);
            let expected = if bytes {
                DataType::Uint8
            } else {
                DataType::Float32
            };
            if view.dtype != expected {
                return Err(error(format!(
                    "input {slot} ('{}') requires {expected:?}, got {:?}; bind the declared QMoE operand type",
                    NAMES[slot], view.dtype
                )));
            }
            *source = Some(if bytes {
                Source::Bytes(PackedByteSource::full("QMoE", view)?)
            } else {
                Source::Float(ProjectionInput::new("QMoE", NAMES[slot], view)?)
            });
        }
        Ok(Self { sources })
    }
    pub(super) fn check_metadata(inputs: &[TensorView], metadata: &[TensorMetadata]) -> Result<()> {
        for (slot, name) in NAMES.iter().enumerate() {
            let actual = inputs.get(slot).filter(|view| !view.is_absent());
            let declared = metadata.get(slot).filter(|value| value.present);
            if actual.map(|view| (view.dtype, view.shape))
                != declared.map(|value| (value.dtype, value.shape))
            {
                return Err(error(format!(
                    "input {slot} ('{name}') differs from prepared metadata; refresh workspace for the current operand bindings"
                )));
            }
        }
        Ok(())
    }
    pub(super) fn layouts(&self, empty: bool) -> Result<[Layout; COUNT]> {
        let mut layouts = [Layout::new::<()>(); COUNT];
        for (slot, (layout, source)) in layouts.iter_mut().zip(&self.sources).enumerate() {
            let elements = if empty {
                0
            } else {
                match source {
                    Some(Source::Float(source)) => source.staging_elements(),
                    Some(Source::Bytes(source)) => source.copy_bytes().div_ceil(4),
                    None => 0,
                }
            };
            *layout = Layout::array::<f32>(elements).map_err(|_| error(format!("input {slot} ('{}') snapshot exceeds addressable workspace; reduce operand dimensions", NAMES[slot])))?;
        }
        Ok(layouts)
    }
    /// Read only after the complete operation layout has been admitted and
    /// bound; each lane must match this descriptor's prepared snapshot layout.
    pub(super) fn read<'b>(
        &'b self,
        lanes: &'b mut [ProjectionScratch<'_>; COUNT],
    ) -> Result<Values<'b>> {
        let mut values = [None; COUNT];
        for ((value, source), lane) in values.iter_mut().zip(&self.sources).zip(lanes) {
            *value = match source {
                Some(Source::Float(source)) => Some(Value::Float(source.read(lane)?)),
                Some(Source::Bytes(source)) => Some(Value::Bytes(source.read(lane)?)),
                None => None,
            };
        }
        Ok(Values { values })
    }
}
impl<'a> Values<'a> {
    pub(super) fn bank(&self, bank: Bank) -> Result<BankValues<'a>> {
        let (packed, scales, zeros) = match bank {
            Bank::First => (2, 3, 11),
            Bank::Second => (5, 6, 12),
            Bank::Third => (8, 9, 13),
        };
        Ok(BankValues {
            packed: self.bytes(packed)?,
            scales: self.floats(scales)?,
            zero_points: self.optional_bytes(zeros)?,
        })
    }

    pub(super) fn floats(&self, slot: usize) -> Result<&'a [f32]> {
        self.optional_floats(slot)?.ok_or_else(|| {
            error(format!(
                "required floating input {slot} ('{}') is absent; bind the declared operand",
                NAMES[slot]
            ))
        })
    }
    pub(super) fn optional_floats(&self, slot: usize) -> Result<Option<&'a [f32]>> {
        match self.values[slot] {
            None => Ok(None),
            Some(Value::Float(values)) => Ok(Some(values)),
            Some(Value::Bytes(_)) => Err(error(format!(
                "input {slot} ('{}') has packed storage where Float32 is required; correct the QMoE operand binding",
                NAMES[slot]
            ))),
        }
    }
    pub(super) fn bytes(&self, slot: usize) -> Result<&'a [u8]> {
        self.optional_bytes(slot)?.ok_or_else(|| {
            error(format!(
                "required packed input {slot} ('{}') is absent; bind the declared operand",
                NAMES[slot]
            ))
        })
    }
    pub(super) fn optional_bytes(&self, slot: usize) -> Result<Option<&'a [u8]>> {
        match self.values[slot] {
            None => Ok(None),
            Some(Value::Bytes(values)) => Ok(Some(values)),
            Some(Value::Float(_)) => Err(error(format!(
                "input {slot} ('{}') has Float32 storage where packed bytes are required; correct the QMoE operand binding",
                NAMES[slot]
            ))),
        }
    }
}
