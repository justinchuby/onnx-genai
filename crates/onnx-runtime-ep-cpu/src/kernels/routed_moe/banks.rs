use super::{BankFormat, error};
use crate::kernels::{affine_bank, packed_bank};
use onnx_runtime_ep_api::{Result, TensorMetadata, TensorView};
use onnx_runtime_ir::DataType;

pub(super) fn validate_metadata(
    encoding: &BankFormat,
    slots: &[TensorMetadata<'_>],
    shape: [usize; 3],
) -> Result<()> {
    match encoding {
        BankFormat::Affine { block, zero } => affine_bank::validate_metadata(
            &slots[0],
            &slots[1],
            slots[2].present.then_some(&slots[2]),
            shape,
            *block,
            *zero,
        ),
        BankFormat::Packed(metadata) => {
            if slots[1].present || slots[2].present {
                return Err(error(
                    "GGUF banks must leave scale and zero slots absent; remove the conflicting affine inputs",
                ));
            }
            if metadata.dtype() != DataType::Float32 || metadata.shape() != shape {
                return Err(error(format!(
                    "GGUF bank logical shape {:?} must match FLOAT {:?}; bind the matching encoded projection",
                    metadata.shape(),
                    shape
                )));
            }
            if !slots[0].present {
                return Err(error("GGUF expert bank is absent; bind its encoded bytes"));
            }
            metadata
                .validate_input(slots[0].dtype, slots[0].shape)
                .map_err(error)
        }
    }
}

pub(super) enum Prepared<'a> {
    Affine(affine_bank::PreparedAffineBank<'a>),
    Packed(packed_bank::Prepared<'a>),
}
pub(super) enum Bank<'a> {
    Affine(affine_bank::AffineBank<'a>),
    Packed(packed_bank::Bank<'a>),
}
impl<'a> Prepared<'a> {
    pub(super) fn new(
        encoding: &'a BankFormat,
        slots: &'a [TensorView<'a>],
        shape: [usize; 3],
    ) -> Result<Self> {
        match encoding {
            BankFormat::Affine { block, zero } => affine_bank::AffineBank::prepare(
                &slots[0],
                &slots[1],
                (!slots[2].is_absent()).then_some(&slots[2]),
                shape,
                *block,
                *zero,
            )
            .map(Self::Affine),
            BankFormat::Packed(metadata) => {
                packed_bank::Prepared::new(super::OP, "packed expert bank", &slots[0], metadata)
                    .map(Self::Packed)
            }
        }
    }
    pub(super) fn validate(self) -> Result<Bank<'a>> {
        match self {
            Self::Affine(bank) => bank.validate().map(Bank::Affine),
            Self::Packed(bank) => Ok(Bank::Packed(bank.read())),
        }
    }
}
pub(super) trait Dot {
    fn dot(&self, row: usize, x: &[f32], scratch: &mut [f32; 256]) -> f32;
}
impl Dot for affine_bank::AffineBank<'_> {
    fn dot(&self, row: usize, x: &[f32], _: &mut [f32; 256]) -> f32 {
        self.dot(row, x)
    }
}
impl Dot for packed_bank::Bank<'_> {
    fn dot(&self, row: usize, x: &[f32], scratch: &mut [f32; 256]) -> f32 {
        self.dot(row, x, scratch)
    }
}
