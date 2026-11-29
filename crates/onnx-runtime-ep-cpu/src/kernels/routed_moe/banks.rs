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
/// Tile rows are either direct immutable input loans or already admitted dense
/// snapshots/activations. Occurrence IDs are local to this tile.
pub(super) enum TileRows<'a, 'input> {
    Borrowed {
        rows: &'a super::Rows<'input>,
        start: usize,
        width: usize,
    },
    Dense {
        values: &'a [f32],
        width: usize,
    },
}
impl TileRows<'_, '_> {
    fn width(&self) -> usize {
        match self {
            Self::Borrowed { width, .. } | Self::Dense { width, .. } => *width,
        }
    }
    pub(super) fn get(&self, index: usize) -> Result<&[f32]> {
        match self {
            Self::Borrowed { rows, start, .. } => rows.borrowed_row(start + index),
            Self::Dense { values, width } => Ok(&values[index * width..(index + 1) * width]),
        }
    }
}
pub(super) trait Dot {
    fn dot(&self, row: usize, x: &[f32], scratch: &mut [f32; 256]) -> f32;
    fn dot_many(
        &self,
        row: usize,
        rows: &TileRows<'_, '_>,
        occurrences: &[usize],
        sums: &mut [f32],
        scratch: &mut [f32; 256],
    ) -> Result<()> {
        // The caller's admitted tile sums cover every active occurrence.
        let sums = &mut sums[..occurrences.len()];
        for (&index, sum) in occurrences.iter().zip(sums) {
            *sum = self.dot(row, rows.get(index)?, scratch);
        }
        Ok(())
    }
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
    fn dot_many(
        &self,
        row: usize,
        rows: &TileRows<'_, '_>,
        occurrences: &[usize],
        sums: &mut [f32],
        scratch: &mut [f32; 256],
    ) -> Result<()> {
        let sums = &mut sums[..occurrences.len()];
        if occurrences.len() == 1 {
            sums[0] = self.dot(row, rows.get(occurrences[0])?, scratch);
            return Ok(());
        }
        sums.fill(0.0);
        let width = self.block_width();
        for block in 0..rows.width() / width {
            let weights = self.decode_block(row, block, scratch);
            let offset = block * width;
            for (&index, sum) in occurrences.iter().zip(sums.iter_mut()) {
                for (&a, &weight) in rows.get(index)?[offset..offset + width].iter().zip(weights) {
                    *sum += a * weight;
                }
            }
        }
        Ok(())
    }
}
