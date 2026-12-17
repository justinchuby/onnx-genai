use std::borrow::Cow;
use std::mem::MaybeUninit;

use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    validate_host_output, write_dense,
};
use onnx_runtime_ep_api::packed_routed::{PackLayout, fail, pack_layout, validate};
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, packed_routed::Op};

pub(super) struct Factory;

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Native(
            Op::from_node(node).map_err(EpError::KernelFailed)?,
        )))
    }
}

struct Native(Op);

trait PackWord: NumericElem + Copy {
    fn zero() -> Self;
    fn or_bits(self, bits: u64) -> Self;
}

impl PackWord for u8 {
    #[inline]
    fn zero() -> Self {
        0
    }
    #[inline]
    fn or_bits(self, bits: u64) -> Self {
        self | (bits as u8)
    }
}

impl PackWord for u32 {
    #[inline]
    fn zero() -> Self {
        0
    }
    #[inline]
    fn or_bits(self, bits: u64) -> Self {
        self | (bits as u32)
    }
}

fn validate_pack_inputs(op: Op, l: PackLayout, x: &[u8]) -> Result<()> {
    if l.lanes == 0 {
        return Ok(());
    }
    let p = l.packing;
    for row in 0..l.lanes / l.words {
        let outer = row / l.inner;
        let inner = row % l.inner;
        for start in (0..l.count).step_by(p.group) {
            for col in (start..start + p.group.min(l.count - start)).rev() {
                let i = (outer * l.count + col) * l.inner + inner;
                let digit = u64::from(x[i]);
                if digit >= p.radix {
                    return Err(fail(
                        op,
                        format!(
                            "code X[{i}] is {digit}; codes must be less than radix {}",
                            p.radix
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn pack_into<W: PackWord>(l: PackLayout, x: &[u8], dst: &mut [MaybeUninit<W>]) {
    if l.lanes == 0 {
        return;
    }
    // Zero-initialize all lanes before OR-ing packed bit segments.
    for slot in dst.iter_mut() {
        slot.write(W::zero());
    }
    // SAFETY: every slot in `dst` was just initialized to `W::zero()`.
    let y = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<W>(), l.lanes) };
    let p = l.packing;
    for row in 0..l.lanes / l.words {
        let outer = row / l.inner;
        let inner = row % l.inner;
        for (g, start) in (0..l.count).step_by(p.group).enumerate() {
            let mut index = 0u64;
            for col in (start..start + p.group.min(l.count - start)).rev() {
                let i = (outer * l.count + col) * l.inner + inner;
                index = index * p.radix + u64::from(x[i]);
            }
            let mut bit = g * p.bits;
            let mut remaining = p.bits;
            while remaining != 0 {
                let offset = bit % l.word_bits;
                let take = remaining.min(l.word_bits - offset);
                let i = (outer * l.words + bit / l.word_bits) * l.inner + inner;
                y[i] = y[i].or_bits((index & ((1u64 << take) - 1)) << offset);
                index >>= take;
                remaining -= take;
                bit += take;
            }
        }
    }
}

fn validate_unpack_inputs<W: Copy + Into<u64>>(op: Op, l: PackLayout, x: &[W]) -> Result<()> {
    if l.lanes == 0 {
        return Ok(());
    }
    let p = l.packing;
    for row in 0..l.lanes / l.count {
        let outer = row / l.inner;
        let inner = row % l.inner;
        for (g, _start) in (0..l.count).step_by(p.group).enumerate() {
            let mut bit = g * p.bits;
            let mut index = 0u64;
            let mut used = 0;
            while used < p.bits {
                let offset = bit % l.word_bits;
                let take = (p.bits - used).min(l.word_bits - offset);
                let i = (outer * l.words + bit / l.word_bits) * l.inner + inner;
                index |= ((x[i].into() >> offset) & ((1u64 << take) - 1)) << used;
                used += take;
                bit += take;
            }
            if index >= p.limit {
                return Err(fail(
                    op,
                    format!(
                        "row {row} has invalid packed group {g}: index {index} must be less than {}",
                        p.limit
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn unpack_into<W: Copy + Into<u64>>(l: PackLayout, x: &[W], dst: &mut [MaybeUninit<u8>]) {
    if l.lanes == 0 {
        return;
    }
    let p = l.packing;
    for row in 0..l.lanes / l.count {
        let outer = row / l.inner;
        let inner = row % l.inner;
        for (g, start) in (0..l.count).step_by(p.group).enumerate() {
            let mut bit = g * p.bits;
            let mut index = 0u64;
            let mut used = 0;
            while used < p.bits {
                let offset = bit % l.word_bits;
                let take = (p.bits - used).min(l.word_bits - offset);
                let i = (outer * l.words + bit / l.word_bits) * l.inner + inner;
                index |= ((x[i].into() >> offset) & ((1u64 << take) - 1)) << used;
                used += take;
                bit += take;
            }
            for col in start..start + p.group.min(l.count - start) {
                dst[(outer * l.count + col) * l.inner + inner].write((index % p.radix) as u8);
                index /= p.radix;
            }
        }
    }
}

fn execute_pack<W: PackWord>(op: Op, x: &TensorView, y: &mut TensorMut) -> Result<()> {
    let l = pack_layout(op, x, y, None)?;
    if l.lanes == 0 {
        return Ok(());
    }
    let mut staged: Vec<W> = Vec::new();
    let direct;
    {
        let x_cow = to_dense_borrowed::<u8>(op.name(), x)?;
        // Validate every code up front so invalid digits never mutate caller output.
        validate_pack_inputs(op, l, &x_cow)?;
        let mut read_ranges = Vec::with_capacity(1);
        if let Cow::Borrowed(s) = &x_cow {
            read_ranges.push(slice_byte_range(s));
        }
        direct = output_direct_write_eligible_typed::<W>(y, l.lanes, &read_ranges);
        if direct {
            // SAFETY: `output_direct_write_eligible_typed` proved aligned, contiguous
            // host storage of `l.lanes` `W`s disjoint from borrowed reads.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(y.data_ptr_mut::<MaybeUninit<W>>(), l.lanes)
            };
            pack_into::<W>(l, &x_cow, dst);
        } else {
            staged.try_reserve_exact(l.lanes).map_err(|_| {
                fail(
                    op,
                    format!("failed to allocate {} packed output words", l.lanes),
                )
            })?;
            pack_into::<W>(l, &x_cow, &mut staged.spare_capacity_mut()[..l.lanes]);
            // SAFETY: `pack_into` initialized all `l.lanes` slots.
            unsafe { staged.set_len(l.lanes) };
        }
    }
    if direct {
        Ok(())
    } else {
        write_dense(y, &staged)
    }
}

fn execute_unpack<W: NumericElem + Copy + Into<u64>>(
    op: Op,
    l: PackLayout,
    x: &TensorView,
    y: &mut TensorMut,
) -> Result<()> {
    if l.lanes == 0 {
        return Ok(());
    }
    let mut staged: Vec<u8> = Vec::new();
    let direct;
    {
        let x_cow = to_dense_borrowed::<W>(op.name(), x)?;
        // Validate every packed group up front so invalid packed indices never mutate output.
        validate_unpack_inputs(op, l, &x_cow)?;
        let mut read_ranges = Vec::with_capacity(1);
        if let Cow::Borrowed(s) = &x_cow {
            read_ranges.push(slice_byte_range(s));
        }
        direct = output_direct_write_eligible_typed::<u8>(y, l.lanes, &read_ranges);
        if direct {
            // SAFETY: `output_direct_write_eligible_typed` proved aligned, contiguous
            // host storage of `l.lanes` `u8`s disjoint from borrowed reads.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(y.data_ptr_mut::<MaybeUninit<u8>>(), l.lanes)
            };
            unpack_into(l, &x_cow, dst);
        } else {
            staged.try_reserve_exact(l.lanes).map_err(|_| {
                fail(
                    op,
                    format!("failed to allocate {} unpacked output bytes", l.lanes),
                )
            })?;
            unpack_into(l, &x_cow, &mut staged.spare_capacity_mut()[..l.lanes]);
            // SAFETY: `unpack_into` initialized all `l.lanes` slots.
            unsafe { staged.set_len(l.lanes) };
        }
    }
    if direct {
        Ok(())
    } else {
        write_dense(y, &staged)
    }
}

impl Kernel for Native {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, x: &[TensorView], y: &mut [TensorMut]) -> Result<()> {
        let op = self.0;
        validate(op, x, y)?;
        for (slot, input) in x.iter().enumerate() {
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "{}: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        op.name(),
                        input.device
                    ),
                });
            }
        }
        validate_host_output(op.name(), &y[0])?;
        match op {
            Op::Pack(_, DataType::Uint32) => execute_pack::<u32>(op, &x[0], &mut y[0]),
            Op::Pack(_, DataType::Uint8) => execute_pack::<u8>(op, &x[0], &mut y[0]),
            Op::Pack(_, other) => Err(fail(op, format!("unsupported packed dtype {other:?}"))),
            Op::Unpack(_) => {
                let count = to_dense_borrowed::<i64>(op.name(), &x[1])?[0];
                let l = pack_layout(op, &x[0], &y[0], Some(count))?;
                if x[0].dtype == DataType::Uint32 {
                    execute_unpack::<u32>(op, l, &x[0], &mut y[0])
                } else {
                    execute_unpack::<u8>(op, l, &x[0], &mut y[0])
                }
            }
            Op::GroupedMatMul { .. } => unreachable!("registered Pack/Unpack op"),
        }
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
    use onnx_runtime_ir::{Attribute, NodeId};

    #[test]
    fn bit_packing_host_validation_uninit_transactional_and_aliased_miri() {
        // Pack 4 ternary codes (radix=3, group_size=5 -> 8-bit group, 1 byte output).
        let mut pack_node = Node::new(NodeId(0), "Pack", vec![], vec![]);
        pack_node
            .attributes
            .insert("radix".into(), Attribute::Int(3));
        pack_node
            .attributes
            .insert("group_size".into(), Attribute::Int(5));
        pack_node
            .attributes
            .insert("output_type".into(), Attribute::Int(2)); // Uint8
        let pack_k = Factory.create(&pack_node, &[]).unwrap();
        assert!(!pack_k.uses_workspace());

        let codes = Owned::u8(&[4], &[2, 1, 0, 2]);
        let mut uninit_packed = [MaybeUninit::<u8>::uninit(); 1];
        let mut out_mut = TensorMut::new(
            DevicePtrMut(uninit_packed.as_mut_ptr().cast()),
            DataType::Uint8,
            &[1],
            &[1],
            DeviceId::cpu(),
        );
        pack_k
            .execute(&[codes.view()], std::slice::from_mut(&mut out_mut))
            .unwrap();
        let packed_byte = unsafe { uninit_packed[0].assume_init() };
        assert_eq!(packed_byte, 2 + 3 + 2 * 27);

        // Invalid digit (>= radix) must not mutate caller output.
        let bad_codes = Owned::u8(&[4], &[1, 2, 3, 0]);
        let mut sentinel = Owned::u8(&[1], &[0xaa]);
        assert!(
            pack_k
                .execute(&[bad_codes.view()], &mut [sentinel.view_mut()])
                .is_err()
        );
        assert_eq!(sentinel.bytes, [0xaa]);

        // Unpack into uninitialized output + transactional invalid packed group + aliased buffer.
        let mut unpack_node = Node::new(NodeId(0), "Unpack", vec![], vec![]);
        unpack_node
            .attributes
            .insert("radix".into(), Attribute::Int(3));
        unpack_node
            .attributes
            .insert("group_size".into(), Attribute::Int(5));
        let unpack_k = Factory.create(&unpack_node, &[]).unwrap();

        let packed = Owned::u8(&[1], &[packed_byte]);
        let count = Owned::i64(&[], &[4]);
        let mut uninit_codes = [MaybeUninit::<u8>::uninit(); 4];
        let mut uout = TensorMut::new(
            DevicePtrMut(uninit_codes.as_mut_ptr().cast()),
            DataType::Uint8,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        unpack_k
            .execute(
                &[packed.view(), count.view()],
                std::slice::from_mut(&mut uout),
            )
            .unwrap();
        let got: Vec<u8> = uninit_codes
            .iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert_eq!(got, [2, 1, 0, 2]);

        // Invalid packed value (>= 3^5 = 243) must not mutate output.
        let bad_packed = Owned::u8(&[1], &[250]);
        let mut out_sentinel = Owned::u8(&[4], &[9, 9, 9, 9]);
        assert!(
            unpack_k
                .execute(
                    &[bad_packed.view(), count.view()],
                    &mut [out_sentinel.view_mut()],
                )
                .is_err()
        );
        assert_eq!(out_sentinel.bytes, [9, 9, 9, 9]);

        // Aliased pack input/output must stage safely under Stacked Borrows.
        let mut alias = [2u8, 1, 0, 2];
        let ptr = alias.as_mut_ptr();
        pack_k
            .execute(
                &[TensorView::new(
                    DevicePtr(ptr.cast()),
                    DataType::Uint8,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                )],
                &mut [TensorMut::new(
                    DevicePtrMut(ptr.cast()),
                    DataType::Uint8,
                    &[1],
                    &[1],
                    DeviceId::cpu(),
                )],
            )
            .unwrap();
        assert_eq!(alias[0], packed_byte);

        // Non-host input rejected cleanly.
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Uint8,
            &[4],
            &[1],
            DeviceId::cuda(0),
        );
        assert!(
            pack_k
                .execute(&[gpu_in], &mut [sentinel.view_mut()])
                .is_err()
        );
    }
}
