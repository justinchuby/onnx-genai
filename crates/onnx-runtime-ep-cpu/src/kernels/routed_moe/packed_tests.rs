use super::*;
use crate::kernels::testutil::{Owned, PreparedTestKernel, Repacked};
use onnx_runtime_ep_api::{DevicePtrMut, WorkspaceRequirement};
use onnx_runtime_ir::{
    DeviceId, NodeId,
    dequantize_packed::{Format, Metadata},
};

fn fixture(packed: [bool; 2]) -> (RoutedMoe, [Owned; 8]) {
    let (e, h, i, t) = (3, 32, 32, 2);
    let mut f = std::array::from_fn(|_| Owned::u8(&[0], &[]));
    f[0] = Owned::f32(&[t, h], &vec![0.13; t * h]);
    f[1] = Owned::f32(&[t, e], &[1., 1., 2., 2., -20., 1.]);
    let mut encodings = Vec::new();
    for (p, (n, d)) in [(2 * i, h), (h, i)].into_iter().enumerate() {
        let slot = 2 + 3 * p;
        if packed[p] {
            let format = if p == 0 { Format::Q4_0 } else { Format::Q8_0 };
            let mut node = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
            node.attributes
                .insert("format".into(), Attribute::String(format.name().into()));
            node.attributes.insert(
                "shape".into(),
                Attribute::Ints(vec![e as i64, n as i64, d as i64]),
            );
            let m = Metadata::from_node(&node).unwrap();
            f[slot] = Owned::u8(&[m.packed_bytes()], &vec![0x11; m.packed_bytes()]);
            encodings.push(BankFormat::Packed(m));
        } else {
            f[slot] = Owned::u8(&[e, n, d / 2], &vec![0x88; e * n * d / 2]);
            f[slot + 1] = Owned::f32(&[e, n, d / 2], &vec![0.125; e * n * d / 2]);
            f[slot + 2] = Owned::u8(
                &[e, n, (d / 2).div_ceil(2)],
                &vec![0x77; e * n * (d / 2).div_ceil(2)],
            );
            encodings.push(BankFormat::Affine { block: 2, zero: 7 });
        }
    }
    let mut encodings = encodings.into_iter();
    (
        RoutedMoe {
            k: 2,
            alpha: 1.3,
            beta: 0.2,
            limit: 7.,
            first: encodings.next().unwrap(),
            down: encodings.next().unwrap(),
        },
        f,
    )
}
fn views<'a>(f: &'a [Owned; 8], packed: [bool; 2]) -> Vec<TensorView<'a>> {
    let mut v = f.iter().map(Owned::view).collect::<Vec<_>>();
    for (p, &packed) in packed.iter().enumerate() {
        if packed {
            v[3 + 3 * p] = TensorView::absent(DataType::Undefined);
            v[4 + 3 * p] = TensorView::absent(DataType::Undefined);
        }
    }
    v
}
fn requirement(k: &RoutedMoe, inputs: &[TensorView], out: &TensorMut) -> WorkspaceRequirement {
    let metadata = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
        .collect::<Vec<_>>();
    let facts = [OutputMetadata::from_view(out)];
    assert!(matches!(
        k.workspace_requirement(&metadata, &facts).unwrap(),
        WorkspacePreparation::Deferred
    ));
    k.workspace_requirement_for_execution(
        inputs,
        std::slice::from_ref(out),
        &metadata,
        &facts,
        Some(WorkspacePreparation::Deferred),
    )
    .unwrap()
    .require_ready()
    .unwrap()
}
fn bits(v: Vec<f32>) -> Vec<u32> {
    v.into_iter().map(f32::to_bits).collect()
}

#[test]
fn packed_and_mixed_rows_use_exact_arena_and_refuse_before_all_source_reads() {
    for packed in [[true, true], [true, false], [false, true]] {
        let (k, f) = fixture(packed);
        let mut expected = Owned::zeros_f32(&[2, 32]);
        k.execute_prepared(&views(&f, packed), &mut [expected.view_mut()])
            .unwrap();
        for mode in 0..6 {
            let x = Repacked::new(&f[0], mode);
            let router = Repacked::new(&f[1], mode);
            let mut inputs = views(&f, packed);
            inputs[0] = x.view();
            inputs[1] = router.view();
            let mut out = Owned::f32(&[2, 32], &[123.; 64]);
            let req = requirement(&k, &inputs, &out.view_mut());
            let floats = 100 + if matches!(mode, 0 | 1 | 5) { 0 } else { 35 };
            assert_eq!(
                req.bytes,
                ((floats * 4usize).next_multiple_of(align_of::<usize>()) + 3 * size_of::<usize>())
                    as u64
            );
            k.execute_prepared(&inputs, &mut [out.view_mut()]).unwrap();
            assert_eq!(bits(out.to_f32()), bits(expected.to_f32()));
            out = Owned::f32(&[2, 32], &[123.; 64]);
            for input in &mut inputs {
                if !input.is_absent() {
                    input.data =
                        DevicePtr((16 + usize::from(mode == 4)) as *const std::ffi::c_void);
                }
            }
            let req = requirement(&k, &inputs, &out.view_mut());
            let mut memory = vec![0xaaaaaaaaaaaaaaaau128; (req.bytes as usize).div_ceil(16) + 1];
            let ptr = memory.as_mut_ptr().cast::<u8>();
            for lane in [
                None,
                Some(WorkspaceView::new(
                    DevicePtrMut(ptr.cast()),
                    req.bytes as usize - 1,
                )),
                Some(WorkspaceView::new(
                    DevicePtrMut(unsafe { ptr.add(1).cast() }),
                    req.bytes as usize,
                )),
            ] {
                assert!(
                    k.execute_with_workspace(&inputs, &mut [out.view_mut()], lane)
                        .is_err()
                );
                assert_eq!(out.to_f32(), [123.; 64]);
                assert!(memory.iter().all(|&v| v == 0xaaaaaaaaaaaaaaaau128));
            }
        }
    }
}

#[test]
fn packed_and_mixed_output_staging_protects_every_present_source_and_padding() {
    for packed in [[true, true], [true, false], [false, true]] {
        let (k, f) = fixture(packed);
        let original = views(&f, packed);
        let mut expected = Owned::zeros_f32(&[2, 32]);
        k.execute_prepared(&original, &mut [expected.view_mut()])
            .unwrap();
        for source in 0..8 {
            if original[source].is_absent() {
                continue;
            }
            for destination in [8usize, 16, 24] {
                let mut memory = vec![
                    0xccccccccccccccccccccccccccccccccu128;
                    (f[source].bytes.len() + 384).div_ceil(16)
                ];
                let ptr = memory.as_mut_ptr().cast::<u8>();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        f[source].bytes.as_ptr(),
                        ptr.add(16),
                        f[source].bytes.len(),
                    );
                }
                let before = unsafe { std::slice::from_raw_parts(ptr, memory.len() * 16) }.to_vec();
                let mut inputs = views(&f, packed);
                inputs[source].data = DevicePtr(unsafe { ptr.add(16).cast() });
                let mut out = TensorMut::new(
                    DevicePtrMut(unsafe { ptr.add(destination).cast() }),
                    DataType::Float32,
                    &[2, 32],
                    &[32, 1],
                    DeviceId::cpu(),
                );
                k.execute_prepared(&inputs, std::slice::from_mut(&mut out))
                    .unwrap();
                let after = unsafe { std::slice::from_raw_parts(ptr, memory.len() * 16) };
                let got = after[destination..destination + 256]
                    .chunks_exact(4)
                    .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
                    .collect();
                assert_eq!(
                    bits(got),
                    bits(expected.to_f32()),
                    "{packed:?} source={source} destination={destination}"
                );
                for index in 0..after.len() {
                    if !(destination..destination + 256).contains(&index) {
                        assert_eq!(after[index], before[index]);
                    }
                }
            }
        }
    }
}

#[test]
fn packed_banks_reject_conflicting_slots_and_strides_with_projection_context() {
    let (k, f) = fixture([true, true]);
    let mut out = Owned::f32(&[2, 32], &[123.; 64]);
    for bank in 0..2 {
        let mut inputs = views(&f, [true, true]);
        inputs[3 + 3 * bank] = f[0].view();
        let metadata = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
            .collect::<Vec<_>>();
        let e = k
            .workspace_requirement(&metadata, &[OutputMetadata::from_view(&out.view_mut())])
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(if bank == 0 {
                "first expert bank"
            } else {
                "down expert bank"
            }) && e.contains("absent"),
            "{e}"
        );
        let storage = Repacked::new(&f[2 + 3 * bank], 2);
        let mut inputs = views(&f, [true, true]);
        inputs[2 + 3 * bank] = storage.view();
        assert!(!k.supports_strided_input(2 + 3 * bank));
        let e = k
            .execute_prepared(&inputs, &mut [out.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(e.contains("contiguous"), "{e}");
        assert_eq!(out.to_f32(), [123.; 64]);
    }
}
