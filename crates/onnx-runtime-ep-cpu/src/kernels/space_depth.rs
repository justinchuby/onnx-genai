//! Inverse NCHW spatial-block permutations (`SpaceToDepth` and `DepthToSpace`).

use std::borrow::Cow;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::space_depth::{Direction, Order, SpaceDepth};
use onnx_runtime_ir::{Attribute, Node};

use super::{check_arity, to_dense_bytes, view_may_overlap_output, write_dense_bytes};

const MIN_PARALLEL_SPACEDEPTH_BYTES: usize = if cfg!(miri) { 256 } else { 64 * 1024 };
const SPACEDEPTH_TASK_WORK_BYTES: usize = if cfg!(miri) { 64 } else { 16 * 1024 };

#[cfg(test)]
static PARALLEL_SPACEDEPTH_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_spacedepth_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_SPACEDEPTH_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

struct SpaceDepthKernel {
    params: SpaceDepth,
    op: String,
}

/// ORT plugin `SpaceToDepth-13` factory: preserves the plugin-mode contract
/// (always DCR, ignoring any `mode` attribute) while sharing [`SpaceDepth::output_shape`]
/// and the zero-copy parallel execution engine with [`SpaceDepthFactory`].
pub struct LegacySpaceToDepthFactory;

impl KernelFactory for LegacySpaceToDepthFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let block = node
            .attr("blocksize")
            .and_then(Attribute::as_int)
            .ok_or_else(|| EpError::KernelFailed("SpaceToDepth: blocksize is required".into()))?;
        let params = SpaceDepth::space_to_depth_dcr(block)
            .map_err(|detail| EpError::KernelFailed(format!("SpaceToDepth: {detail}")))?;
        Ok(Box::new(SpaceDepthKernel {
            params,
            op: "SpaceToDepth".into(),
        }))
    }
}

pub struct SpaceDepthFactory;

impl KernelFactory for SpaceDepthFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let params = SpaceDepth::parse(node, node.local_opset().unwrap_or(1))
            .map_err(|detail| EpError::KernelFailed(format!("{}: {detail}", node.op_type)))?;
        Ok(Box::new(SpaceDepthKernel {
            params,
            op: node.op_type.clone(),
        }))
    }
}

impl Kernel for SpaceDepthKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity(&self.op, inputs, outputs, 1, 1, 1)?;
        let input = &inputs[0];
        let output = &mut outputs[0];
        input.validate()?;
        output.validate()?;
        if !input.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "{}: input 0 is on non-host device {:?}; transfer it to CPU first",
                    self.op, input.device
                ),
            });
        }
        if !output.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "{}: output 0 is on non-host device {:?}; allocate the output on CPU",
                    self.op, output.device
                ),
            });
        }
        let output_shape = self
            .params
            .output_shape(input.shape)
            .map_err(|detail| EpError::KernelFailed(format!("{}: {detail}", self.op)))?;
        if output.dtype != input.dtype || output.shape != output_shape {
            return Err(EpError::KernelFailed(format!(
                "{}: output must have dtype {:?} and shape {output_shape:?}",
                self.op, input.dtype,
            )));
        }

        let element_size = SpaceDepth::element_bytes(input.dtype)
            .map_err(|detail| EpError::KernelFailed(format!("{}: {detail}", self.op)))?;
        if input.shape.contains(&0) {
            return Ok(());
        }
        let total_elems = onnx_runtime_ir::checked_numel(&output_shape).ok_or_else(|| {
            EpError::KernelFailed(format!("{}: output element count overflows usize", self.op))
        })?;
        let total_bytes = total_elems.checked_mul(element_size).ok_or_else(|| {
            EpError::KernelFailed(format!("{}: output byte count overflows usize", self.op))
        })?;

        let spatial: [usize; 4] = match self.params.direction {
            Direction::SpaceToDepth => input.shape.try_into().expect("rank already validated"),
            Direction::DepthToSpace => output_shape,
        };
        let block = usize::try_from(self.params.blocksize()).map_err(|_| {
            EpError::KernelFailed(format!(
                "{}: blocksize {} does not fit in usize",
                self.op,
                self.params.blocksize()
            ))
        })?;
        let order = (self.params.direction, self.params.order);

        let mut staged: Vec<u8> = Vec::new();
        let direct_out;
        {
            let disjoint = !view_may_overlap_output(input, output);
            let src_cow: Cow<'_, [u8]> = if input.is_contiguous()
                && total_bytes <= isize::MAX as usize
                && (input.data.0 as usize)
                    .checked_add(input.byte_offset)
                    .and_then(|s| s.checked_add(total_bytes))
                    .is_some()
                && disjoint
            {
                // SAFETY: validated contiguous host buffer disjoint from `output`.
                Cow::Borrowed(unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), total_bytes)
                })
            } else {
                Cow::Owned(to_dense_bytes(input)?)
            };

            direct_out = output.is_contiguous()
                && total_bytes <= isize::MAX as usize
                && (output.data.0 as usize)
                    .checked_add(output.byte_offset)
                    .and_then(|s| s.checked_add(total_bytes))
                    .is_some()
                && (disjoint || matches!(src_cow, Cow::Owned(_)));

            let dst_ptr = if direct_out {
                output.data_ptr_mut::<u8>()
            } else {
                staged.try_reserve_exact(total_bytes).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "{}: failed to allocate {total_bytes} staging bytes; reduce tensor shape",
                        self.op
                    ))
                })?;
                staged.as_mut_ptr()
            };

            // SAFETY: `src_cow` covers `total_bytes`, `dst_ptr` points to a
            // disjoint writable region of `total_bytes` bytes (need not be
            // initialized), and `permute_raw` writes every byte exactly once.
            unsafe {
                match order {
                    (Direction::SpaceToDepth, Order::Dcr) => {
                        permute_raw::<true, false>(
                            spatial,
                            block,
                            element_size,
                            src_cow.as_ptr(),
                            dst_ptr,
                            total_bytes,
                        );
                    }
                    (Direction::SpaceToDepth, Order::Crd) => {
                        permute_raw::<true, true>(
                            spatial,
                            block,
                            element_size,
                            src_cow.as_ptr(),
                            dst_ptr,
                            total_bytes,
                        );
                    }
                    (Direction::DepthToSpace, Order::Dcr) => {
                        permute_raw::<false, false>(
                            spatial,
                            block,
                            element_size,
                            src_cow.as_ptr(),
                            dst_ptr,
                            total_bytes,
                        );
                    }
                    (Direction::DepthToSpace, Order::Crd) => {
                        permute_raw::<false, true>(
                            spatial,
                            block,
                            element_size,
                            src_cow.as_ptr(),
                            dst_ptr,
                            total_bytes,
                        );
                    }
                }
                if !direct_out {
                    staged.set_len(total_bytes);
                }
            }
        }
        if direct_out {
            return Ok(());
        }
        write_dense_bytes(output, &staged)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

/// # Safety
/// `src` must cover `total_bytes`, `dst` must point to a disjoint writable
/// region of `total_bytes`, and `h`/`w` must be divisible by `block`.
unsafe fn permute_plane<const TO_DEPTH: bool, const CRD: bool>(
    c: usize,
    h: usize,
    w: usize,
    block: usize,
    element_size: usize,
    batch: usize,
    channel: usize,
    src: *const u8,
    dst: *mut u8,
) {
    let depth_h = h / block;
    let depth_w = w / block;
    let area = block * block;
    let depth_c = c * area;
    let spatial_ch_base = (batch * c + channel) * h;
    let depth_batch_base = batch * depth_c;

    for block_h in 0..block {
        for block_w in 0..block {
            let offset = block_h * block + block_w;
            let depth_channel = if CRD {
                channel * area + offset
            } else {
                offset * c + channel
            };
            let depth_plane_base = (depth_batch_base + depth_channel) * depth_h;
            for y in 0..depth_h {
                let spatial_row = (spatial_ch_base + y * block + block_h) * w + block_w;
                let depth_row = (depth_plane_base + y) * depth_w;
                for x in 0..depth_w {
                    let spatial_index = spatial_row + x * block;
                    let depth_index = depth_row + x;
                    let (src_idx, dst_idx) = if TO_DEPTH {
                        (spatial_index, depth_index)
                    } else {
                        (depth_index, spatial_index)
                    };
                    // SAFETY: disjoint validated ranges covering all elements.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.add(src_idx * element_size),
                            dst.add(dst_idx * element_size),
                            element_size,
                        );
                    }
                }
            }
        }
    }
}

/// # Safety
/// `src` and `dst` must be disjoint regions of `total_bytes`.
unsafe fn permute_raw<const TO_DEPTH: bool, const CRD: bool>(
    [n, c, h, w]: [usize; 4],
    block: usize,
    element_size: usize,
    src: *const u8,
    dst: *mut u8,
    total_bytes: usize,
) {
    let total_planes = n * c;
    if total_planes >= 2 && total_bytes >= MIN_PARALLEL_SPACEDEPTH_BYTES {
        let plane_bytes = (h * w).saturating_mul(element_size).max(1);
        let min_planes = (SPACEDEPTH_TASK_WORK_BYTES / plane_bytes).clamp(1, total_planes);
        if total_planes / min_planes >= 2 {
            let src_sync = crate::strided::SyncConstPtr(src);
            let dst_sync = crate::strided::SyncMutPtr(dst);
            let backend =
                crate::task_runtime::for_each_range(total_planes, min_planes, |start, end| {
                    let sp = src_sync.as_ptr();
                    let dp = dst_sync.as_ptr();
                    for plane in start..end {
                        let batch = plane / c;
                        let channel = plane % c;
                        // SAFETY: distinct `(batch, channel)` planes map to strictly
                        // disjoint output byte sets for all 4 (TO_DEPTH, CRD) modes.
                        unsafe {
                            permute_plane::<TO_DEPTH, CRD>(
                                c,
                                h,
                                w,
                                block,
                                element_size,
                                batch,
                                channel,
                                sp,
                                dp,
                            );
                        }
                    }
                });
            record_parallel_spacedepth_dispatch(backend);
            return;
        }
    }
    for batch in 0..n {
        for channel in 0..c {
            unsafe {
                permute_plane::<TO_DEPTH, CRD>(
                    c,
                    h,
                    w,
                    block,
                    element_size,
                    batch,
                    channel,
                    src,
                    dst,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ir::{Attribute, NodeId};

    fn kernel(op: &str, opset: i64, mode: Option<&str>) -> Box<dyn Kernel> {
        let mut node = Node::new(NodeId(0), op, vec![], vec![]);
        node.version = Some(opset);
        node.attributes
            .insert("blocksize".into(), Attribute::Int(2));
        if let Some(mode) = mode {
            node.attributes
                .insert("mode".into(), Attribute::String(mode.as_bytes().to_vec()));
        }
        SpaceDepthFactory.create(&node, &[]).unwrap()
    }

    #[test]
    fn space_to_depth_bf16_preserves_element_bits() {
        let vals: Vec<f32> = (1..=16).map(|v| v as f32).collect();
        let input = Owned::bf16(&[1, 1, 4, 4], &vals);
        let mut output = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[1, 4, 2, 2]);
        kernel("SpaceToDepth", 13, None)
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(
            output.to_bf16_as_f32(),
            vec![
                1., 3., 9., 11., 2., 4., 10., 12., 5., 7., 13., 15., 6., 8., 14., 16.
            ]
        );
    }

    #[test]
    fn rearranges_each_spatial_offset_into_channels() {
        let input = Owned::f32(
            &[1, 1, 4, 4],
            &(1..=16).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let mut output = Owned::zeros_f32(&[1, 4, 2, 2]);
        kernel("SpaceToDepth", 13, None)
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(
            output.to_f32(),
            vec![
                1., 3., 9., 11., 2., 4., 10., 12., 5., 7., 13., 15., 6., 8., 14., 16.
            ]
        );
    }

    #[test]
    fn interleaves_channels_within_each_spatial_offset() {
        let input = Owned::i64(&[1, 2, 2, 2], &[1, 2, 3, 4, 11, 12, 13, 14]);
        let mut output = Owned::zeros(onnx_runtime_ir::DataType::Int64, &[1, 8, 1, 1]);
        kernel("SpaceToDepth", 13, None)
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_i64(), vec![1, 11, 2, 12, 3, 13, 4, 14]);
    }

    #[test]
    fn space_depth_modes_match_independent_values() {
        let sequential = [0., 1., 2., 3., 4., 5., 6., 7.];
        let interleaved = [0., 4., 1., 5., 2., 6., 3., 7.];
        for (op, src, dst) in [
            ("SpaceToDepth", [1, 2, 2, 2], [1, 8, 1, 1]),
            ("DepthToSpace", [1, 8, 1, 1], [1, 2, 2, 2]),
        ] {
            let dcr = if op == "SpaceToDepth" {
                interleaved
            } else {
                [0., 2., 4., 6., 1., 3., 5., 7.]
            };
            for (opset, mode, expected) in [
                (1, None, dcr),
                (28, None, dcr),
                (28, Some("DCR"), dcr),
                (28, Some("CRD"), sequential),
            ] {
                let input = Owned::f32(&src, &sequential);
                let mut output = Owned::zeros_f32(&dst);
                kernel(op, opset, mode)
                    .execute(&[input.view()], &mut [output.view_mut()])
                    .unwrap();
                assert_eq!(output.to_f32(), expected, "{op}-{opset} {mode:?}");
            }
        }
    }

    #[test]
    fn space_depth_claims_reject_bad_mode_and_geometry() {
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_ir::{DataType, ValueId, static_shape};

        let cpu = crate::CpuExecutionProvider::new().unwrap();
        for (op, first, valid, invalid) in [
            ("SpaceToDepth", 28, [1, 2, 4, 6], [1, 2, 4, 5]),
            ("DepthToSpace", 11, [1, 8, 2, 3], [1, 6, 2, 3]),
        ] {
            let mut node = Node::new(NodeId(0), op, vec![Some(ValueId(0))], vec![ValueId(1)]);
            node.attributes
                .insert("blocksize".into(), Attribute::Int(2));
            node.attributes
                .insert("mode".into(), Attribute::String(b"CRD".to_vec()));
            let claims = |opset, dims, dtype| {
                cpu.supports_op(&node, opset, &[static_shape(dims)], &[dtype], &[])
                    .is_supported()
            };
            assert!(claims(first, valid, DataType::Int64), "{op}");
            assert!(!claims(first - 1, valid, DataType::Int64), "{op}");
            assert!(!claims(first, invalid, DataType::Int64), "{op}");
            assert!(!claims(first, valid, DataType::String), "{op}");
        }
    }

    #[test]
    fn ort_plugin_keeps_the_space_to_depth_13_contract() {
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_ir::{DataType, ValueId, static_shape};

        let plugin = crate::CpuExecutionProvider::for_ort_plugin().unwrap();
        let (_, descriptors) = crate::build_cpu_registry_with_descriptors().unwrap();
        let spatial: Vec<_> = descriptors
            .iter()
            .filter(|d| {
                d.domain.is_empty() && matches!(d.op_type.as_str(), "SpaceToDepth" | "DepthToSpace")
            })
            .collect();
        let [descriptor] = spatial.as_slice() else {
            panic!(
                "unexpected number of plugin spatial descriptors: {}",
                spatial.len()
            );
        };
        assert_eq!(descriptor.op_type, "SpaceToDepth");
        assert_eq!(descriptor.since_version, 13);
        assert_eq!(descriptor.end_version, u64::MAX);
        assert_eq!(
            descriptor.supported_dtypes,
            &[
                DataType::Float32,
                DataType::Float16,
                DataType::BFloat16,
                DataType::Float64
            ]
        );

        let mut node = Node::new(
            NodeId(0),
            "SpaceToDepth",
            vec![Some(ValueId(0))],
            vec![ValueId(1)],
        );
        node.attributes
            .insert("blocksize".into(), Attribute::Int(2));
        node.attributes
            .insert("mode".into(), Attribute::String(b"CRD".to_vec()));
        let shapes = [static_shape([1, 2, 2, 2])];
        let claims = |opset| {
            plugin
                .supports_op(&node, opset, &shapes, &[DataType::Float32], &[])
                .is_supported()
        };
        assert!(!claims(12));
        assert!(claims(28));
        let kernel = plugin.get_kernel(&node, &[vec![1, 2, 2, 2]], 28).unwrap();
        let input = Owned::f32(&[1, 2, 2, 2], &[0., 1., 2., 3., 4., 5., 6., 7.]);
        let mut output = Owned::zeros_f32(&[1, 8, 1, 1]);
        kernel
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_f32(), [0., 4., 1., 5., 2., 6., 3., 7.]);
    }

    #[test]
    fn space_depth_parallel_uninit_and_aliased_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DataType;
        use std::mem::MaybeUninit;
        use std::sync::atomic::Ordering;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel SpaceDepth Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        let (n, c, h, w) = if cfg!(miri) {
            (2usize, 4usize, 4usize, 4usize)
        } else {
            (4usize, 32usize, 16usize, 16usize)
        };
        let total = n * c * h * w;
        let data: Vec<f32> = (0..total).map(|i| i as f32).collect();
        let x = Owned::f32(&[n, c, h, w], &data);

        for mode in ["DCR", "CRD"] {
            let s2d = kernel("SpaceToDepth", 28, Some(mode));
            let d2s = kernel("DepthToSpace", 28, Some(mode));
            let mid_shape = [n, c * 4, h / 2, w / 2];
            let mid_strides = [
                (c * h * w) as i64,
                ((h / 2) * (w / 2)) as i64,
                (w / 2) as i64,
                1,
            ];
            let mut mid_uninit: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); total];
            let mut mid_mut = TensorMut::new(
                DevicePtrMut(mid_uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &mid_shape,
                &mid_strides,
                DeviceId::cpu(),
            );
            let before = PARALLEL_SPACEDEPTH_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            s2d.execute(&[x.view()], std::slice::from_mut(&mut mid_mut))
                .unwrap();
            let after = PARALLEL_SPACEDEPTH_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            if expect_native {
                assert!(
                    after > before,
                    "SpaceToDepth({mode}) expected Backend::Native parallel dispatch"
                );
            }
            let mid_vals: Vec<f32> = mid_uninit
                .iter()
                .map(|slot| unsafe { slot.assume_init() })
                .collect();
            let mid = Owned::f32(&mid_shape, &mid_vals);

            let out_shape = [n, c, h, w];
            let out_strides = [(c * h * w) as i64, (h * w) as i64, w as i64, 1];
            let mut out_uninit: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); total];
            let mut out_mut = TensorMut::new(
                DevicePtrMut(out_uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &out_shape,
                &out_strides,
                DeviceId::cpu(),
            );
            let before = PARALLEL_SPACEDEPTH_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            d2s.execute(&[mid.view()], std::slice::from_mut(&mut out_mut))
                .unwrap();
            let after = PARALLEL_SPACEDEPTH_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            if expect_native {
                assert!(
                    after > before,
                    "DepthToSpace({mode}) expected Backend::Native parallel dispatch"
                );
            }
            for (i, slot) in out_uninit.iter().enumerate() {
                let got = unsafe { slot.assume_init() };
                assert_eq!(got.to_bits(), data[i].to_bits(), "roundtrip {mode} at {i}");
            }
        }

        // Same-buffer aliased SpaceToDepth stages safely under Miri Stacked Borrows.
        let mut alias = vec![0.0f32, 1., 2., 3., 4., 5., 6., 7.];
        let base = alias.as_mut_ptr();
        let in_v = TensorView::new(
            DevicePtr(base.cast_const().cast()),
            DataType::Float32,
            &[1, 2, 2, 2],
            &[8, 4, 2, 1],
            DeviceId::cpu(),
        );
        let mut out_v = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Float32,
            &[1, 8, 1, 1],
            &[8, 1, 1, 1],
            DeviceId::cpu(),
        );
        kernel("SpaceToDepth", 28, Some("DCR"))
            .execute(&[in_v], std::slice::from_mut(&mut out_v))
            .unwrap();
        assert_eq!(alias, vec![0., 4., 1., 5., 2., 6., 3., 7.]);
    }
}
