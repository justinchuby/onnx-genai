mod affine;
mod dispatch;
mod native;
mod packed;
use affine::Affine;
use native::Native;
use onnx_runtime_ep_api::packed_routed::fail;
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorView};
use onnx_runtime_ir::dequantize_packed::Metadata;
use onnx_runtime_ir::{DataType, Node, packed_routed::Op};
use packed::Packed;

pub(super) struct Factory;

impl KernelFactory for Factory {
    fn expert_program(
        &self,
        graph: &onnx_runtime_ir::Graph,
        node: &Node,
    ) -> Result<Option<Box<dyn onnx_runtime_ep_api::ExpertProgramBuilder>>> {
        if !matches!(Op::from_node(node), Ok(Op::GroupedMatMul { .. })) {
            return Ok(None);
        }
        // This driver's tensor boundary is FLOAT. Preserve other native
        // floating-point capabilities without casting their arithmetic.
        if node
            .inputs
            .first()
            .copied()
            .flatten()
            .and_then(|id| graph.try_value(id))
            .is_some_and(|value| value.dtype != DataType::Float32)
        {
            return Ok(None);
        }
        if node
            .inputs
            .get(1)
            .copied()
            .flatten()
            .and_then(|id| graph.try_value(id))
            .and_then(|value| value.tensor_shape())
            .is_some_and(|shape| shape.iter().any(|dim| dim.as_static() == Some(0)))
        {
            return Ok(None);
        }
        dispatch::builder(graph, node).map(Some)
    }

    fn weight_delivery(&self, node: &Node) -> onnx_runtime_ep_api::NodeWeightDelivery {
        if Op::from_node(node).is_err() {
            return onnx_runtime_ep_api::NodeWeightDelivery::Resident;
        }
        onnx_runtime_ep_api::NodeWeightDelivery::Atomic(onnx_runtime_ep_api::AtomicWeightBank::new(
            vec![1, 3]
                .into_iter()
                .filter(|&slot| slot < node.inputs.len())
                .collect(),
            onnx_runtime_ep_api::LazyWeightDelivery::Resident,
        ))
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Native(
            Op::from_node(node).map_err(EpError::KernelFailed)?,
        )))
    }
}

struct RouteSource<'view, 'storage> {
    op: Op,
    view: &'view TensorView<'storage>,
    count: usize,
}
impl<'view, 'storage> RouteSource<'view, 'storage> {
    fn new(op: Op, view: &'view TensorView<'storage>) -> Result<Self> {
        let count = match view.dtype {
            DataType::Int32 => {
                crate::strided::validate_host_storage::<i32>(op.name(), "group_indices", view)?
            }
            DataType::Int64 => {
                crate::strided::validate_host_storage::<i64>(op.name(), "group_indices", view)?
            }
            dtype => {
                return Err(fail(
                    op,
                    format!(
                        "group_indices must be INT32/INT64, got {dtype:?}; bind integer routes"
                    ),
                ));
            }
        }
        .elements();
        std::alloc::Layout::array::<usize>(count).map_err(|_| {
            fail(
                op,
                "group_indices exceed addressable route storage; reduce route dimensions",
            )
        })?;
        Ok(Self { op, view, count })
    }
    fn copy_into(&self, groups: usize, out: &mut [usize]) -> Result<()> {
        self.copy_with_skip(groups, out, false)
    }
    fn copy_with_skip(&self, groups: usize, out: &mut [usize], skip: bool) -> Result<()> {
        let op = self.op;
        if out.len() != self.count {
            return Err(fail(
                op,
                format!(
                    "group_indices workspace has {} elements, expected {}; bind the complete route workspace",
                    out.len(),
                    self.count
                ),
            ));
        }
        let mut convert = |i, value| {
            if skip && value == -1 {
                out[i] = usize::MAX;
                return Ok(());
            }
            out[i] = usize::try_from(value)
                .ok()
                .filter(|&g| g < groups)
                .ok_or_else(|| {
                    fail(
                        op,
                        format!(
                            "group_indices[{i}] is {value}; select a group in [0, {groups}){}",
                            if skip {
                                " or use -1 to skip this route"
                            } else {
                                ""
                            }
                        ),
                    )
                })?;
            Ok(())
        };
        if self.view.dtype == DataType::Int32 {
            crate::dtype::try_visit_storage::<i32>(op.name(), self.view, |i, v| {
                convert(i, i64::from(v))
            })
        } else {
            crate::dtype::try_visit_storage::<i64>(op.name(), self.view, convert)
        }
    }
}
#[cfg(test)]
fn route_indices(op: Op, idx: &TensorView, groups: usize) -> Result<Vec<usize>> {
    let source = RouteSource::new(op, idx)?;
    let mut routes = vec![0usize; source.count];
    source.copy_into(groups, &mut routes)?;
    Ok(routes)
}

pub(super) struct AffineFactory;

impl KernelFactory for AffineFactory {
    fn expert_program(
        &self,
        graph: &onnx_runtime_ir::Graph,
        node: &Node,
    ) -> Result<Option<Box<dyn onnx_runtime_ep_api::ExpertProgramBuilder>>> {
        // Empty expert banks retain the native validation/read-free contract.
        if node
            .inputs
            .get(1)
            .copied()
            .flatten()
            .and_then(|id| graph.try_value(id))
            .and_then(|value| value.tensor_shape())
            .is_some_and(|shape| shape.iter().any(|dim| dim.as_static() == Some(0)))
        {
            return Ok(None);
        }
        dispatch::builder(graph, node).map(Some)
    }

    fn weight_delivery(&self, node: &Node) -> onnx_runtime_ep_api::NodeWeightDelivery {
        if onnx_runtime_ep_api::packed_routed::AffineGrouped::from_node(node).is_err() {
            return onnx_runtime_ep_api::NodeWeightDelivery::Resident;
        }
        onnx_runtime_ep_api::NodeWeightDelivery::Atomic(onnx_runtime_ep_api::AtomicWeightBank::new(
            vec![1, 3, 4]
                .into_iter()
                .filter(|&slot| slot < node.inputs.len())
                .collect(),
            onnx_runtime_ep_api::LazyWeightDelivery::Resident,
        ))
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(
            onnx_runtime_ep_api::packed_routed::AffineGrouped::from_node(node).map(Affine)?,
        ))
    }
}

pub(super) struct PackedFactory;

impl KernelFactory for PackedFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        _: &[onnx_runtime_ir::Shape],
        _: &[DataType],
    ) -> Option<String> {
        packed_q8_format(node).err().map(|error| error.to_string())
    }

    fn expert_program(
        &self,
        graph: &onnx_runtime_ir::Graph,
        node: &Node,
    ) -> Result<Option<Box<dyn onnx_runtime_ep_api::ExpertProgramBuilder>>> {
        let metadata = Metadata::from_node(node)
            .map_err(|detail| EpError::KernelFailed(format!("PackedGroupedMatMul: {detail}")))?;
        // There is no executable expert projection for an empty bank/axis.
        // The original kernel preserves its read-free result or zero-K route validation.
        // This expert program snapshots one activation per token.
        let per_route = node
            .inputs
            .first()
            .copied()
            .flatten()
            .and_then(|id| graph.value(id).tensor_shape())
            .is_some_and(|shape| shape.len() == 3);
        if packed_q8_format(node)?.is_some()
            || metadata.shape().contains(&0)
            || per_route
            || onnx_runtime_ir::quantized_grouped::skips_negative_one(node)
        {
            return Ok(None);
        }
        dispatch::builder(graph, node).map(Some)
    }

    fn weight_delivery(&self, node: &Node) -> onnx_runtime_ep_api::NodeWeightDelivery {
        if Metadata::from_node(node).is_err() {
            return onnx_runtime_ep_api::NodeWeightDelivery::Resident;
        }
        onnx_runtime_ep_api::NodeWeightDelivery::Atomic(onnx_runtime_ep_api::AtomicWeightBank::new(
            vec![1]
                .into_iter()
                .filter(|&slot| slot < node.inputs.len())
                .collect(),
            onnx_runtime_ep_api::LazyWeightDelivery::Resident,
        ))
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Packed {
            q8: packed_q8_format(node)?,
            skip_minus_one: onnx_runtime_ir::quantized_grouped::skips_negative_one(node),
            metadata: Metadata::from_node(node).map_err(|detail| {
                EpError::KernelFailed(format!("PackedGroupedMatMul: {detail}"))
            })?,
        }))
    }
}

fn packed_q8_format(node: &Node) -> Result<Option<super::packed_projection::DotFormat>> {
    use onnx_runtime_ir::packed_arithmetic::ActivationArithmetic;
    let arithmetic = ActivationArithmetic::from_node(node).map_err(EpError::KernelFailed)?;
    if arithmetic == ActivationArithmetic::Float32 {
        return Ok(None);
    }
    let metadata = Metadata::from_node(node).map_err(EpError::KernelFailed)?;
    let format =
        super::block_quantized_matmul::BlockFormat::parse_projection(metadata.format().name())?;
    super::packed_projection::DotFormat::from_format(format).map(Some)
}

#[cfg(test)]
mod packed_host_tests {
    use super::*;
    use crate::kernels::testutil::{Owned, PreparedTestKernel};
    use onnx_runtime_ep_api::DevicePtr;
    use onnx_runtime_ir::{Attribute, DeviceId, NodeId};

    fn kernel() -> Packed {
        let mut node = Node::new(NodeId(0), "PackedGroupedMatMul", vec![], vec![]);
        node.attributes
            .insert("format".into(), Attribute::String("gguf:q4_0".into()));
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![1, 1, 32]));
        Packed {
            skip_minus_one: false,
            q8: None,
            metadata: Metadata::from_node(&node).unwrap(),
        }
    }
    #[test]
    fn rejects_unreadable_packed_storage_before_any_route_or_activation_read() {
        let k = kernel();
        let x = Owned::f32(&[1, 32], &[1.; 32]);
        let packed = Owned::u8(&[18], &[0; 18]);
        let indices = Owned::i64(&[1, 1], &[0]);
        let mut inputs = [x.view(), packed.view(), indices.view()];
        // These Host descriptors are valid metadata but deliberately unreadable;
        // refusing the bank must precede any activation or index dereference.
        inputs[0].data = DevicePtr(4usize as *const std::ffi::c_void);
        inputs[2].data = DevicePtr(8usize as *const std::ffi::c_void);
        let mut output = Owned::f32(&[1, 1, 1], &[123.]);
        for kind in 0..3 {
            inputs[1] = packed.view();
            match kind {
                0 => {
                    inputs[1].device = DeviceId::cuda(0);
                    inputs[1].data = DevicePtr(std::ptr::dangling());
                }
                1 => inputs[1].data = DevicePtr((usize::MAX - 8) as *const std::ffi::c_void),
                _ => {
                    inputs[1].data = DevicePtr((usize::MAX - 3) as *const std::ffi::c_void);
                    inputs[1].byte_offset = 8;
                }
            }
            let message = k
                .execute(&inputs, &mut [output.view_mut()])
                .unwrap_err()
                .to_string();
            assert!(
                message.contains("PackedGroupedMatMul") && message.contains("packed weights"),
                "{message}"
            );
            assert!(
                message.contains(if kind == 0 {
                    "Host-accessible"
                } else {
                    "unaddressable span"
                }),
                "{message}"
            );
            assert_eq!(output.to_f32(), [123.]);
        }
    }
    #[test]
    fn packed_host_storage_supports_byte_offsets_and_empty_execution_remains_read_free() {
        let k = kernel();
        let x = Owned::f32(&[1, 32], &[1.; 32]);
        let indices = Owned::i64(&[1, 1], &[0]);
        // Q4_0: scale one, all encoded values nine => every weight is one.
        let mut bytes = vec![0xcc, 0, 0x3c];
        bytes.extend_from_slice(&[0x99; 16]);
        let packed = Owned::u8(&[bytes.len()], &bytes);
        let view = TensorView::new(
            packed.view().data,
            DataType::Uint8,
            &[18],
            &[1],
            DeviceId::cpu(),
        )
        .with_byte_offset(1);
        let mut out = Owned::zeros_f32(&[1, 1, 1]);
        k.execute_prepared(&[x.view(), view, indices.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), [32.]);
        let x = Owned::f32(&[0, 32], &[]);
        let indices = Owned::i64(&[0, 1], &[]);
        let mut out = Owned::zeros_f32(&[0, 1, 1]);
        let view = TensorView::new(
            DevicePtr(std::ptr::dangling()),
            DataType::Uint8,
            &[18],
            &[1],
            DeviceId::cuda(0),
        );
        k.execute(&[x.view(), view, indices.view()], &mut [out.view_mut()])
            .unwrap();
    }
}

#[cfg(test)]
mod hybrid_empty_projection_tests {
    use super::*;
    use crate::kernels::testutil::{Owned, PreparedTestKernel};
    use onnx_runtime_ir::{Attribute, Graph, NodeId};
    fn node(shape: [i64; 3]) -> Node {
        let mut node = Node::new(NodeId(0), "PackedGroupedMatMul", vec![], vec![]);
        node.attributes
            .insert("format".into(), Attribute::String("gguf:q4_0".into()));
        node.attributes
            .insert("shape".into(), Attribute::Ints(shape.to_vec()));
        node
    }
    #[test]
    fn zero_axes_keep_the_original_cpu_contract_without_exporting_experts() {
        for shape in [[0, 2, 32], [2, 0, 32], [2, 2, 0]] {
            let node = node(shape);
            assert!(
                PackedFactory
                    .expert_program(&Graph::new(), &node)
                    .unwrap()
                    .is_none()
            );
        }
        for shape in [[0, 2, 32], [2, 0, 32]] {
            let node = node(shape);
            let kernel = PackedFactory.create(&node, &[]).unwrap();
            let x = Owned::f32(&[0, 32], &[]);
            let w = Owned::u8(&[0], &[]);
            let indices = Owned::i64(&[0, 2], &[]);
            let mut y = Owned::zeros_f32(&[0, 2, shape[1] as usize]);
            kernel
                .as_ref()
                .execute_prepared(&[x.view(), w.view(), indices.view()], &mut [y.view_mut()])
                .unwrap();
        }
    }
    #[test]
    fn zero_k_or_empty_bank_still_rejects_live_invalid_routes_before_publication() {
        for (shape, k) in [([2, 2, 0], 0usize), ([0, 2, 32], 32usize)] {
            let node = node(shape);
            let kernel = PackedFactory.create(&node, &[]).unwrap();
            let x = Owned::f32(&[1, k], &vec![1.; k]);
            let w = Owned::u8(&[0], &[]);
            let indices = Owned::i64(&[1, 1], &[9]);
            let mut y = Owned::f32(&[1, 1, 2], &[42., 42.]);
            let message = kernel
                .as_ref()
                .execute_prepared(&[x.view(), w.view(), indices.view()], &mut [y.view_mut()])
                .expect_err("invalid routes cannot publish Y")
                .to_string();
            assert!(message.contains("group_indices"), "{message}");
            assert_eq!(y.to_f32(), [42., 42.]);
        }
        let node = node([2, 2, 0]);
        let kernel = PackedFactory.create(&node, &[]).unwrap();
        let x = Owned::f32(&[1, 0], &[]);
        let w = Owned::u8(&[0], &[]);
        let indices = Owned::i64(&[1, 1], &[1]);
        let mut y = Owned::f32(&[1, 1, 2], &[42., 42.]);
        kernel
            .as_ref()
            .execute_prepared(&[x.view(), w.view(), indices.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_f32(), [0., 0.]);
    }
}

#[cfg(test)]
mod dense_placement_capability_tests {
    use super::*;
    use crate::kernels::testutil::{Owned, PreparedTestKernel};
    use onnx_runtime_ir::{Graph, NodeId, static_shape};

    fn graph(dtype: DataType, bank: [usize; 3]) -> (Graph, Node) {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 29);
        let x = graph.create_value(dtype, static_shape([1, bank[1]]));
        let w = graph.create_value(dtype, static_shape(bank));
        let ids = graph.create_value(DataType::Int64, static_shape([1, 1]));
        let y = graph.create_value(dtype, static_shape([1, 1, bank[2]]));
        let node = Node::new(
            NodeId(0),
            "GroupedMatMul",
            vec![Some(x), Some(w), Some(ids)],
            vec![y],
        );
        (graph, node)
    }
    #[test]
    fn dense_placement_preserves_other_native_float_capabilities_without_casting() {
        for dtype in [DataType::Float16, DataType::BFloat16, DataType::Float64] {
            let (graph, node) = graph(dtype, [3, 2, 4]);
            assert!(
                Factory.expert_program(&graph, &node).unwrap().is_none(),
                "{dtype:?}"
            );
            assert!(Factory.create(&node, &[]).is_ok());
        }
    }
    #[test]
    fn dense_placement_empty_banks_keep_zero_k_and_invalid_route_native_behavior() {
        for bank in [[0, 2, 4], [3, 0, 4], [3, 2, 0]] {
            let (graph, node) = graph(DataType::Float32, bank);
            assert!(Factory.expert_program(&graph, &node).unwrap().is_none());
        }
        let (_, node) = graph(DataType::Float32, [3, 0, 4]);
        let kernel = Factory.create(&node, &[]).unwrap();
        let x = Owned::f32(&[1, 0], &[]);
        let w = Owned::f32(&[3, 0, 4], &[]);
        let valid = Owned::i64(&[1, 1], &[2]);
        let mut y = Owned::f32(&[1, 1, 4], &[42.; 4]);
        kernel
            .as_ref()
            .execute_prepared(&[x.view(), w.view(), valid.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_f32(), [0.; 4]);
        let invalid = Owned::i64(&[1, 1], &[9]);
        let mut y = Owned::f32(&[1, 1, 4], &[42.; 4]);
        let error = kernel
            .as_ref()
            .execute_prepared(&[x.view(), w.view(), invalid.view()], &mut [y.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(error.contains("group_indices"), "{error}");
        assert_eq!(y.to_f32(), [42.; 4]);
    }
}
