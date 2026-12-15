use std::{alloc::Layout, ffi::c_void, sync::Arc};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use onnx_runtime_ep_api::{
    CaptureSupport, EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata,
    TensorMut, TensorView, WorkspaceLayout, WorkspacePreparation, WorkspaceRequirement,
};
use onnx_runtime_ir::routed_moe::{
    BankEncoding,
    softmax_first::{Attributes, DispatchGeometry, OP},
};
use onnx_runtime_ir::{DataType, Node, Shape, as_static_shape};

use crate::{
    error::driver_err,
    runtime::{CudaRuntime, cuptr},
};

const SOURCE: &str = concat!(
    include_str!("packed_kernel_prelude.cuh"),
    include_str!("topk_order.cuh"),
    include_str!("affine_grouped_dot.cuh"),
    include_str!("affine_moe.cu"),
);

pub(super) struct Factory(pub Arc<CudaRuntime>);

#[derive(Clone, Copy)]
struct Bank {
    block: usize,
    zero: i32,
}

struct KernelConfig {
    k: usize,
    first: Bank,
    down: Bank,
}

struct Prepared {
    tokens: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    routes: usize,
    workspace: WorkspaceLayout<5>,
}

impl KernelConfig {
    fn parse(node: &Node) -> Result<Self> {
        let attributes = Attributes::from_node(node).map_err(error)?;
        let (bank, down) = match (attributes.first, attributes.down) {
            (
                BankEncoding::Affine {
                    block: first_block,
                    zero: first_zero,
                },
                BankEncoding::Affine {
                    block: down_block,
                    zero: down_zero,
                },
            ) => (
                Bank {
                    block: first_block,
                    zero: i32::from(first_zero),
                },
                Bank {
                    block: down_block,
                    zero: i32::from(down_zero),
                },
            ),
            _ => {
                return Err(error(
                    "this CUDA fused kernel requires two affine:u4 banks; retain packed grouped projections or use CPU EP",
                ));
            }
        };
        Ok(Self {
            k: attributes.k.get(),
            first: bank,
            down,
        })
    }

    fn prepare(&self, x: &[TensorMetadata<'_>]) -> Result<Prepared> {
        use DataType::{Float32, Uint8};
        let [input, router, w1, s1, z1, w2, s2, z2] = x else {
            return Err(error(
                "expected activation, router and two affine banks with optional zero-point slots",
            ));
        };
        let (&[tokens, hidden], &[router_tokens, experts], &[_, first_rows, _]) =
            (input.shape, router.shape, w1.shape)
        else {
            return Err(error(
                "expected rank-2 activation/router and rank-3 first expert codes",
            ));
        };
        if !first_rows.is_multiple_of(2) {
            return Err(error(format!(
                "first expert codes declare {first_rows} gate/up rows; bind an even pair of contiguous gate/up halves"
            )));
        }
        let inter = first_rows / 2;
        if !hidden.is_multiple_of(2) || !inter.is_multiple_of(2) {
            return Err(error(format!(
                "hidden width {hidden} and intermediate width {inter} must be even for this CUDA fused kernel; retain standard grouped projections or select CPU EP for odd depths"
            )));
        }
        let routes = route_extent(DispatchGeometry {
            tokens,
            k: self.k,
            experts,
            hidden,
            intermediate: inter,
        })
        .ok_or_else(|| {
            error(format!("tokens={tokens}, k={}, experts={experts}, hidden={hidden}, intermediate={inter} exceed CUDA fused dispatch/arena limits; use positive tokens and 1<=k<={MAX_ROUTES_PER_TOKEN}, reduce dimensions, or retain standard grouped projections", self.k))
        })?;
        if router_tokens != tokens
            || [input, router]
                .iter()
                .any(|t| !t.present || t.dtype != Float32)
        {
            return Err(error(
                "activation and router must be FLOAT with the same token count",
            ));
        }
        for (bank, codes, scales, zeros, width, depth) in [
            (self.first, w1, s1, z1, inter * 2, hidden),
            (self.down, w2, s2, z2, hidden, inter),
        ] {
            let blocks = depth / bank.block;
            if !depth.is_multiple_of(2)
                || !depth.is_multiple_of(bank.block)
                || !codes.present
                || codes.dtype != Uint8
                || codes.shape != [experts, width, depth / 2]
                || !scales.present
                || scales.dtype != Float32
                || scales.shape != [experts, width, blocks]
                || (zeros.present
                    && (zeros.dtype != Uint8
                        || zeros.shape != [experts, width, blocks.div_ceil(2)]))
            {
                return Err(error(format!(
                    "expected UINT8 packed codes and zeros and FLOAT scales for [{experts}, {width}, {depth}] at block size {}; received {:?}, {:?}, {:?}",
                    bank.block, codes, scales, zeros
                )));
            }
        }
        let layout_error = |_| error("affine MoE workspace extent exceeds layout capacity");
        let workspace = WorkspaceLayout::new([
            Layout::array::<i64>(routes).map_err(layout_error)?,
            Layout::array::<f32>(routes).map_err(layout_error)?,
            Layout::array::<f32>(routes * inter).map_err(layout_error)?,
            Layout::new::<u32>(),
            Layout::array::<f32>(tokens * hidden).map_err(layout_error)?,
        ])?;
        Ok(Prepared {
            tokens,
            experts,
            hidden,
            inter,
            routes,
            workspace,
        })
    }
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Native {
            config: KernelConfig::parse(node)?,
            runtime: Arc::clone(&self.0),
        }))
    }

    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        let check = || -> Result<()> {
            let config = KernelConfig::parse(node)?;
            let mut dimensions = Vec::with_capacity(node.inputs().len());
            for (index, input) in node.inputs().iter().enumerate() {
                let shape = if input.is_some() {
                    shapes
                        .get(index)
                        .and_then(|shape| as_static_shape(shape))
                        .ok_or_else(|| error(format!("input {index} must have a concrete shape")))?
                } else {
                    Vec::new()
                };
                dimensions.push(shape);
            }
            let metadata: Vec<_> = node
                .inputs()
                .iter()
                .zip(&dimensions)
                .enumerate()
                .map(|(index, (slot, shape))| {
                    TensorMetadata::new(
                        dtypes.get(index).copied().unwrap_or(DataType::Undefined),
                        shape,
                        slot.is_some(),
                    )
                })
                .collect();
            config.prepare(&metadata)?;
            Ok(())
        };
        check().err().map(|err| err.to_string())
    }
}

struct Native {
    config: KernelConfig,
    runtime: Arc<CudaRuntime>,
}

impl Kernel for Native {
    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::unsupported(
            "affine MoE checks DequantizeLinear scale validation on the host",
        )
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let p = self.config.prepare(inputs)?;
        Ok(WorkspacePreparation::Ready(WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::exact(p.workspace.bytes() as u64),
            alignment: p.workspace.alignment(),
            ..WorkspaceRequirement::NONE
        }))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        let metadata: Vec<_> = inputs
            .iter()
            .map(|t| TensorMetadata::new(t.dtype, t.shape, !t.is_absent()))
            .collect();
        let p = self.config.prepare(&metadata)?;
        let [out] = outputs else {
            return Err(error("expected one FLOAT output"));
        };
        if out.is_absent()
            || out.dtype != DataType::Float32
            || out.shape != [p.tokens, p.hidden]
            || !out.is_contiguous()
            || inputs.iter().any(|t| !t.is_absent() && !t.is_contiguous())
        {
            return Err(error(
                "expected contiguous inputs and a contiguous FLOAT [tokens, hidden] output",
            ));
        }
        let [ids, weights, activated, status, staged] = p.workspace.bind(workspace)?;
        let output_bytes = staged.bytes();
        let [ids, weights, activated, status, staged] =
            [ids, weights, activated, status, staged].map(|w| cuptr(w.ptr().0.cast_const()));
        let ptr = |t: &TensorView| {
            if t.is_absent() {
                0
            } else {
                cuptr(t.data_ptr::<u8>() as *const c_void)
            }
        };
        let [x, probabilities, w1, s1, z1, w2, s2, z2] = std::array::from_fn(|i| ptr(&inputs[i]));
        let dst = cuptr(out.data_ptr_mut::<u8>() as *const c_void);
        let (tokens, experts, hidden, inter, routes, k) = (
            p.tokens as u64,
            p.experts as u64,
            p.hidden as u64,
            p.inter as u64,
            p.routes as u64,
            self.config.k as u64,
        );
        let caps = self.runtime.capabilities();
        let warp = MAX_ROUTES_PER_TOKEN as u32;
        if caps.max_threads_per_block() < warp || caps.max_grid_dim_x() == 0 {
            return Err(error(
                "device does not support a full warp for the combine kernel",
            ));
        }
        let threads = caps.max_threads_per_block().min(128) / warp * warp;
        let launch = |lanes: u64| LaunchConfig {
            grid_dim: (
                lanes
                    .div_ceil(u64::from(threads))
                    .min(u64::from(caps.max_grid_dim_x())) as u32,
                1,
                1,
            ),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let stream = self.runtime.stream();
        let function = |entry| {
            self.runtime
                .nvrtc_function("softmax_first_moe", SOURCE, entry)
        };
        let select = function("select_experts")?;
        let first = function("project_activate")?;
        let down = function("project_combine")?;
        let (block1, block2) = (
            self.config.first.block as u64,
            self.config.down.block as u64,
        );
        let (count1, count2) = (
            experts * (2 * inter) * (hidden / block1),
            experts * hidden * (inter / block2),
        );
        // SAFETY: the caller keeps device tensors and disjoint workspace live
        // through completion on this stream. No kernel writes to the final
        // output, which may alias an input.
        unsafe {
            self.runtime.htod(&[0; 4], status)?;
            stream
                .launch_builder(&select)
                .arg(&probabilities)
                .arg(&ids)
                .arg(&weights)
                .arg(&tokens)
                .arg(&experts)
                .arg(&k)
                .launch(launch(tokens))
                .map_err(|e| driver_err("launch affine MoE TopK", e))?;
            stream
                .launch_builder(&first)
                .arg(&x)
                .arg(&w1)
                .arg(&s1)
                .arg(&z1)
                .arg(&ids)
                .arg(&activated)
                .arg(&status)
                .arg(&count1)
                .arg(&routes)
                .arg(&k)
                .arg(&hidden)
                .arg(&inter)
                .arg(&block1)
                .arg(&self.config.first.zero)
                .launch(launch((routes * inter).max(count1)))
                .map_err(|e| driver_err("launch affine MoE first projection", e))?;
            stream
                .launch_builder(&down)
                .arg(&activated)
                .arg(&w2)
                .arg(&s2)
                .arg(&z2)
                .arg(&ids)
                .arg(&weights)
                .arg(&staged)
                .arg(&status)
                .arg(&count2)
                .arg(&tokens)
                .arg(&k)
                .arg(&hidden)
                .arg(&inter)
                .arg(&block2)
                .arg(&self.config.down.zero)
                .launch(LaunchConfig {
                    // Output lanes are warps, while validation lanes are threads.
                    grid_dim: (
                        (tokens * hidden)
                            .div_ceil(u64::from(threads / warp))
                            .max(count2.div_ceil(u64::from(threads)))
                            .min(u64::from(caps.max_grid_dim_x())) as u32,
                        1,
                        1,
                    ),
                    ..launch(1)
                })
                .map_err(|e| driver_err("launch affine MoE down projection", e))?;
            let mut bytes = [0; 4];
            self.runtime.dtoh(&mut bytes, status)?;
            if u32::from_ne_bytes(bytes) != 0 {
                return Err(error(
                    "DequantizeLinear scales in both banks must be positive and finite",
                ));
            }
            // Readback drained both projections. Publish only after validation,
            // when no projection can still read output-aliased input bytes.
            self.runtime.dtod_async(staged, dst, output_bytes)?;
        }
        Ok(())
    }
}

fn error(message: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("cuda_ep {OP}: {message}"))
}

/// The native combine assigns selected routes to one device warp.
pub(crate) const MAX_ROUTES_PER_TOKEN: usize = 32;
pub(crate) fn admits(
    geometry: DispatchGeometry<onnx_runtime_ir::Dim>,
    banks: [&BankEncoding; 2],
) -> bool {
    banks
        .iter()
        .all(|bank| matches!(bank, BankEncoding::Affine { .. }))
        && geometry
            .tokens
            .as_static()
            .is_some_and(|tokens| route_extent(geometry.with_tokens(tokens)).is_some())
}
fn route_extent(geometry: DispatchGeometry) -> Option<usize> {
    geometry.checked_routes()?;
    if !geometry.hidden.is_multiple_of(2) || !geometry.intermediate.is_multiple_of(2) {
        return None;
    }
    let DispatchGeometry {
        tokens,
        k,
        experts,
        hidden,
        intermediate: inter,
    } = geometry;
    if tokens == 0 || k == 0 || k > experts || k > MAX_ROUTES_PER_TOKEN || hidden == 0 || inter == 0
    {
        return None;
    }
    let routes = tokens.checked_mul(k)?;
    let activation = routes.checked_mul(inter)?;
    let output_bytes = tokens.checked_mul(hidden)?.checked_mul(4)?;
    let bytes = routes
        .checked_mul(12)?
        .checked_add(activation.checked_mul(4)?)?
        .checked_add(output_bytes)?
        .checked_add(4)?;
    for (a, b) in [
        (tokens, experts),
        (experts, hidden.checked_mul(2)?.checked_mul(inter)?),
    ] {
        if a.checked_mul(b)?.checked_mul(4)? > isize::MAX as usize {
            return None;
        }
    }
    let alignment = align_of::<i64>().max(align_of::<f32>());
    (bytes.checked_next_multiple_of(alignment)? <= isize::MAX as usize).then_some(routes)
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    fn admits_geometry(g: DispatchGeometry) -> bool {
        let bank = BankEncoding::Affine { block: 1, zero: 7 };
        admits(
            g.with_tokens(onnx_runtime_ir::Dim::Static(g.tokens)),
            [&bank, &bank],
        )
    }
    #[test]
    fn warp_and_empty_admission_remain_cuda_specific() {
        let g = DispatchGeometry {
            tokens: 1,
            k: 32,
            experts: 70,
            hidden: 16,
            intermediate: 16,
        };
        let bank = BankEncoding::Affine { block: 1, zero: 7 };
        assert!(!admits(
            g.with_tokens(onnx_runtime_ir::Dim::Symbolic(onnx_runtime_ir::SymbolId(0))),
            [&bank, &bank]
        ));
        assert!(admits_geometry(g));
        assert!(!admits_geometry(DispatchGeometry { k: 33, ..g }));
        assert!(!admits_geometry(DispatchGeometry { hidden: 5, ..g }));
        assert!(!admits_geometry(DispatchGeometry {
            intermediate: 5,
            ..g
        }));
        assert!(!admits_geometry(DispatchGeometry { tokens: 0, ..g }));
        assert!(!admits_geometry(DispatchGeometry {
            tokens: usize::MAX,
            ..g
        }));
    }
    #[test]
    fn direct_private_odd_geometry_reports_logical_first_bank_depth() {
        let config = KernelConfig {
            k: 2,
            first: Bank { block: 5, zero: 7 },
            down: Bank { block: 5, zero: 7 },
        };
        let metadata = [
            TensorMetadata::new(DataType::Float32, &[1, 5], true),
            TensorMetadata::new(DataType::Float32, &[1, 3], true),
            TensorMetadata::new(DataType::Uint8, &[3, 10, 3], true),
            TensorMetadata::new(DataType::Float32, &[3, 10, 1], true),
            TensorMetadata::new(DataType::Uint8, &[], false),
            TensorMetadata::new(DataType::Uint8, &[3, 5, 3], true),
            TensorMetadata::new(DataType::Float32, &[3, 5, 1], true),
            TensorMetadata::new(DataType::Uint8, &[], false),
        ];
        let Err(error) = config.prepare(&metadata) else {
            panic!("odd logical dimensions must be declined before CUDA allocation");
        };
        let message = error.to_string();
        assert!(
            message.contains("hidden width 5")
                && message.contains("intermediate width 5")
                && message.contains("CPU EP"),
            "{message}"
        );
    }
    #[test]
    fn packed_banks_are_declined_by_admission_and_direct_factory_contract() {
        use onnx_runtime_ir::{Attribute, NodeId, dequantize_packed::Metadata};
        for packed in [[true, false], [false, true], [true, true]] {
            let bank = |packed: bool, rows: i64| {
                if !packed {
                    return BankEncoding::Affine { block: 16, zero: 7 };
                }
                let mut node = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
                node.attributes
                    .insert("format".into(), Attribute::String("gguf:q4_0".into()));
                node.attributes
                    .insert("shape".into(), Attribute::Ints(vec![3, rows, 32]));
                BankEncoding::Packed(Metadata::from_node(&node).unwrap())
            };
            let attributes = Attributes {
                k: std::num::NonZeroUsize::new(2).unwrap(),
                first: bank(packed[0], 64),
                down: bank(packed[1], 32),
            };
            let geometry = DispatchGeometry {
                tokens: 2,
                k: 2,
                experts: 3,
                hidden: 32,
                intermediate: 32,
            };
            assert!(!admits(
                geometry.with_tokens(onnx_runtime_ir::Dim::Static(geometry.tokens)),
                [&attributes.first, &attributes.down]
            ));
            let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
            attributes.write_attributes(&mut node).unwrap();
            let Err(error) = KernelConfig::parse(&node) else {
                panic!("CUDA must not accept unsupported packed banks");
            };
            assert!(error.to_string().contains("CPU EP"));
        }
    }
}
