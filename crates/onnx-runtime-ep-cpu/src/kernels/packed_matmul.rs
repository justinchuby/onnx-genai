//! Dense projection that reads packed weights a block at a time.
use onnx_runtime_ep_api::{
    DevicePtr, EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut,
    TensorView, WorkspaceExecutionPreparation, WorkspacePreparation,
    resources::KernelExecutionContext,
};
use onnx_runtime_ir::{
    DataType, Node,
    dequantize_packed::Metadata,
    packed_matmul::{HALF_OP, OP, half_metadata},
};

use super::{half_gemm::HalfFormat, host_rows::Rows, packed_bank, typed_workspace::TypedWorkspace};

pub(super) const INPUT_DTYPES: &[(usize, &[DataType])] =
    &[(0, &[DataType::Float32]), (1, &[DataType::Uint8])];
pub(super) const HALF_INPUT_DTYPES: &[(usize, &[DataType])] = &[
    (0, &[DataType::Float32]),
    (1, &[DataType::Float16, DataType::BFloat16]),
];
pub(super) const OUTPUT_DTYPES: &[(usize, &[DataType])] = &[(0, &[DataType::Float32])];

pub(super) struct Factory;

struct PackedMatMul {
    weights: Metadata,
    width: usize,
    depth: usize,
}

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{OP}: {detail}"))
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let weights = Metadata::from_node(node).map_err(invalid)?;
        let &[width, depth] = weights.shape() else {
            return Err(invalid("set shape to [output_width, input_width]"));
        };
        if width == 0 || depth == 0 || weights.dtype() != DataType::Float32 {
            return Err(invalid(
                "use positive weight dimensions and FLOAT projection",
            ));
        }
        Ok(Box::new(PackedMatMul {
            weights,
            width,
            depth,
        }))
    }
}

impl PackedMatMul {
    fn plan(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<TypedWorkspace<f32, 2>> {
        let [x, packed] = inputs else {
            return Err(invalid("bind activation X and packed weights W"));
        };
        let &[rows, depth] = x.shape else {
            return Err(invalid("bind X with shape [rows, input_width]"));
        };
        if depth != self.depth || x.dtype != DataType::Float32 {
            return Err(invalid(format!(
                "bind FLOAT X with input width {}",
                self.depth
            )));
        }
        match outputs {
            [] => {} // Workspace may be requested before allocating Y.
            [y] if y.shape == [rows, self.width] && y.dtype == DataType::Float32 => {}
            _ => {
                return Err(invalid(format!(
                    "bind FLOAT Y with shape [{rows}, {}]",
                    self.width
                )));
            }
        }
        self.weights
            .validate_input(packed.dtype, packed.shape)
            .map_err(invalid)?;
        let elements = rows.checked_mul(self.width).ok_or_else(|| {
            invalid("output element count overflows; reduce projection dimensions")
        })?;
        let scratch = if rows == 0 {
            0
        } else {
            Rows::new(OP, "X", x)?.scratch_len()
        };
        TypedWorkspace::new(OP, [("Y staging", elements), ("activation row", scratch)])
    }
}

impl Kernel for PackedMatMul {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Deferred)
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
        _: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        Ok(WorkspaceExecutionPreparation::Ready(
            self.plan(inputs, outputs)?.requirement(),
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        let [y] = outputs else {
            return Err(invalid("bind one FLOAT output Y"));
        };
        let plan = self.plan(inputs, std::slice::from_ref(y))?;
        let x = &inputs[0];
        if x.shape[0] == 0 {
            return Ok(());
        }
        let view = TensorView::new(
            DevicePtr(y.data.0.cast_const()),
            y.dtype,
            y.shape,
            y.strides,
            y.device,
        )
        .with_byte_offset(y.byte_offset);
        crate::strided::validate_host_storage::<f32>(OP, "Y", &view)?;
        let rows = Rows::new(OP, "X", x)?;
        let packed = packed_bank::Prepared::new(OP, "W", &inputs[1], &self.weights)?;
        // SAFETY: execution workspace is exclusively loaned and disjoint from
        // every tensor. Publish Y only after all input reads have finished.
        unsafe {
            plan.with_buffers(context.workspace(), |[staged, scratch]| {
                let bank = packed.read();
                for (row, out) in staged.chunks_exact_mut(self.width).enumerate() {
                    bank.project(0, rows.get(row, scratch)?, out);
                }
                crate::dtype::write_dense(y, staged)
                    .map_err(|error| invalid(format!("cannot publish Y: {error}")))
            })
        }
    }
}

pub(super) struct HalfFactory;

struct HalfWeightMatMul {
    width: usize,
    depth: usize,
    weight_dtype: DataType,
}

fn invalid_half(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{HALF_OP}: {detail}"))
}

impl KernelFactory for HalfFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let ([width, depth], weight_dtype) = half_metadata(node).map_err(invalid_half)?;
        Ok(Box::new(HalfWeightMatMul {
            width,
            depth,
            weight_dtype,
        }))
    }
}

impl HalfWeightMatMul {
    fn validate_shapes(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<usize> {
        let [x, w] = inputs else {
            return Err(invalid_half("bind FLOAT activation X and half weights W"));
        };
        let Some((&depth, leading)) = x.shape.split_last() else {
            return Err(invalid_half("X must have rank >= 1 ending with K"));
        };
        if x.dtype != DataType::Float32 || depth != self.depth {
            return Err(invalid_half(format!(
                "bind FLOAT X ending with K={}",
                self.depth
            )));
        }
        if w.dtype != self.weight_dtype || w.shape != [self.width, self.depth] {
            return Err(invalid_half(format!(
                "bind {:?} W with shape [{}, {}]",
                self.weight_dtype, self.width, self.depth
            )));
        }
        if !w.is_contiguous() {
            return Err(invalid_half("half weights W must be contiguous"));
        }
        let rows = onnx_runtime_ir::checked_numel(leading)
            .ok_or_else(|| invalid_half("X leading row count overflows"))?;
        match outputs {
            [] => {}
            [y] if y.dtype == DataType::Float32
                && y.shape.len() == x.shape.len()
                && y.shape[..leading.len()] == *leading
                && y.shape[leading.len()] == self.width => {}
            _ => {
                return Err(invalid_half(format!(
                    "bind FLOAT Y with leading shape {leading:?} and N={}",
                    self.width
                )));
            }
        }
        Ok(rows)
    }

    fn plan(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<TypedWorkspace<f32, 2>> {
        let rows = self.validate_shapes(inputs, outputs)?;
        let elements = rows
            .checked_mul(self.width)
            .ok_or_else(|| invalid_half("output element count overflows"))?;
        let scratch = if rows == 0 {
            0
        } else {
            Rows::new(HALF_OP, "X", &inputs[0])?.scratch_len()
        };
        TypedWorkspace::new(
            HALF_OP,
            [("Y staging", elements), ("activation row", scratch)],
        )
    }
}

impl Kernel for HalfWeightMatMul {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Deferred)
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
        _: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        Ok(WorkspaceExecutionPreparation::Ready(
            self.plan(inputs, outputs)?.requirement(),
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        let [y] = outputs else {
            return Err(invalid_half("bind one FLOAT output Y"));
        };
        let rows_count = self.validate_shapes(inputs, std::slice::from_ref(y))?;
        let plan = self.plan(inputs, std::slice::from_ref(y))?;
        if rows_count == 0 {
            return Ok(());
        }
        let x = &inputs[0];
        let w = &inputs[1];
        w.validate()?;
        if !w.data_ptr::<u16>().is_aligned() {
            return Err(invalid_half("half weights W must be 2-byte aligned"));
        }
        let view = TensorView::new(
            DevicePtr(y.data.0.cast_const()),
            y.dtype,
            y.shape,
            y.strides,
            y.device,
        )
        .with_byte_offset(y.byte_offset);
        crate::strided::validate_host_storage::<f32>(HALF_OP, "Y", &view)?;
        crate::dtype::validate_f32_widen_input(HALF_OP, w)?;
        let x_rows = Rows::new(HALF_OP, "X", x)?;
        let format = match self.weight_dtype {
            DataType::Float16 => HalfFormat::F16,
            DataType::BFloat16 => HalfFormat::Bf16,
            _ => unreachable!("half_metadata validates F16/BF16"),
        };
        let weight_elems = self.width * self.depth;
        // SAFETY: validate_host_storage and alignment checks prove W is a live
        // contiguous [N, K] u16 slice for the duration of this synchronous call.
        let w_bits = unsafe { std::slice::from_raw_parts(w.data_ptr::<u16>(), weight_elems) };
        // SAFETY: execution workspace is exclusively loaned and disjoint from
        // every tensor. Publish Y only after all input reads have finished.
        unsafe {
            plan.with_buffers(context.workspace(), |[staged, scratch]| {
                for (row, out) in staged.chunks_exact_mut(self.width).enumerate() {
                    let activation = x_rows.get(row, scratch)?;
                    #[cfg(any(
                        target_arch = "x86",
                        target_arch = "x86_64",
                        target_arch = "aarch64"
                    ))]
                    super::half_gemv::gemv_half_nk(
                        format, activation, w_bits, out, self.depth, self.width,
                    );
                    #[cfg(not(any(
                        target_arch = "x86",
                        target_arch = "x86_64",
                        target_arch = "aarch64"
                    )))]
                    {
                        for (col, slot) in out.iter_mut().enumerate() {
                            let w_row = &w_bits[col * self.depth..(col + 1) * self.depth];
                            let mut sum = 0.0f32;
                            for (&a, &bits) in activation.iter().zip(w_row) {
                                let wv = match format {
                                    HalfFormat::F16 => half::f16::from_bits(bits).to_f32(),
                                    HalfFormat::Bf16 => f32::from_bits((bits as u32) << 16),
                                };
                                sum = wv.mul_add(a, sum);
                            }
                            *slot = sum;
                        }
                    }
                }
                crate::dtype::write_dense(y, staged)
                    .map_err(|error| invalid_half(format!("cannot publish Y: {error}")))
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::{Owned, PreparedTestKernel};
    use onnx_runtime_ir::{Attribute, Graph, NodeId, graph_rewrite::PassContext, static_shape};

    #[test]
    fn transposed_half_matmul_matches_scalar_reference_for_f16_and_bf16() {
        for (dtype, make_w) in [
            (
                DataType::Float16,
                Owned::f16 as fn(&[usize], &[f32]) -> Owned,
            ),
            (
                DataType::BFloat16,
                Owned::bf16 as fn(&[usize], &[f32]) -> Owned,
            ),
        ] {
            for (rows, width, depth) in [(1, 7, 35), (3, 19, 67)] {
                let mut node = Node::new(NodeId(0), HALF_OP, vec![], vec![]);
                node.domain = onnx_runtime_ir::RUNTIME_DOMAIN.into();
                node.version = Some(1);
                node.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![width as i64, depth as i64]),
                );
                node.attributes
                    .insert("weight_dtype".into(), Attribute::Int(dtype as i64));
                let kernel = HalfFactory.create(&node, &[]).unwrap();

                let x_vals: Vec<f32> = (0..rows * depth)
                    .map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.125)
                    .collect();
                let w_vals: Vec<f32> = (0..width * depth)
                    .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.0625)
                    .collect();
                let x = Owned::f32(&[rows, depth], &x_vals);
                let w = make_w(&[width, depth], &w_vals);
                let mut y = Owned::zeros_f32(&[rows, width]);
                kernel
                    .execute_prepared(&[x.view(), w.view()], &mut [y.view_mut()])
                    .unwrap();

                let w_roundtrip: Vec<f32> = w_vals
                    .iter()
                    .map(|&v| match dtype {
                        DataType::Float16 => half::f16::from_f32(v).to_f32(),
                        DataType::BFloat16 => half::bf16::from_f32(v).to_f32(),
                        _ => unreachable!(),
                    })
                    .collect();
                let mut expected = vec![0.0f32; rows * width];
                for r in 0..rows {
                    for c in 0..width {
                        let mut sum = 0.0f32;
                        for k in 0..depth {
                            sum = w_roundtrip[c * depth + k].mul_add(x_vals[r * depth + k], sum);
                        }
                        expected[r * width + c] = sum;
                    }
                }
                let got = y.to_f32();
                for (idx, (&a, &b)) in got.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "{dtype:?} rows={rows} width={width} depth={depth} idx={idx}: got={a} expected={b}"
                    );
                }
            }
        }
    }

    #[test]
    fn cpu_optimizer_fuses_bf16_cast_transpose_matmul_into_transposed_half_matmul() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 21);
        let x = graph.create_value(DataType::Float32, static_shape([1, 16]));
        let w = graph.create_value(DataType::BFloat16, static_shape([8, 16]));
        let w_f32 = graph.create_value(DataType::Float32, static_shape([8, 16]));
        let w_t = graph.create_value(DataType::Float32, static_shape([16, 8]));
        let y = graph.create_value(DataType::Float32, static_shape([1, 8]));
        graph.add_input(x);
        graph.add_input(w);
        graph.add_output(y);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(w)], vec![w_f32]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast);
        graph.insert_node(Node::new(
            NodeId(1),
            "Transpose",
            vec![Some(w_f32)],
            vec![w_t],
        ));
        graph.insert_node(Node::new(
            NodeId(2),
            "MatMul",
            vec![Some(x), Some(w_t)],
            vec![y],
        ));

        let ctx = PassContext::default();
        for pass in crate::optimizer::cpu_compute_optimization_passes() {
            pass.run(&mut graph, &ctx).unwrap();
        }
        assert!(
            graph
                .nodes
                .values()
                .any(|n| n.domain == onnx_runtime_ir::RUNTIME_DOMAIN && n.op_type == HALF_OP),
            "expected {HALF_OP} after cpu_compute_optimization_passes, got: {:?}",
            graph
                .nodes
                .values()
                .map(|n| (&n.domain, &n.op_type))
                .collect::<Vec<_>>()
        );
    }
}
