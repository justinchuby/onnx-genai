use onnx_runtime_ep_api::{
    DevicePtr, EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut,
    TensorView, WorkspaceExecutionPreparation, WorkspacePreparation, WorkspaceRequirement,
    WorkspaceView,
};
use onnx_runtime_ir::routed_moe::{BankEncoding as BankFormat, OP, THRESHOLD};
use onnx_runtime_ir::{Attribute, DataType, Node, Shape};

mod banks;
use banks::{Bank, Dot, Prepared};
mod geometry;
mod tiles;
use super::host_rows::Rows;
use geometry::Geometry;
struct Actual<'a> {
    x: Rows<'a>,
    router: Rows<'a>,
    first: Prepared<'a>,
    down: Prepared<'a>,
}

pub(crate) struct Factory;

struct SelectedLogits {
    alpha: f32,
    beta: f32,
    limit: f32,
}
struct SoftmaxFirst;
struct RoutedMoe<S = SelectedLogits> {
    k: usize,
    semantics: S,
    first: BankFormat,
    down: BankFormat,
}

impl KernelFactory for Factory {
    fn create(&self, n: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        RoutedMoe::<SelectedLogits>::parse(n).map(|config| Box::new(config) as Box<dyn Kernel>)
    }

    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _input_shapes: &[Shape],
        _input_dtypes: &[DataType],
    ) -> Option<String> {
        RoutedMoe::<SelectedLogits>::parse(node)
            .err()
            .map(|error| error.to_string())
    }
}

impl RoutedMoe<SelectedLogits> {
    fn parse(n: &Node) -> Result<Self> {
        if let Some(key) = n.attributes.keys().find(|key| {
            !matches!(
                key.as_str(),
                "k" | "alpha"
                    | "beta"
                    | "limit"
                    | "first_format"
                    | "first_block"
                    | "first_zero"
                    | "first_shape"
                    | "down_format"
                    | "down_block"
                    | "down_zero"
                    | "down_shape"
            )
        }) {
            return Err(error(format!(
                "unsupported attribute {key:?}; use explicit routing/activation and bank encoding attributes"
            )));
        }
        let integer = |key| n.attr(key).and_then(Attribute::as_int);
        let positive = |key| {
            integer(key)
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| error(format!("{key} must be a positive INT64")))
        };
        let float = |key| match n.attr(key) {
            Some(Attribute::Float(v)) if v.is_finite() => Ok(*v),
            _ => Err(error(format!("{key} must be a finite FLOAT"))),
        };
        let limit = float("limit")?;
        if limit <= 0.0 {
            return Err(error("limit must be positive"));
        }
        Ok(Self {
            k: positive("k")?,
            semantics: SelectedLogits {
                alpha: float("alpha")?,
                beta: float("beta")?,
                limit,
            },
            first: BankFormat::from_node(n, "first").map_err(error)?,
            down: BankFormat::from_node(n, "down").map_err(error)?,
        })
    }
}

impl<S: Semantics> RoutedMoe<S> {
    fn error(message: impl std::fmt::Display) -> EpError {
        error_for(S::OP, message)
    }
    // Empty token batches still validate descriptors and affine scale values,
    // but never construct row loans, decode packed blocks, or request scratch.
    fn validate_empty(&self, inputs: &[TensorView], out: &TensorMut, g: &Geometry) -> Result<()> {
        for (name, view) in [("X", &inputs[0]), ("router", &inputs[1])] {
            crate::strided::validate_host_storage::<f32>(S::OP, name, view)?;
        }
        let output = TensorView::new(
            DevicePtr(out.data.0.cast_const()),
            out.dtype,
            out.shape,
            out.strides,
            out.device,
        )
        .with_byte_offset(out.byte_offset);
        crate::strided::validate_host_storage::<f32>(S::OP, "Y", &output)?;
        let (first, down) = self.prepare_banks(inputs, g)?;
        for (name, bank) in [
            ("first expert bank (inputs 2..4)", first),
            ("down expert bank (inputs 5..7)", down),
        ] {
            // Packed preparation has already checked the complete descriptor.
            // Only affine encodings have payload-level scale invariants.
            if let Prepared::Affine(bank) = bank {
                bank.validate()
                    .map_err(|e| Self::error(format!("{name}: {e}")))?;
            }
        }
        Ok(())
    }
    fn prepare_banks<'a>(
        &'a self,
        inputs: &'a [TensorView<'a>],
        g: &Geometry,
    ) -> Result<(Prepared<'a>, Prepared<'a>)> {
        let first = Prepared::new(
            S::OP,
            &self.first,
            &inputs[2..5],
            [g.experts, g.inter2, g.hidden],
        )
        .map_err(|e| Self::error(format!("first expert bank (inputs 2..4): {e}")))?;
        let down = Prepared::new(
            S::OP,
            &self.down,
            &inputs[5..8],
            [g.experts, g.hidden, g.intermediate],
        )
        .map_err(|e| Self::error(format!("down expert bank (inputs 5..7): {e}")))?;
        Ok((first, down))
    }
    fn actual<'a>(
        &'a self,
        inputs: &'a [TensorView<'a>],
        out: &TensorMut,
        g: &Geometry,
    ) -> Result<Actual<'a>> {
        let x = Rows::new(S::OP, "X", &inputs[0])?;
        let router = Rows::new(S::OP, "router", &inputs[1])?;
        let output = TensorView::new(
            DevicePtr(out.data.0.cast_const()),
            out.dtype,
            out.shape,
            out.strides,
            out.device,
        )
        .with_byte_offset(out.byte_offset);
        crate::strided::validate_host_storage::<f32>(S::OP, "Y", &output)?;
        let (first, down) = self.prepare_banks(inputs, g)?;
        Ok(Actual {
            x,
            router,
            first,
            down,
        })
    }
    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let metadata = inputs
            .iter()
            .map(|x| TensorMetadata::new(x.dtype, x.shape, !x.is_absent()))
            .collect::<smallvec::SmallVec<[_; 8]>>();
        let facts = outputs
            .iter()
            .map(OutputMetadata::from_view)
            .collect::<smallvec::SmallVec<[_; 1]>>();
        let g = Geometry::new(self, &metadata, &facts)?;
        if g.tokens == 0 {
            return self.validate_empty(inputs, &outputs[0], &g);
        }
        let actual = self.actual(inputs, &outputs[0], &g)?;
        S::execute(self, &g, actual, workspace, &mut outputs[0])
    }
    fn run_serial(
        &self,
        g: &Geometry,
        actual: Actual<'_>,
        workspace: Option<WorkspaceView>,
        output: &mut TensorMut,
    ) -> Result<()> {
        let plan = S::plan(
            g,
            self.k,
            actual.x.scratch_len(),
            actual.router.scratch_len(),
        )?;
        // SAFETY: execution owner supplies exclusive Host workspace disjoint
        // from tensors. Complete binding precedes every source value read.
        unsafe {
            plan.with_buffers(
                workspace,
                |[y, x_scratch, router_scratch, phase_a, phase_b, phase_c], indices| {
                    let first = actual.first.validate().map_err(|e| {
                        Self::error(format!("first expert bank (inputs 2..4): {e}"))
                    })?;
                    let down = actual
                        .down
                        .validate()
                        .map_err(|e| Self::error(format!("down expert bank (inputs 5..7): {e}")))?;
                    // Resolve the encoding pair once, outside all token/expert/
                    // column loops. The shared core is statically dispatched.
                    let buffers = [
                        &mut *y,
                        x_scratch,
                        router_scratch,
                        phase_a,
                        phase_b,
                        phase_c,
                    ];
                    match (first, down) {
                        (Bank::Affine(first), Bank::Affine(down)) => S::compute(
                            self,
                            g,
                            (&actual.x, &actual.router),
                            (&first, &down),
                            buffers,
                            indices,
                        )?,
                        (Bank::Affine(first), Bank::Packed(down)) => S::compute(
                            self,
                            g,
                            (&actual.x, &actual.router),
                            (&first, &down),
                            buffers,
                            indices,
                        )?,
                        (Bank::Packed(first), Bank::Affine(down)) => S::compute(
                            self,
                            g,
                            (&actual.x, &actual.router),
                            (&first, &down),
                            buffers,
                            indices,
                        )?,
                        (Bank::Packed(first), Bank::Packed(down)) => S::compute(
                            self,
                            g,
                            (&actual.x, &actual.router),
                            (&first, &down),
                            buffers,
                            indices,
                        )?,
                    }
                    super::write_dense_f32(output, y)
                },
            )
        }
    }
}
impl RoutedMoe {
    fn route<'a>(
        &self,
        logits: &[f32],
        indices: &'a mut [usize],
        selected_logits: &mut [f32],
        probabilities: &mut [f32],
    ) -> &'a [usize] {
        // TopK on the reversed expert axis picks larger original IDs on ties.
        let order = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then_with(|| b.cmp(a));
        if self.k < indices.len() {
            indices.select_nth_unstable_by(self.k, order);
        }
        let selected = &mut indices[..self.k];
        selected.sort_unstable_by(order);
        for (p, &id) in selected_logits.iter_mut().zip(selected.iter()) {
            *p = logits[id];
        }
        super::softmax::softmax_rows(selected_logits, probabilities, 1, self.k);
        selected
    }
    fn activate(&self, gate: f32, up: f32) -> f32 {
        // ONNX Min propagates NaN, unlike f32::min.
        let gate = if gate > self.semantics.limit {
            self.semantics.limit
        } else {
            gate
        };
        let up = up.clamp(-self.semantics.limit, self.semantics.limit) + self.semantics.beta;
        let z = self.semantics.alpha * gate;
        let exp = (-z.abs()).exp();
        let sigmoid = if z >= 0.0 {
            1.0 / (1.0 + exp)
        } else {
            exp / (1.0 + exp)
        };
        (gate * sigmoid) * up
    }
    #[allow(clippy::too_many_arguments)]
    fn add_expert<A: Dot, B: Dot>(
        &self,
        g: &Geometry,
        banks: (&A, &B),
        token: &[f32],
        activated: &mut [f32],
        output: &mut [f32],
        route: (usize, f32),
        decode: &mut [f32; 256],
    ) {
        let (expert, probability) = route;
        let (first, down) = banks;
        for (col, act) in activated.iter_mut().enumerate() {
            let row = expert * g.inter2 + col * 2;
            let gate = first.dot(row, token, decode);
            let up = first.dot(row + 1, token, decode);
            *act = self.activate(gate, up);
        }
        for (col, sum) in output.iter_mut().enumerate() {
            *sum += down.dot(expert * g.hidden + col, activated, decode) * probability;
        }
    }
    fn compute<A: Dot, B: Dot>(
        &self,
        g: &Geometry,
        rows: (&Rows<'_>, &Rows<'_>),
        banks: (&A, &B),
        buffers: [&mut [f32]; 6],
        indices: &mut [usize],
    ) -> Result<()> {
        let (x, router) = rows;
        let (first, down) = banks;
        let [
            y,
            x_scratch,
            router_scratch,
            selected_logits,
            probabilities,
            activated,
        ] = buffers;
        let mut decode = [0f32; 256];
        for (id, index) in indices.iter_mut().enumerate() {
            *index = id;
        }
        let hidden = g.hidden;
        for (row, output) in y.chunks_exact_mut(hidden).enumerate() {
            let token = x.get(row, x_scratch)?;
            let logits = router.get(row, router_scratch)?;
            let selected = self.route(logits, indices, selected_logits, probabilities);
            for (&expert, &p) in selected.iter().zip(probabilities.iter()) {
                if p.partial_cmp(&THRESHOLD) != Some(std::cmp::Ordering::Greater) {
                    continue;
                }
                self.add_expert(
                    g,
                    (first, down),
                    token,
                    activated,
                    output,
                    (expert, p),
                    &mut decode,
                );
            }
        }
        Ok(())
    }
}
impl<S: Semantics> Kernel for RoutedMoe<S> {
    fn supports_strided_input(&self, index: usize) -> bool {
        index < 8
            && match index {
                2 => matches!(self.first, BankFormat::Affine { .. }),
                5 => matches!(self.down, BankFormat::Affine { .. }),
                _ => true,
            }
    }
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let g = Geometry::new(self, inputs, outputs)?;
        if g.tokens == 0 {
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
        }
        S::plan(&g, self.k, g.hidden, g.experts)?;
        Ok(WorkspacePreparation::Deferred)
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        facts: &[OutputMetadata<'_>],
        _cached: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        let g = Geometry::new(self, metadata, facts)?;
        if inputs.len() == 8 && outputs.len() == 1 {
            for (index, (view, meta)) in inputs.iter().zip(metadata).enumerate() {
                if !view.is_absent() != meta.present
                    || meta.present && (view.dtype != meta.dtype || view.shape != meta.shape)
                {
                    return Err(Self::error(format!(
                        "input {index} differs from prepared metadata; refresh workspace for the actual bindings"
                    )));
                }
            }
            if outputs[0].is_absent()
                || outputs[0].dtype != DataType::Float32
                || outputs[0].shape != metadata[0].shape
            {
                return Err(Self::error(
                    "Y differs from prepared FLOAT X geometry; bind a matching output and refresh metadata",
                ));
            }
            if g.tokens == 0 {
                self.validate_empty(inputs, &outputs[0], &g)?;
                return Ok(WorkspaceExecutionPreparation::Ready(
                    WorkspaceRequirement::NONE,
                ));
            }
            let actual = self.actual(inputs, &outputs[0], &g)?;
            let x_row = actual.x.scratch_len();
            let router_row = actual.router.scratch_len();
            let requirement = S::requirement(self, &g, x_row, router_row)?;
            return Ok(WorkspaceExecutionPreparation::Ready(requirement));
        }
        if g.tokens == 0 {
            return Ok(WorkspaceExecutionPreparation::Ready(
                WorkspaceRequirement::NONE,
            ));
        }
        Ok(WorkspaceExecutionPreparation::Ready(
            S::plan(&g, self.k, g.hidden, g.experts)?.requirement(),
        ))
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }
    fn execute_with_workspace(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        self.run(inputs, outputs, workspace)
    }
}

fn error_for(op: &str, message: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{op}: {message}"))
}
fn error(message: impl std::fmt::Display) -> EpError {
    error_for(OP, message)
}

trait Semantics: Sized + Send + Sync + 'static {
    const OP: &'static str;
    const ACTIVATION_RANKS: &'static [usize];
    fn plan(
        g: &Geometry,
        k: usize,
        x_row: usize,
        router_row: usize,
    ) -> Result<super::typed_workspace::ValueIndexWorkspace<f32, 6>>;
    fn requirement(
        config: &RoutedMoe<Self>,
        g: &Geometry,
        x_row: usize,
        router_row: usize,
    ) -> Result<WorkspaceRequirement> {
        Ok(Self::plan(g, config.k, x_row, router_row)?.requirement())
    }
    fn execute(
        config: &RoutedMoe<Self>,
        g: &Geometry,
        actual: Actual<'_>,
        workspace: Option<WorkspaceView>,
        output: &mut TensorMut,
    ) -> Result<()>;
    fn compute<A: Dot, B: Dot>(
        config: &RoutedMoe<Self>,
        g: &Geometry,
        rows: (&Rows<'_>, &Rows<'_>),
        banks: (&A, &B),
        buffers: [&mut [f32]; 6],
        indices: &mut [usize],
    ) -> Result<()>;
}
impl Semantics for SelectedLogits {
    const OP: &'static str = OP;
    const ACTIVATION_RANKS: &'static [usize] = &[2, 3];
    fn plan(
        g: &Geometry,
        k: usize,
        x_row: usize,
        router_row: usize,
    ) -> Result<super::typed_workspace::ValueIndexWorkspace<f32, 6>> {
        g.plan(k, x_row, router_row)
    }
    fn requirement(
        config: &RoutedMoe<Self>,
        g: &Geometry,
        x_row: usize,
        router_row: usize,
    ) -> Result<WorkspaceRequirement> {
        let mut requirement = g.plan(config.k, x_row, router_row)?.requirement();
        if g.tokens > 1
            && (matches!(config.first, BankFormat::Packed(_))
                || matches!(config.down, BankFormat::Packed(_)))
        {
            requirement.capacity =
                tiles::TilePlan::preferred_capacity(g, config.k, x_row, router_row)?;
        }
        Ok(requirement)
    }
    fn execute(
        config: &RoutedMoe<Self>,
        g: &Geometry,
        actual: Actual<'_>,
        workspace: Option<WorkspaceView>,
        output: &mut TensorMut,
    ) -> Result<()> {
        if g.tokens > 1
            && (matches!(config.first, BankFormat::Packed(_))
                || matches!(config.down, BankFormat::Packed(_)))
            && let Some(tile) = tiles::TilePlan::select(
                g,
                config.k,
                actual.x.scratch_len(),
                actual.router.scratch_len(),
                workspace,
            )?
        {
            return tile.run(config, g, actual, workspace, output);
        }
        config.run_serial(g, actual, workspace, output)
    }
    fn compute<A: Dot, B: Dot>(
        config: &RoutedMoe<Self>,
        g: &Geometry,
        rows: (&Rows<'_>, &Rows<'_>),
        banks: (&A, &B),
        buffers: [&mut [f32]; 6],
        indices: &mut [usize],
    ) -> Result<()> {
        config.compute(g, rows, banks, buffers, indices)
    }
}
pub(crate) mod softmax_first;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use crate::kernels::testutil::PreparedTestKernel;
    #[test]
    fn malformed_scale_reports_the_actual_projection_before_output_writes() {
        let kernel = RoutedMoe {
            k: 1,
            semantics: SelectedLogits {
                alpha: 1.,
                beta: 0.,
                limit: 7.,
            },
            first: BankFormat::Affine { block: 1, zero: 7 },
            down: BankFormat::Affine { block: 1, zero: 7 },
        };
        for first_bad in [true, false] {
            let x = Owned::f32(&[1, 2], &[1., 2.]);
            let router = Owned::f32(&[1, 1], &[0.]);
            let w1 = Owned::u8(&[1, 4, 1], &[0x88; 4]);
            let z1 = Owned::u8(&[1, 4, 1], &[0x77; 4]);
            let w2 = Owned::u8(&[1, 2, 1], &[0x88; 2]);
            let z2 = Owned::u8(&[1, 2, 1], &[0x77; 2]);
            let mut scales1 = [1.; 8];
            let mut scales2 = [1.; 4];
            if first_bad {
                scales1[0] = 0.;
            } else {
                scales2[0] = 0.;
            }
            let s1 = Owned::f32(&[1, 4, 2], &scales1);
            let s2 = Owned::f32(&[1, 2, 2], &scales2);
            let mut out = Owned::f32(&[1, 2], &[123.; 2]);
            let error = kernel
                .execute_prepared(
                    &[
                        x.view(),
                        router.view(),
                        w1.view(),
                        s1.view(),
                        z1.view(),
                        w2.view(),
                        s2.view(),
                        z2.view(),
                    ],
                    &mut [out.view_mut()],
                )
                .unwrap_err();
            let message = error.to_string();
            assert!(
                message.contains(if first_bad {
                    "first expert bank (inputs 2..4)"
                } else {
                    "down expert bank (inputs 5..7)"
                }),
                "{message}"
            );
            assert!(message.contains("positive and finite"), "{message}");
            assert_eq!(out.to_f32(), [123.; 2]);
        }
    }
}

#[cfg(test)]
#[path = "routed_moe/tests.rs"]
mod workspace_tests;

#[cfg(test)]
#[path = "routed_moe/packed_tests.rs"]
mod packed_tests;
