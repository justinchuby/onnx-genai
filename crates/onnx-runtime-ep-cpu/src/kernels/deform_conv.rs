//! DeformConv with bounded spatial panels and native GEMM.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::deform_conv::{Attributes, Geometry, validate_types};
use onnx_runtime_ir::{DataType, Node};

use crate::dtype::{to_dense, to_dense_f32_widen, write_dense, write_dense_f32_narrow};

const OP: &str = "DeformConv";
#[path = "deform_conv_workspace.rs"]
mod workspace;

pub struct Factory(pub u64, pub crate::backend::CpuBackend);

struct DeformConv {
    backend: crate::backend::CpuBackend,
    attrs: Attributes,
    version: u64,
}

fn fail(detail: String) -> EpError {
    EpError::KernelFailed(format!("{OP}: {detail}"))
}

impl KernelFactory for Factory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        shapes: &[onnx_runtime_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        onnx_runtime_ir::deform_conv::validate_claim(node, self.0, shapes, input_dtypes)
            .err()
            .map(|reason| format!("DeformConv: {reason}"))
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(DeformConv {
            backend: self.1,
            attrs: Attributes::parse(node).map_err(fail)?,
            version: self.0,
        }))
    }
}

impl DeformConv {
    fn execute_bound(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<onnx_runtime_ep_api::WorkspaceView>,
    ) -> Result<()> {
        super::check_arity(OP, inputs, outputs, 3, 5, 1)?;
        let slots = std::array::from_fn(|i| inputs.get(i).filter(|v| !v.is_absent()));
        validate_types(
            self.version,
            slots.map(|s| s.map(|t| t.dtype)),
            Some(outputs[0].dtype),
        )
        .map_err(fail)?;
        let g = self
            .attrs
            .resolve(slots.map(|s| s.map(|t| t.shape)))
            .map_err(fail)?;
        if g.output != outputs[0].shape {
            return Err(fail(format!(
                "Y shape {:?}, expected {:?}",
                outputs[0].shape, g.output
            )));
        }
        if g.output.contains(&0) {
            return Ok(());
        }
        let [Some(x), Some(w), Some(offset), b, mask] = slots else {
            unreachable!("geometry checks required inputs");
        };
        if x.dtype == DataType::Float64 {
            let plan = workspace::Plan::<f64>::new(&g, self.backend)?;
            let mut bound = unsafe { plan.bind(workspace) }?;
            let x = to_dense::<f64>(x)?;
            let w = to_dense::<f64>(w)?;
            let offset = to_dense::<f64>(offset)?;
            let b = b.map(to_dense::<f64>).transpose()?;
            let mask = mask.map(to_dense::<f64>).transpose()?;
            run(
                &g,
                &x,
                &w,
                &offset,
                b.as_deref(),
                mask.as_deref(),
                &mut bound,
            )?;
            write_dense(&mut outputs[0], bound.output())
        } else {
            let plan = workspace::Plan::<f32>::new(&g, self.backend)?;
            let mut bound = unsafe { plan.bind(workspace) }?;
            let load = |v| to_dense_f32_widen(OP, v);
            let x = load(x)?;
            let w = load(w)?;
            let offset = load(offset)?;
            let b = b.map(load).transpose()?;
            let mask = mask.map(load).transpose()?;
            run(
                &g,
                &x,
                &w,
                &offset,
                b.as_deref(),
                mask.as_deref(),
                &mut bound,
            )?;
            write_dense_f32_narrow(OP, &mut outputs[0], bound.output())
        }
    }
}

impl Kernel for DeformConv {
    fn workspace_requirement(
        &self,
        inputs: &[onnx_runtime_ep_api::TensorMetadata<'_>],
        _outputs: &[onnx_runtime_ep_api::OutputMetadata<'_>],
    ) -> Result<onnx_runtime_ep_api::WorkspacePreparation> {
        let slots: [Option<&onnx_runtime_ep_api::TensorMetadata<'_>>; 5] =
            std::array::from_fn(|i| inputs.get(i).filter(|v| v.present));
        validate_types(self.version, slots.map(|v| v.map(|v| v.dtype)), None).map_err(fail)?;
        let g = self
            .attrs
            .resolve(slots.map(|v| v.map(|v| v.shape)))
            .map_err(fail)?;
        let req = if slots[0].is_some_and(|v| v.dtype == DataType::Float64) {
            workspace::Plan::<f64>::new(&g, self.backend)?.requirement()
        } else {
            workspace::Plan::<f32>::new(&g, self.backend)?.requirement()
        };
        Ok(onnx_runtime_ep_api::WorkspacePreparation::Ready(req))
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.execute_bound(inputs, outputs, workspace)
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_bound(inputs, outputs, None)
    }
}

trait Number:
    Copy + Default + Into<f64> + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self>
{
    fn from_f64(x: f64) -> Self;
    type Phase;
    fn phase(
        m: usize,
        k: usize,
        n: usize,
        backend: crate::backend::CpuBackend,
    ) -> Result<Self::Phase>;
    fn region(phase: &Self::Phase) -> std::alloc::Layout;
    fn multiply(
        phase: &Self::Phase,
        w: &[Self],
        panel: &[Self],
        y: &mut [Self],
        scratch: &mut crate::kernels::decoded_projection::ProjectionScratch<'_>,
    ) -> Result<()>;
}

impl Number for f32 {
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    type Phase = Option<super::matmul::dense_workspace::Plan>;
    fn phase(
        m: usize,
        k: usize,
        n: usize,
        backend: crate::backend::CpuBackend,
    ) -> Result<Self::Phase> {
        if m <= 1 || k == 0 || n == 0 {
            return Ok(None);
        }
        super::matmul::dense_workspace::Plan::tiered(
            backend,
            m,
            k,
            n,
            super::matmul::dense_workspace::Scheduling::Serial,
        )
        .map(Some)
    }
    fn region(phase: &Self::Phase) -> std::alloc::Layout {
        phase
            .as_ref()
            .map_or(std::alloc::Layout::new::<()>(), |p| p.region())
    }
    fn multiply(
        phase: &Self::Phase,
        w: &[Self],
        panel: &[Self],
        y: &mut [Self],
        scratch: &mut crate::kernels::decoded_projection::ProjectionScratch<'_>,
    ) -> Result<()> {
        if let Some(plan) = phase {
            plan.run_available(w, panel, y, scratch)
        } else {
            direct_dot(w, panel, y, w.len(), y.len());
            Ok(())
        }
    }
}

impl Number for f64 {
    fn from_f64(x: f64) -> Self {
        x
    }
    type Phase = [usize; 2];
    fn phase(
        _: usize,
        k: usize,
        n: usize,
        _backend: crate::backend::CpuBackend,
    ) -> Result<Self::Phase> {
        Ok([k, n])
    }
    fn region(_: &Self::Phase) -> std::alloc::Layout {
        std::alloc::Layout::new::<()>()
    }
    fn multiply(
        phase: &Self::Phase,
        w: &[Self],
        panel: &[Self],
        y: &mut [Self],
        _: &mut crate::kernels::decoded_projection::ProjectionScratch<'_>,
    ) -> Result<()> {
        let [k, n] = *phase;
        for (weights, row) in w.chunks_exact(k).zip(y.chunks_exact_mut(n)) {
            direct_dot(weights, panel, row, k, n);
        }
        Ok(())
    }
}

fn direct_dot<T: Number>(weights: &[T], panel: &[T], y: &mut [T], k: usize, n: usize) {
    y.fill(T::default());
    for (j, &w) in weights[..k].iter().enumerate() {
        for (sum, &x) in y.iter_mut().zip(&panel[j * n..][..n]) {
            *sum = *sum + w * x;
        }
    }
}

fn run<T: Number>(
    g: &Geometry,
    x: &[T],
    w: &[T],
    offsets: &[T],
    bias: Option<&[T]>,
    mask: Option<&[T]>,
    execution: &mut workspace::Bound<'_, '_, T>,
) -> Result<()> {
    let m = g.output_per_group;
    let k = g.input_per_group * g.kernel_spatial;
    let output_channels = g.output[1];
    let spatial = g.output_spatial;
    let workspace::Parts {
        plan,
        y,
        panel,
        tmp,
        neighbors,
        bilinear,
        scratch,
    } = execution.parts();
    if k == 0 {
        if let Some(bias) = bias {
            for (i, plane) in y.chunks_exact_mut(spatial).enumerate() {
                plane.fill(bias[i % output_channels]);
            }
        }
        return Ok(());
    }
    let tile = plan.tile;
    let reuse_stencils = plan.reuse_stencils;
    let groups = output_channels / m;
    let tiles = spatial.div_ceil(tile);
    let (outer, inner) = if reuse_stencils {
        (tiles, groups)
    } else {
        (groups, tiles)
    };
    for batch in 0..g.output[0] {
        for i in 0..outer {
            let mut cached_og = None;
            for j in 0..inner {
                let (group, tile_index) = if reuse_stencils { (j, i) } else { (i, j) };
                let start = tile_index * tile;
                let n = tile.min(spatial - start);
                let first = group * g.input_per_group;
                let last = first + g.input_per_group;
                let mut c = first;
                while c < last {
                    let og = c / g.input_per_offset_group;
                    let end = last.min((og + 1) * g.input_per_offset_group);
                    for j in 0..g.kernel_spatial {
                        let mask_plane =
                            (batch * g.mask_channels + og * g.kernel_spatial + j) * spatial;
                        if let [h, w] = g.axes.as_slice() {
                            let kh = j / w.kernel * h.dilation;
                            let kw = j % w.kernel * w.dilation;
                            let offset_plane = mask_plane * 2;
                            let slot = if reuse_stencils { j * tile } else { 0 };
                            let stencils = &mut bilinear[slot..][..n];
                            if cached_og != Some(og) {
                                for (p, entry) in stencils.iter_mut().enumerate() {
                                    let point = start + p;
                                    let y = ((point / w.output) * h.stride + kh) as f64
                                        - h.pad as f64
                                        + offsets[offset_plane + point].into();
                                    let x = ((point % w.output) * w.stride + kw) as f64
                                        - w.pad as f64
                                        + offsets[offset_plane + spatial + point].into();
                                    *entry = axis_neighbors(y, h.input, w.input)
                                        .zip(axis_neighbors(x, w.input, 1))
                                        .map(|(r, c)| Bilinear::new(r, c));
                                }
                            }
                            let modulation = mask.map(|v| &v[mask_plane + start..][..n]);
                            for ic in c..end {
                                let plane = (batch * g.input_channels + ic) * g.input_spatial;
                                let source = &x[plane..][..g.input_spatial];
                                let row =
                                    &mut panel[((ic - first) * g.kernel_spatial + j) * n..][..n];
                                for (p, (dst, stencil)) in
                                    row.iter_mut().zip(&*stencils).enumerate()
                                {
                                    let value = stencil.map_or(T::default(), |s| s.sample(source));
                                    *dst = modulation.map_or(value, |m| value * m[p]);
                                }
                            }
                            continue;
                        }
                        for p in 0..n {
                            let point = start + p;
                            let offset = (batch * g.offset_channels
                                + (og * g.kernel_spatial + j) * g.axes.len())
                                * spatial
                                + point;
                            let valid = stencil(g, offsets, offset, j, point, neighbors);
                            let modulation =
                                mask.map_or(T::from_f64(1.0), |v| v[mask_plane + point]);
                            for ic in c..end {
                                let value = if valid {
                                    let plane = (batch * g.input_channels + ic) * g.input_spatial;
                                    sample(&x[plane..][..g.input_spatial], neighbors, 0)
                                } else {
                                    T::default()
                                };
                                panel[((ic - first) * g.kernel_spatial + j) * n + p] =
                                    value * modulation;
                            }
                        }
                    }
                    cached_og = reuse_stencils.then_some(og);
                    c = end;
                }
                T::multiply(
                    if n == tile { &plan.full } else { &plan.tail },
                    &w[group * m * k..][..m * k],
                    &panel[..k * n],
                    &mut tmp[..m * n],
                    scratch,
                )?;
                for oc in 0..m {
                    let channel = group * m + oc;
                    let b = bias.map_or(T::default(), |v| v[channel]);
                    let base = (batch * output_channels + channel) * spatial + start;
                    for (dst, &src) in y[base..][..n].iter_mut().zip(&tmp[oc * n..][..n]) {
                        *dst = src + b;
                    }
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Neighbors {
    lo: Option<usize>,
    hi: Option<usize>,
    frac: f64,
}

#[derive(Clone, Copy)]
struct Bilinear<T> {
    indices: [usize; 4],
    row: [T; 2],
    col: [T; 2],
}

impl<T: Number> Bilinear<T> {
    #[inline]
    fn new(row: Neighbors, col: Neighbors) -> Self {
        let index = |r: Option<usize>, c| r.zip(c).map_or(usize::MAX, |(r, c)| r + c);
        Self {
            indices: [
                index(row.lo, col.lo),
                index(row.lo, col.hi),
                index(row.hi, col.lo),
                index(row.hi, col.hi),
            ],
            row: [T::from_f64(1.0 - row.frac), T::from_f64(row.frac)],
            col: [T::from_f64(1.0 - col.frac), T::from_f64(col.frac)],
        }
    }

    #[inline]
    fn sample(self, x: &[T]) -> T {
        let [a, b, c, d] = self.indices.map(|i| x.get(i).copied().unwrap_or_default());
        (a * self.col[0] + b * self.col[1]) * self.row[0]
            + (c * self.col[0] + d * self.col[1]) * self.row[1]
    }
}

#[inline]
fn axis_neighbors(position: f64, size: usize, pitch: usize) -> Option<Neighbors> {
    if size == 0 || !(position > -1.0 && position < size as f64) {
        return None;
    }
    if position < 0.0 {
        return Some(Neighbors {
            lo: None,
            hi: Some(0),
            frac: position + 1.0,
        });
    }
    let low = position as usize;
    let lo = Some(low * pitch);
    let frac = position - low as f64;
    let hi = (frac != 0.0 && low + 1 < size).then(|| (low + 1) * pitch);
    Some(Neighbors { lo, hi, frac })
}

fn stencil<T: Number>(
    g: &Geometry,
    offsets: &[T],
    offset: usize,
    mut kernel: usize,
    mut point: usize,
    neighbors: &mut [Neighbors],
) -> bool {
    let mut pitch = 1;
    for (d, a) in g.axes.iter().enumerate().rev() {
        let center = ((point % a.output) * a.stride + (kernel % a.kernel) * a.dilation) as f64
            - a.pad as f64;
        point /= a.output;
        kernel /= a.kernel;
        let position = center + offsets[offset + d * g.output_spatial].into();
        let Some(axis) = axis_neighbors(position, a.input, pitch) else {
            return false;
        };
        neighbors[d] = axis;
        pitch *= a.input;
    }
    true
}

#[inline]
fn blend<T: Number>(lo: T, hi: T, frac: f64) -> T {
    lo * T::from_f64(1.0 - frac) + hi * T::from_f64(frac)
}

#[inline]
fn sample<T: Number>(x: &[T], axes: &[Neighbors], base: usize) -> T {
    match axes {
        [] => x[base],
        [a] => blend(
            a.lo.map_or(T::default(), |i| x[base + i]),
            a.hi.map_or(T::default(), |i| x[base + i]),
            a.frac,
        ),
        [a, rest @ ..] => blend(
            a.lo.map_or(T::default(), |i| sample(x, rest, base + i)),
            a.hi.map_or(T::default(), |i| sample(x, rest, base + i)),
            a.frac,
        ),
    }
}

#[cfg(test)]
#[path = "deform_conv_workspace_tests.rs"]
mod workspace_tests;
