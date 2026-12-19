//! Explicit mixed-precision placement of packed linear and SwiGLU regions.
//! The supplied host EP retains ownership of the session and all unselected nodes.
mod admission;
mod calibration;
pub use calibration::ProjectionDecision;
mod context;
mod heads;
mod host_input;
use host_input::HostInput;
mod multi;
mod norm;
mod output_heads;
mod packed;
mod pair;
mod residual;
mod rotary;
mod tiles;
use super::{error, probe};
pub use admission::{Admission, RegionEstimate};
use half::f16;
use nxrt_ep_api::{
    self as ep, ExecutionProvider, Kernel, KernelMatch, Result, TensorMut, TensorView, tensor::host,
};
use nxrt_ir::{
    Attribute, DataType, DeviceId, DeviceType, Graph, Node, Shape, TensorLayout,
    dequantize_packed::Format, graph_rewrite::OptimizationPass,
};
pub use packed::PackedTarget;
use std::{
    collections::HashMap,
    sync::Mutex,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
pub use tiles::ExactPrefill;
use tiles::{executed_rows, procedure_widths};

/// All rates describe sustained throughput, including quantization overhead.
/// The crossover is evaluated with the concrete row count at specialization.
#[derive(Clone, Copy, Debug)]
pub struct Profile {
    /// Nonzero prefill tile shared by all requests on this provider.
    pub tile_rows: std::num::NonZeroUsize,
    /// Optional measured prefill widths, largest equal to tile_rows.
    pub exact_prefill: Option<ExactPrefill>,
    /// Restrict mixed precision to large batches or include one-token decode.
    pub min_rows: std::num::NonZeroUsize,
    /// Offer standalone and grouped packed projections for multi-row ANE execution.
    pub linear_prefill: bool,
    pub host_gflops: f64,
    /// Sustained throughput for banks sharing the same activation on the host.
    pub host_multi_gflops: f64,
    /// Effective packed host throughput for a single activation row.
    pub host_gemv_gflops: f64,
    pub ane_gemv_gflops: f64,
    pub ane_gflops: f64,
    pub dispatch_us: f64,
    /// Throughput for explicit copies between host tensors and IOSurfaces.
    pub staging_gb_s: f64,
    pub max_program_bytes: usize,
}
impl Profile {
    fn validate(self) -> Result<()> {
        if self
            .exact_prefill
            .is_some_and(|shapes| shapes.tile_rows() != self.tile_rows || self.min_rows.get() == 1)
        {
            return Err(error(
                "exact prefill requires a prefill-only profile with tile_rows equal to the largest prompt. Use the default schedule for decode",
            ));
        }
        if [
            self.host_gflops,
            self.host_multi_gflops,
            self.host_gemv_gflops,
            self.ane_gemv_gflops,
            self.ane_gflops,
            self.dispatch_us,
            self.staging_gb_s,
        ]
        .iter()
        .all(|x| x.is_finite() && *x > 0.)
            && self.max_program_bytes > 0
            && self.tile_rows.get() <= i32::MAX as usize
        {
            Ok(())
        } else {
            Err(error(format!(
                "invalid mixed precision profile {self:?}; provide positive finite rates, dispatch latency and per-program byte limit, with tile rows in 1..=i32::MAX"
            )))
        }
    }
    fn candidate(self, g: &Graph, n: &Node) -> bool {
        if n.attr(norm::POST).is_some()
            && !matches!(n.inputs().last(),Some(Some(id)) if g.is_constant_initializer(*id) && g.value(*id).dtype()==DataType::Float32)
        {
            return false;
        }
        if matches!(n.op_type.as_str(), norm::MULTI | norm::LINEAR) {
            return self.linear_prefill
                && residual::projection_inputs(n).is_some_and(|slot| {
                    n.inputs()[slot + rotary::cache_inputs(n)].is_some_and(|id| {
                        g.is_constant_initializer(id) && g.value(id).dtype() == DataType::Float32
                    }) && if n.op_type == norm::LINEAR {
                        packed::candidate(g, &residual::plain(n))
                    } else {
                        multi::candidate(g, &residual::plain(n))
                    }
                });
        }
        if n.op_type == residual::LINEAR {
            return self.linear_prefill
                && residual::projection_inputs(n) == Some(2)
                && n.inputs()[2].is_some_and(|id| g.value(id).dtype() == DataType::Float32)
                && packed::candidate(g, &residual::plain(n));
        }
        candidate(g, n)
            || (self.linear_prefill && (packed::candidate(g, n) || multi::candidate(g, n)))
    }
    fn decode(self, s: &Region) -> bool {
        self.min_rows.get() == 1 && matches!(s.op, Operation::SwiGlu { .. })
    }
    fn shapes(self, region: &Region) -> Option<ExactPrefill> {
        self.exact_prefill.filter(|s| {
            s.tile_rows() == self.tile_rows
                && (matches!(region.op, Operation::SwiGlu { .. })
                    || s.widths().all(|rows| {
                        region
                            .output_widths()
                            .iter()
                            .all(|&width| output_layout(rows.get(), width).is_some())
                    }))
        })
    }
    fn select(self, node: &Node, s: &Region) -> bool {
        self.savings_us(node, s) > 0.
    }
    fn savings_us(self, node: &Node, s: &Region) -> f64 {
        if !matches!(s.op, Operation::SwiGlu { .. }) && (!self.linear_prefill || s.rows == 1) {
            return 0.;
        }
        if self
            .tile_rows
            .get()
            .checked_mul(s.max_width())
            .and_then(|v| v.checked_mul(4))
            .is_none()
        {
            return 0.;
        }
        // All smaller linear procedures use whole groups of 32 rows.
        // The configured full tile must also fit a dense output surface.
        if !matches!(s.op, Operation::SwiGlu { .. })
            && s.output_widths()
                .iter()
                .any(|&width| output_layout(self.tile_rows.get(), width).is_none())
        {
            return 0.;
        }
        let ops = 2. * s.rows as f64 * s.parameters() as f64;
        let (cpu_rate, ane_rate) = if s.rows == 1 {
            (self.host_gemv_gflops, self.ane_gemv_gflops)
        } else if matches!(s.op, Operation::Multi(_)) {
            (self.host_multi_gflops, self.ane_gflops)
        } else {
            (self.host_gflops, self.ane_gflops)
        };
        let host = ops / (cpu_rate * 1000.);
        let staging =
            4. * s.rows as f64 * s.staged_width(node) as f64 / (self.staging_gb_s * 1000.);
        let tile = if s.rows == 1 { 1 } else { self.tile_rows.get() };
        let launches = s.rows.div_ceil(tile) as f64;
        let padded = self.shapes(s).map_or_else(
            || executed_rows(s.rows, tile, self.decode(s)),
            |shapes| s.rows + shapes.schedule(s.rows).1,
        );
        let padded_ops = 2. * padded as f64 * s.parameters() as f64;
        let ane = self.dispatch_us * launches + staging + padded_ops / (ane_rate * 1000.);
        if s.rows >= self.min_rows.get() && s.parameters() <= self.max_program_bytes / 2 {
            (host - ane).max(0.)
        } else {
            0.
        }
    }
}

#[derive(Default)]
struct DispatchTiming {
    input_ns: std::sync::atomic::AtomicU64,
    run_ns: std::sync::atomic::AtomicU64,
    output_ns: std::sync::atomic::AtomicU64,
    calls: AtomicUsize,
}
impl DispatchTiming {
    fn snapshot(&self) -> [u64; 4] {
        [
            self.calls.load(Ordering::Relaxed) as u64,
            self.input_ns.load(Ordering::Relaxed),
            self.run_ns.load(Ordering::Relaxed),
            self.output_ns.load(Ordering::Relaxed),
        ]
    }
}

// Only the observed native load failure identifies resource pressure.
// Unknown statuses, missing metadata and compiler failures stay fatal.
fn program_capacity_error(error: &ane::Error) -> bool {
    use objc2_foundation::{NSNumber, NSString};
    let ane::Error::Compilation { source, .. } = error else {
        return false;
    };
    let ane::Error::Ane(ane::AneError::NSError(ns)) = source.as_ref() else {
        return false;
    };
    let info = ns.userInfo();
    let number = |key| {
        info.objectForKey(&NSString::from_str(key))
            .and_then(|value| value.downcast::<NSNumber>().ok())
    };
    ns.code() == 54
        && ns.domain().to_string() == "com.apple.appleneuralengine"
        && number("_ANEErrorLoadStage") == Some(NSNumber::numberWithInteger(4))
        && number("_ANEErrorUnderlyingStatus") == Some(NSNumber::numberWithInteger(5))
}

#[derive(Default)]
pub struct Counters {
    program_denials: AtomicUsize,
    timing: std::sync::OnceLock<[DispatchTiming; 2]>,
    compiled: AtomicUsize,
    surface_bytes: AtomicUsize,
    reused_surface_bytes: AtomicUsize,
    paired: AtomicUsize,
    staged_bytes: AtomicUsize,
    padding_rows: AtomicUsize,
    packed_calls: AtomicUsize,
    host_projections: AtomicUsize,
    decisions: Mutex<HashMap<nxrt_ir::NodeId, ProjectionDecision>>,
    calls: AtomicUsize,
    rows: AtomicUsize,
}
impl Counters {
    /// Full-tile port bytes requested from the allocator and satisfied by
    /// another bank, respectively. Excludes allocator rounding and tail views.
    pub fn surface_bytes(&self) -> (usize, usize) {
        (
            self.surface_bytes.load(Ordering::Relaxed),
            self.reused_surface_bytes.load(Ordering::Relaxed),
        )
    }

    /// Failed program loads attributed to ANE resource exhaustion. The
    /// original forward error still propagates to the session owner.
    pub fn program_denials(&self) -> usize {
        self.program_denials.load(Ordering::Relaxed)
    }

    /// Opt into wall-clock measurements. Excludes graph compilation and waiting for the bank lock.
    pub fn enable_timing(&self) {
        self.timing.get_or_init(Default::default);
    }
    /// Multi-row then single-row inputs. Each reports dispatch count, input
    /// preparation ns (including host work writing into the input surface),
    /// synchronous evaluation ns, output publication ns.
    pub fn timings(&self) -> Option<[[u64; 4]; 2]> {
        self.timing
            .get()
            .map(|t| t.each_ref().map(DispatchTiming::snapshot))
    }

    /// Extra input rows evaluated by successful projection launches.
    pub fn padding_rows(&self) -> usize {
        self.padding_rows.load(Ordering::Relaxed)
    }

    /// Logical F32 bytes copied between tensors and IOSurfaces. Excludes padding
    /// and surface reads consumed directly by residual, bias or rotation.
    pub fn staged_bytes(&self) -> usize {
        self.staged_bytes.load(Ordering::Relaxed)
    }
    /// Successful dispatches serving two independent single-row callers.
    pub fn paired_dispatches(&self) -> usize {
        self.paired.load(Ordering::Relaxed)
    }
    pub fn host_projections(&self) -> usize {
        self.host_projections.load(Ordering::Relaxed)
    }
    pub fn projection_decisions(&self) -> Vec<ProjectionDecision> {
        self.decisions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .copied()
            .collect()
    }
    pub fn packed_calls(&self) -> usize {
        self.packed_calls.load(Ordering::Relaxed)
    }
    pub fn snapshot(&self) -> (usize, usize, usize) {
        (
            self.compiled.load(Ordering::Relaxed),
            self.calls.load(Ordering::Relaxed),
            self.rows.load(Ordering::Relaxed),
        )
    }
}
pub struct MixedPrecisionProvider {
    host: Arc<dyn ExecutionProvider>,
    profile: Profile,
    packed: Option<PackedTarget>,
    calibrate: bool,
    direct_normalization: bool,
    blockwise: bool,
    admission: Option<Arc<Admission>>,
    pool: Option<Arc<ProgramPool>>,
    programs: Mutex<LocalCache>,
    counters: Arc<Counters>,
}
impl MixedPrecisionProvider {
    /// Opt in to FP16 internal arithmetic with F32 graph boundaries.
    pub fn new(host: Arc<dyn ExecutionProvider>, profile: Profile) -> Result<Self> {
        profile.validate()?;
        if !host.device_id().is_host_accessible() {
            return Err(error(
                "prefill requires a host-accessible provider; select host staging",
            ));
        }
        probe()?;
        Ok(Self {
            host,
            profile,
            packed: None,
            calibrate: false,
            direct_normalization: true,
            blockwise: false,
            admission: None,
            pool: None,
            programs: Mutex::default(),
            counters: Arc::default(),
        })
    }
    /// Disable to measure input staging with the same residual fusion.
    pub fn with_direct_normalization(mut self, enabled: bool) -> Self {
        self.direct_normalization = enabled;
        self
    }
    /// Share compiled weights across executors of one immutable graph.
    /// Only paired decode needs common writable bindings.
    pub fn with_program_pool(mut self, pool: Arc<ProgramPool>) -> Self {
        self.pool = Some(pool);
        self
    }
    /// Store Q4_0 banks as signed INT4 MIL constants. Compilation on a cache
    /// miss can be expensive. Residency reservations remain FP16-sized.
    pub fn with_blockwise_weights(mut self) -> Self {
        self.blockwise = true;
        self
    }
    pub fn with_admission(mut self, admission: Arc<Admission>) -> Self {
        self.admission = Some(admission);
        self
    }
    /// Calibrate cost-eligible single-row projections using live dispatches.
    pub fn with_projection_calibration(mut self) -> Result<Self> {
        if self.packed.is_none() {
            return Err(error(
                "projection calibration requires a packed target; configure it first",
            ));
        }
        self.calibrate = true;
        Ok(self)
    }
    pub fn with_packed_target(mut self, target: PackedTarget) -> Result<Self> {
        target.validate()?;
        self.packed = Some(target);
        Ok(self)
    }
    pub fn counters(&self) -> Arc<Counters> {
        self.counters.clone()
    }
}

#[derive(Clone, Debug, Hash, Eq, PartialEq)]
enum Operation {
    Multi(multi::Group),
    Linear(Format),
    SwiGlu { hidden: usize, formats: [Format; 3] },
}
impl Operation {
    fn weight_slot(&self, bank: usize) -> usize {
        if matches!(self, Self::Multi(_)) {
            multi::weight_slot(bank)
        } else {
            1 + bank
        }
    }
    fn formats(&self) -> &[Format] {
        match self {
            Self::Multi(group) => &group.formats,
            Self::Linear(f) => std::slice::from_ref(f),
            Self::SwiGlu { formats, .. } => formats,
        }
    }
}

struct Region {
    rows: usize,
    k: usize,
    n: usize,
    op: Operation,
}
// The compiler requires aligned IOSurface row starts. Reinterpret the
// contiguous sequence at the MIL boundary without changing element order,
// adding padding, or copying through another Host buffer.
fn output_layout(rows: usize, width: usize) -> Option<[usize; 2]> {
    const LANE: usize = ane::DataType::Float32.aligned_row_stride(1);
    if width.is_multiple_of(LANE) {
        return Some([rows, width]);
    }
    let count = rows.checked_mul(width)?;
    (count.is_multiple_of(LANE) && count / LANE <= i32::MAX as usize)
        .then_some([count / LANE, LANE])
}

impl Region {
    fn output_widths(&self) -> &[usize] {
        match &self.op {
            Operation::Multi(group) => &group.widths,
            _ => std::slice::from_ref(&self.n),
        }
    }

    // Charge only transfers incremental to host work. Head packing replaces
    // the host transpose, but still counts as a physical staged write. RMS writes
    // straight into the input surface. Residual and bias additions consume
    // their output surfaces during work shared with the host path.
    fn staged_width(&self, node: &Node) -> usize {
        let output = match &self.op {
            Operation::Multi(group) => group.staged_width(node),
            _ => self.n,
        };
        match node.op_type.as_str() {
            norm::OP => 0,
            norm::LINEAR | norm::SWIGLU | norm::MULTI => output,
            residual::LINEAR if node.attr(heads::HEADS).is_some() => 0,
            residual::OP | residual::LINEAR => self.k,
            _ => self.k + output,
        }
    }

    fn parameters(&self) -> usize {
        match self.op {
            Operation::Multi(_) | Operation::Linear(_) => self.k * self.n,
            Operation::SwiGlu { hidden, .. } => hidden * (2 * self.k + self.n),
        }
    }
    fn max_width(&self) -> usize {
        let width = self.k.max(self.n);
        match self.op {
            Operation::Multi(_) | Operation::Linear(_) => width,
            Operation::SwiGlu { hidden, .. } => width.max(hidden),
        }
    }
    fn parse(node: &Node, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.domain() == nxrt_ir::RUNTIME_DOMAIN && node.op_type == multi::OP {
            return multi::Group::parse(node, shapes);
        }
        if node.domain() == nxrt_ir::RUNTIME_DOMAIN && node.op_type == "BlockQuantizedMatMul" {
            let (rows, k, n, format) = packed::matrix(node, shapes)?;
            nxrt_quantization::validate_gguf_format(format).ok()?;
            if rows == 0 || rows > i32::MAX as usize || k.max(n) > MAX_CHANNELS {
                return None;
            }
            rows.checked_mul(k.max(n))?.checked_mul(4)?;
            return Some(Self {
                rows,
                k,
                n,
                op: Operation::Linear(format),
            });
        }
        if let Some(count) = residual::projection_inputs(node) {
            return Self::parse(&residual::plain(node), shapes.get(..count)?);
        }
        if node.domain() != nxrt_ir::RUNTIME_DOMAIN
            || node.op_type != "BlockQuantizedSwiGLU"
            || !(4..=7).contains(&node.inputs().len())
            || node.inputs()[4..].iter().any(Option::is_some)
            || node.outputs().len() != 1
            || !node.attributes.keys().all(|a| {
                matches!(
                    a.as_str(),
                    "K" | "N"
                        | "N_ff"
                        | "formats"
                        | "has_down"
                        | "activation_arithmetic"
                        | "block_layout_version"
                        | "_nxrt_stream_decoded_rows"
                )
            })
            || node
                .attr("block_layout_version")
                .is_some_and(|a| a.as_int() != Some(1))
            || nxrt_ir::packed_arithmetic::ActivationArithmetic::from_node(node).ok()?
                != nxrt_ir::packed_arithmetic::ActivationArithmetic::Float32
        {
            return None;
        }
        if let Some(a) = node.attr("has_down")
            && a.as_int() != Some(1)
        {
            return None;
        }
        let dim = |name| {
            usize::try_from(node.attr(name)?.as_int()?)
                .ok()
                .filter(|&x| x > 0)
        };
        let (k, hidden, n) = (dim("K")?, dim("N_ff")?, dim("N")?);
        let [x, gate, up, down, ..] = shapes else {
            return None;
        };
        let (&last, prefix) = x.split_last()?;
        if last != k {
            return None;
        }
        let rows = prefix.iter().try_fold(1usize, |p, d| p.checked_mul(*d))?;
        if rows == 0 || rows > i32::MAX as usize {
            return None;
        }
        let Attribute::Strings(names) = node.attr("formats")? else {
            return None;
        };
        let mut formats = Vec::new();
        for (name, (shape, width, depth)) in
            names
                .iter()
                .zip([(gate, hidden, k), (up, hidden, k), (down, n, hidden)])
        {
            let format = Format::parse(std::str::from_utf8(name).ok()?)?;
            nxrt_quantization::validate_gguf_format(format).ok()?;
            let (block, bytes) = format.block();
            if !depth.is_multiple_of(block) || shape.as_slice() != [width, depth / block, bytes] {
                return None;
            }
            formats.push(format);
        }
        if names.len() != 3 {
            return None;
        }
        hidden
            .checked_mul(k.checked_mul(2)?.checked_add(n)?)?
            .checked_mul(4)?;
        rows.checked_mul(k.max(n).max(hidden))?.checked_mul(4)?;
        Some(Self {
            rows,
            k,
            n,
            op: Operation::SwiGlu {
                hidden,
                formats: formats.try_into().ok()?,
            },
        })
    }
    fn compile(&self, shared: &SharedProgram, counters: &Counters) -> Result<Vec<Arc<Procedure>>> {
        let weights = &shared.banks;
        let tile = shared.tile;
        let decode = shared.decode;
        let blockwise = shared.blockwise;
        let pair = shared.pairing.is_some();
        // Paired calls wait with partial inputs and bypass the group lock.
        if pair && shared.surfaces.is_some() {
            return Err(error(
                "paired ANE requests require private surfaces; use a worker pool",
            ));
        }
        let g = ane::Graph::new();
        let formats = self.op.formats();
        if weights.len() != formats.len() {
            return Err(error(
                "ANE projection weight count mismatch; rebuild the session",
            ));
        }
        // A wide linear down projection can exceed the ANE compiler's
        // convolution stride range. Split the contraction, keeping each pair
        // of gate/up rows and its down columns in the same ANE program.
        let constant = |i: usize,
                        rows: std::ops::Range<usize>,
                        cols: std::ops::Range<usize>,
                        shape: [usize; 2]| {
            let dims = [rows.len(), cols.len()];
            if blockwise && formats[i] == Format::Q4_0 {
                let (codes, scales) = signed_slice(&weights[i], shape, rows, cols)?;
                let config = ane::BlockwiseQuantization::new(
                    ane::WeightDataType::Int4,
                    &scales,
                    [dims[0], dims[1] / 32],
                );
                return g.blockwise_weights(&codes, dims, &config).map_err(error);
            }
            let packed = decode_slice(formats[i], &weights[i], shape, rows, cols)
                .map_err(|e| error(format!("projection bank {i} {shape:?}: {e}")))?;
            g.constant_with_bytes(bytemuck::cast_slice(&packed), dims, ane::DataType::Float16)
                .map_err(error)
        };
        enum Constants {
            Linear(Vec<ane::Tensor>),
            SwiGlu {
                banks: Vec<(ane::Tensor, ane::Tensor, ane::Tensor)>,
                half: ane::Tensor,
                one: ane::Tensor,
            },
        }
        let constants = match self.op {
            Operation::Multi(ref group) => Constants::Linear(
                group
                    .widths
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| constant(i, 0..n, 0..self.k, [n, self.k]))
                    .collect::<Result<_>>()?,
            ),
            Operation::Linear(_) => {
                Constants::Linear(vec![constant(0, 0..self.n, 0..self.k, [self.n, self.k])?])
            }
            Operation::SwiGlu { hidden, .. } => {
                let mut banks = Vec::new();
                for range in hidden_slices(hidden, formats[2]) {
                    let gate = constant(0, range.clone(), 0..self.k, [hidden, self.k])?;
                    let up = constant(1, range.clone(), 0..self.k, [hidden, self.k])?;
                    let down = constant(2, 0..self.n, range, [self.n, hidden])?;
                    banks.push((gate, up, down));
                }
                let half = g.constant(&[0.5], [1, 1]).map_err(error)?;
                let one = g.constant(&[1.], [1, 1]).map_err(error)?;
                Constants::SwiGlu { banks, half, one }
            }
        };
        let exact = shared.exact_prefill;
        let widths = exact
            .into_iter()
            .flat_map(|s| s.widths().map(|w| w.get()))
            .chain(procedure_widths(tile, decode).take_while(|_| exact.is_none()))
            .chain(pair.then_some(2));
        let mut feeds = vec![];
        let mut outputs = vec![];
        for rows in widths.clone() {
            let x = g
                .placeholder([rows, self.k], ane::DataType::Float32)
                .map_err(error)?;
            // The binding's linear operator only accepts literal constants.
            // A constexpr weight requires an explicit transposed RHS matmul.
            let project = |x: &ane::Tensor, w: &ane::Tensor, index: usize| {
                if blockwise && formats[index] == Format::Q4_0 {
                    g.matrix_multiplication(x, w, false, true)
                } else {
                    g.linear(x, w, None)
                }
            };
            let y = match &constants {
                Constants::Linear(weights) => weights
                    .iter()
                    .enumerate()
                    .map(|(i, w)| {
                        let width = self.output_widths()[i];
                        let shape = output_layout(rows, width).ok_or_else(|| {
                            error(format!(
                                "cannot bind dense ANE output [{rows},{width}]. Choose a tile whose F32 output byte count is a multiple of 64"
                            ))
                        })?;
                        let y = project(&x, w, i).map_err(error)?;
                        if shape == [rows, width] {
                            Ok(y)
                        } else {
                            g.reshape(&y, shape).map_err(error)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?,
                Constants::SwiGlu { banks, half, one } => {
                    let mut sum = None;
                    for (gate, up, down) in banks {
                        let a = project(&x, gate, 0).map_err(error)?;
                        let b = project(&x, up, 1).map_err(error)?;
                        // SiLU(a) = (a / 2) * (1 + tanh(a / 2)). On ANE this avoids
                        // the sigmoid precision loss accumulated over many residual blocks.
                        let z = g.multiplication(&a, half).map_err(error)?;
                        let activated = g
                            .tanh(&z)
                            .and_then(|t| g.addition(&t, one))
                            .and_then(|v| g.multiplication(&v, &z))
                            .map_err(error)?;
                        let activation = g.multiplication(&activated, &b).map_err(error)?;
                        let partial = project(&activation, down, 2).map_err(error)?;
                        sum = Some(match sum {
                            None => partial,
                            Some(previous) => g.addition(&previous, &partial).map_err(error)?,
                        });
                    }
                    vec![sum.ok_or_else(|| error("empty SwiGLU contraction"))?]
                }
            };
            feeds.push(x);
            outputs.push(y);
        }
        let targets: Vec<_> = outputs
            .iter()
            .map(|out| (out.as_slice(), [].as_slice()))
            .collect();
        let programs = g.compile_shared(&targets, None).map_err(|e| {
            let action = if program_capacity_error(&e) {
                counters.program_denials.fetch_add(1, Ordering::Relaxed);
                "insufficient ANE program resources. Reduce resident regions or release competing programs and retry"
            } else {
                "check compiler support or disable mixed precision"
            };
            error(format!(
                "compile shared {:?} tile={tile} K={} N={}: {e}; {action}",
                self.op, self.k, self.n
            ))
        })?;
        if programs.len() != targets.len() {
            return Err(error(format!(
                "expected {} ANE procedures, compiler returned {}",
                targets.len(),
                programs.len()
            )));
        }
        programs
            .into_iter()
            .zip(feeds)
            .zip(outputs)
            .zip(widths)
            .map(|(((executable, x), ys), width)| {
                let input = executable.input(x).map_err(error)?.clone();
                let outputs = ys
                    .into_iter()
                    .map(|y| executable.output(y).cloned().map_err(error))
                    .collect::<Result<_>>()?;
                Ok(Arc::new(Procedure {
                    width,
                    executable,
                    input,
                    outputs,
                }))
            })
            .collect()
    }
}

// The shared cache owns the compiled weights and port specifications.
// Bind mutable views once per worker, outside the steady-state dispatch loop.
struct Procedure {
    width: usize,
    executable: ane::Executable,
    input: ane::TensorSpec,
    outputs: Box<[ane::TensorSpec]>,
}

type CompiledBank = Mutex<Option<Vec<Arc<Procedure>>>>;

impl SharedProgram {
    fn bind_procedures(&self, region: &Region, counters: &Counters) -> Result<Vec<Program>> {
        let mut bank = self
            .compiled
            .lock()
            .map_err(|_| error("ANE compilation lock poisoned; reload the model"))?;
        let procedures = match bank.as_ref() {
            Some(procedures) => procedures,
            None => {
                let procedures = region.compile(self, counters)?;
                counters.compiled.fetch_add(1, Ordering::Relaxed);
                bank.insert(procedures)
            }
        };
        let mut slots = self.lock_surfaces()?;
        let mut compiled: Vec<Program> = Vec::with_capacity(procedures.len());
        for procedure in procedures {
            let mut surface =
                |port: usize, spec: &ane::TensorSpec, full: Option<&ane::TensorData>| {
                    let size = spec.allocation_size();
                    let slot = slots.as_mut().map(|ports| &mut ports[port]);
                    if let Some(storage) = full.or_else(|| {
                        slot.as_deref()?
                            .as_ref()
                            .filter(|s| s.allocation_size() >= size)
                    }) {
                        // SAFETY: view_as validates size and alignment and retains storage.
                        // The bank lock covers private views, the surface lock covers
                        // cross-bank views. Each port is initialized before reading.
                        let view = unsafe { storage.view_as(spec).map_err(error)? };
                        if full.is_none() {
                            counters
                                .reused_surface_bytes
                                .fetch_add(size, Ordering::Relaxed);
                        }
                        Ok(view)
                    } else {
                        let storage = spec.allocate().map_err(error)?;
                        counters.surface_bytes.fetch_add(size, Ordering::Relaxed);
                        if let Some(slot) = slot {
                            *slot = Some(storage.clone());
                        }
                        Ok(storage)
                    }
                };
            let input = surface(0, &procedure.input, compiled.first().map(|p| &p.input))?;
            let outputs: Box<[_]> = procedure
                .outputs
                .iter()
                .enumerate()
                .map(|(i, spec)| surface(i + 1, spec, compiled.first().map(|p| &p.outputs[i])))
                .collect::<Result<_>>()?;
            compiled.push(Program {
                procedure: procedure.clone(),
                input,
                outputs,
            });
        }
        Ok(compiled)
    }
}
const MAX_CHANNELS: usize = 8192;
fn hidden_slices(hidden: usize, down: Format) -> impl Iterator<Item = std::ops::Range<usize>> {
    let parts = hidden.div_ceil(MAX_CHANNELS);
    let width = hidden.div_ceil(parts).next_multiple_of(down.block().0);
    (0..hidden)
        .step_by(width)
        .map(move |start| start..hidden.min(start + width))
}

fn checked_stride(
    format: Format,
    src: &[u8],
    [n, k]: [usize; 2],
    rows: &std::ops::Range<usize>,
    cols: &std::ops::Range<usize>,
) -> Result<usize> {
    let (block, bytes) = format.block();
    let stride = (k / block)
        .checked_mul(bytes)
        .filter(|v| *v > 0)
        .ok_or_else(|| error("invalid packed row width"))?;
    if !k.is_multiple_of(block) || n == 0 || n.checked_mul(stride) != Some(src.len()) {
        return Err(error(format!(
            "expected {n} rows of {stride} bytes, got {}",
            src.len()
        )));
    }
    if rows.is_empty()
        || rows.end > n
        || cols.is_empty()
        || cols.end > k
        || !cols.start.is_multiple_of(block)
        || !cols.end.is_multiple_of(block)
    {
        return Err(error(format!(
            "packed slice {rows:?} x {cols:?} must fit [{n},{k}] and align to {block} columns"
        )));
    }
    Ok(stride)
}

fn signed_slice(
    src: &[u8],
    shape: [usize; 2],
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
) -> Result<(Vec<u8>, Vec<f32>)> {
    let stride = checked_stride(Format::Q4_0, src, shape, &rows, &cols)?;
    let blocks = rows.len() * (cols.len() / 32);
    let mut codes = Vec::with_capacity(blocks * 16);
    let mut scales = Vec::with_capacity(blocks);
    let start = cols.start / 32 * 18;
    let end = cols.end / 32 * 18;
    for row in src[rows.start * stride..rows.end * stride].chunks_exact(stride) {
        for block in row[start..end].as_chunks::<18>().0 {
            let (d, packed) = nxrt_quantization::q4_0_signed_codes(block);
            // Preserve the dense path's FP16 overflow check for exceptional scales.
            if !d.is_finite()
                || (d.abs() > f16::MAX.to_f32() / 8.
                    && packed.iter().any(|&b| {
                        [b as i8 >> 4, (b << 4) as i8 >> 4]
                            .iter()
                            .any(|&q| !f16::from_f32(d * f32::from(q)).is_finite())
                    }))
            {
                return Err(error(
                    "Q4_0 weight exceeds finite FP16 range; disable mixed precision",
                ));
            }
            codes.extend_from_slice(&packed);
            scales.push(d);
        }
    }
    Ok((codes, scales))
}

// Decode only the selected rows and block-aligned columns of the original
// mapping. No second packed buffer or full-bank F32 materialization.
fn decode_slice(
    format: Format,
    src: &[u8],
    [n, k]: [usize; 2],
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
) -> Result<Vec<f16>> {
    let stride = checked_stride(format, src, [n, k], &rows, &cols)?;
    let (block, bytes) = format.block();
    let width = cols.len();
    let offset = cols.start / block * bytes;
    let mut out = Vec::with_capacity(rows.len() * width);
    if format == Format::Q4_0 {
        // Narrow both planes of one block at a time. The shared GGUF decoder
        // owns the nibble order and scale.
        use half::slice::HalfFloatSliceExt;
        let end = cols.end / block * bytes;
        for row in src[rows.start * stride..rows.end * stride].chunks_exact(stride) {
            for packed in row[offset..end].as_chunks::<18>().0 {
                let mut values = [0f32; 32];
                nxrt_quantization::dequantize_gguf_block(Format::Q4_0, packed, &mut values)
                    .map_err(error)?;
                let mut halves = [f16::ZERO; 32];
                halves.convert_from_f32_slice(&values);
                // Reduce the whole block so the finite check can vectorize.
                if halves.iter().fold(false, |bad, x| bad | !x.is_finite()) {
                    return Err(error(
                        "weight overflows FP16 or contains nonfinite values; disable mixed precision",
                    ));
                }
                out.extend_from_slice(&halves);
            }
        }
        return Ok(out);
    }
    let tile = if width == k {
        (16384 / k).clamp(1, rows.len())
    } else {
        1
    };
    let mut scratch = vec![0f32; tile * width];
    for chunk in src[rows.start * stride..rows.end * stride].chunks(tile * stride) {
        let count = chunk.len() / stride;
        let values = &mut scratch[..count * width];
        let data = &chunk[offset..offset + count * (width / block) * bytes];
        nxrt_quantization::dequantize_gguf_rows(format, data, count, width, values)
            .map_err(error)?;
        out.extend(values.iter().copied().map(f16::from_f32));
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(error(
            "weight overflows FP16 or contains nonfinite values; disable mixed precision",
        ));
    }
    Ok(out)
}

fn retained(req: &ep::GraphKernelRequest<'_>, slot: usize) -> Result<nxrt_ir::TensorBytes> {
    let weight = req
        .inputs
        .get(slot)
        .copied()
        .flatten()
        .and_then(|id| req.graph.initializer(id))
        .ok_or_else(|| error(format!("input {slot} requires immutable weight storage")))?;
    match weight {
        nxrt_ir::WeightRef::Inline(t) => Ok(t.data.clone()),
        _ => req.initializer_resolver
            .and_then(|r| r.retained_bytes(weight))
            .ok_or_else(|| error(format!(
                "input {slot} needs retained original weights; supply the session initializer resolver"
            ))),
    }
}
const TILE_GROUP: usize = 32;

struct Program {
    procedure: Arc<Procedure>,
    input: ane::TensorData,
    outputs: Box<[ane::TensorData]>,
}

impl Program {
    fn run(&self) -> std::result::Result<(), ane::Error> {
        // The bank lock covers input, evaluation and publication. Reuse the
        // executable's synchronous request cache for every output arity.
        let mut ports = [&self.outputs[0]; multi::MAX_BANKS];
        for (port, output) in ports.iter_mut().zip(&self.outputs) {
            *port = output;
        }
        self.procedure
            .executable
            .run(&[&self.input], Some(&ports[..self.outputs.len()]), None)?;
        Ok(())
    }
}
// Address identity is valid only while all original owners are retained.
// A provider has one tile policy, independent of executor shape-cache eviction.
#[derive(Clone, Hash, Eq, PartialEq)]
struct BankKey {
    banks: Box<[(usize, usize)]>,
    op: Operation,
    dimensions: [usize; 2],
}
impl BankKey {
    fn new(region: &Region, banks: &[nxrt_ir::TensorBytes]) -> Self {
        Self {
            banks: banks
                .iter()
                .map(|b| (b.as_ptr() as usize, b.len()))
                .collect(),
            dimensions: [region.k, region.n],
            op: region.op.clone(),
        }
    }
}
struct LocalProgram {
    // A sibling may have mapped identical bytes at a different address.
    // Retain this mapping for the full lifetime of the local address key.
    _owners: Arc<[nxrt_ir::TensorBytes]>,
    program: Arc<SharedProgram>,
}

type PoolEntries = Mutex<HashMap<nxrt_ir::NodeId, (BankKey, Arc<SharedProgram>)>>;

/// Scope to one model and tile policy. No process-global pointers or KV.
#[derive(Default)]
pub struct ProgramPool {
    pairing: Option<Pairing>,
    entries: Arc<PoolEntries>,
    aliases: Option<HashMap<nxrt_ir::NodeId, nxrt_ir::NodeId>>,
}

#[derive(Clone)]
struct Pairing {
    wait: std::time::Duration,
    active: Arc<AtomicUsize>,
}
impl ProgramPool {
    /// A shorter optimized prefix may renumber its final projection.
    /// Positions propose a correspondence only. Binding still verifies
    /// the actual immutable banks, geometry and phase before sharing.
    pub fn prefix_view(
        &self,
        owner: &[(u32, std::num::NonZeroUsize)],
        local: &[(u32, std::num::NonZeroUsize)],
    ) -> Result<Self> {
        if self.aliases.is_some()
            || self.pairing.is_some()
            || local.is_empty()
            || local.len() > owner.len()
        {
            return Err(error(
                "ANE prefix sharing needs a nonempty subset of an unpaired root pool. Recalibrate the cuts",
            ));
        }
        let mut aliases = HashMap::new();
        for (&(id, bytes), &(target, funded)) in local.iter().zip(owner) {
            if bytes != funded
                || aliases
                    .insert(nxrt_ir::NodeId(id), nxrt_ir::NodeId(target))
                    .is_some()
            {
                return Err(error(format!(
                    "ANE prefix node {id} repeats or differs in size from funded node {target}. Recalibrate both cuts"
                )));
            }
        }
        Ok(Self {
            entries: self.entries.clone(),
            aliases: Some(aliases),
            pairing: None,
        })
    }

    /// A serving owner holds a credit only for a single-row prefix forward.
    pub fn active_decoders(&self) -> Option<&AtomicUsize> {
        self.pairing.as_ref().map(|p| p.active.as_ref())
    }

    /// Permit two owners of this model to combine compatible decode rows.
    pub fn with_decode_pairing(wait_us: std::num::NonZeroU16) -> Self {
        Self {
            pairing: Some(Pairing {
                wait: std::time::Duration::from_micros(wait_us.get().into()),
                active: Arc::default(),
            }),
            ..Self::default()
        }
    }

    fn bind(
        &self,
        node: nxrt_ir::NodeId,
        key: &BankKey,
        mut candidate: SharedProgram,
    ) -> Result<Arc<SharedProgram>> {
        let node = match &self.aliases {
            Some(map) => *map.get(&node).ok_or_else(|| {
                error(format!(
                    "unfunded ANE prefix node {node:?}. Recalibrate the shorter prefix"
                ))
            })?,
            None => node,
        };
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| error("ANE program pool poisoned; reload the model"))?;
        if let Some((prior, program)) = entries.get(&node) {
            // Compare bytes at most once per local mapping, never per token.
            if prior.dimensions != key.dimensions
                || prior.op != key.op
                || program.tile != candidate.tile
                || program.exact_prefill != candidate.exact_prefill
                || program.blockwise != candidate.blockwise
                || program.decode != candidate.decode
                || program.pairing.is_some() != candidate.pairing.is_some()
                || (prior.banks != key.banks && program.banks != candidate.banks)
            {
                return Err(error(format!(
                    "ANE sibling node {node:?} changed weights, geometry or phase policy; use a separate program pool"
                )));
            }
            // Unpaired workers can run different layers concurrently. Keep
            // their writable views local even when the executable is shared.
            if candidate.pairing.is_none() {
                candidate.compiled = program.compiled.clone();
                return Ok(Arc::new(candidate));
            }
            return Ok(program.clone());
        }
        let program = Arc::new(candidate);
        entries.insert(node, (key.clone(), program.clone()));
        Ok(program)
    }
}
type SharedSurfaces = Arc<Mutex<Surfaces>>;

#[derive(Default)]
struct LocalCache {
    banks: HashMap<BankKey, LocalProgram>,
    surfaces: SharedSurfaces,
}

// Port zero is the input. Each output needs independent storage until
// publication. Keep the largest allocation seen per port for this worker.
// Previously bound views retain their original surface when a port grows.
type Surfaces = [Option<ane::TensorData>; 1 + multi::MAX_BANKS];

struct SharedProgram {
    compiled: Arc<CompiledBank>,
    surfaces: Option<SharedSurfaces>,
    banks: Arc<[nxrt_ir::TensorBytes]>,
    // ANE requests mutate the same input and output surfaces. Serialize each
    // bank independently, including surface access on either side of the run.
    programs: pair::Bank<Option<Vec<Program>>>,
    pairing: Option<Pairing>,
    tile: usize,
    exact_prefill: Option<ExactPrefill>,
    decode: bool,
    blockwise: bool,
}
impl SharedProgram {
    // Always acquire after the bank. Keep the lease through publication,
    // including CPU consumers that read a result directly.
    fn lock_surfaces(&self) -> Result<Option<std::sync::MutexGuard<'_, Surfaces>>> {
        self.surfaces
            .as_ref()
            .map(|s| {
                s.lock()
                    .map_err(|_| error("ANE surface cache poisoned; recreate the provider"))
            })
            .transpose()
    }
}

fn decode_program(bank: &Option<Vec<Program>>, width: usize) -> Result<&Program> {
    bank.as_ref()
        .and_then(|programs| programs.iter().rev().find(|p| p.procedure.width == width))
        .ok_or_else(|| {
            error(format!(
                "missing {width}-row ANE procedure. Reload without pairing"
            ))
        })
}
enum Boundary {
    Plain,
    Residual,
    Heads(heads::Heads),
    Attention(context::Attention),
    Normalized(norm::Norm),
}
struct Projection {
    layouts: output_heads::Layouts,
    boundary: Boundary,
    post: Option<norm::Post>,
    region: Region,
    shared: Arc<SharedProgram>,
    immutable: bool,
    counters: Arc<Counters>,
}
impl Kernel for Projection {
    fn can_run_in_place(&self, input_index: usize) -> bool {
        !matches!(self.region.op, Operation::Multi(_))
            && matches!(self.boundary, Boundary::Plain)
            && input_index == 0
            && self.region.k == self.region.n
            && self.region.rows <= self.shared.tile
    }
    fn set_constant_inputs(&mut self, flags: &[bool]) {
        self.immutable = (0..self.shared.banks.len())
            .all(|i| flags.get(self.region.op.weight_slot(i)) == Some(&true));
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            ep::resources::KernelExecutionContext::new(None, None),
        )
    }
    fn workspace_requirement(
        &self,
        _: &[ep::TensorMetadata<'_>],
        _: &[ep::OutputMetadata<'_>],
    ) -> Result<ep::WorkspacePreparation> {
        let req = match &self.boundary {
            Boundary::Normalized(norm) => norm.requirement()?,
            Boundary::Attention(_) if self.region.rows > self.shared.tile => {
                let tmp = norm::activation(self.region.rows, self.region.k)?;
                ep::WorkspaceRequirement {
                    capacity: ep::CapacityRange::exact(tmp.size() as u64),
                    alignment: tmp.align(),
                    ..ep::WorkspaceRequirement::NONE
                }
            }
            _ => ep::WorkspaceRequirement::NONE,
        };
        Ok(ep::WorkspacePreparation::Ready(
            self.post.as_ref().map_or(req, |p| p.include(req)),
        ))
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        ctx: ep::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let (inputs, post) = norm::split(self.post.as_ref(), inputs)?;
        let (inputs, extra) =
            context::split(inputs, matches!(self.boundary, Boundary::Attention(_)))?;
        let (inputs, gate) = heads::split_gate(
            inputs,
            matches!(self.boundary, Boundary::Heads(h) if h.gated),
        )?;
        let (inputs, skip, normalization) = match (&self.boundary, inputs, &*outputs) {
            (Boundary::Plain, _, _) => (inputs, None, None),
            (
                Boundary::Residual | Boundary::Heads(_) | Boundary::Attention(_),
                [args @ .., skip],
                [out],
            ) => (args, Some(residual::skip(skip, out)?), None),
            (Boundary::Normalized(norm), [args @ .., scale], _)
                if norm.kind != norm::Kind::Residual =>
            {
                (args, None, Some((norm, *scale)))
            }
            (Boundary::Normalized(norm), [x, _, _, _, scale], [out]) => (
                &inputs[..4],
                Some(residual::skip(x, out)?),
                Some((norm, *scale)),
            ),
            _ => {
                return Err(error(
                    "projection residual needs a skip input and one output",
                ));
            }
        };
        let (inputs, cache) = self.layouts.bind(inputs)?;
        let [x, weights @ ..] = inputs else {
            return Err(error("ANE projection requires an activation"));
        };
        let r = &self.region;
        let widths = r.output_widths();
        if outputs.len() != widths.len() || !self.immutable {
            return Err(error(format!(
                "ANE projection requires immutable banks and {} outputs",
                widths.len()
            )));
        }
        if let Operation::Multi(group) = &r.op {
            group.validate(inputs, outputs)?;
        } else {
            let count = self.shared.banks.len();
            if weights.len() < count || weights[count..].iter().any(|v| !v.is_absent()) {
                return Err(error(
                    "ANE projection requires the original weight slots without biases",
                ));
            }
        }
        let Some((&depth, prefix)) = x.shape.split_last() else {
            return Err(error("projection activation requires a feature axis"));
        };
        if let Boundary::Heads(layout) = self.boundary {
            layout.validate(x.shape)?;
        }
        if depth != r.k
            || prefix.iter().try_fold(1usize, |n, d| n.checked_mul(*d)) != Some(r.rows)
            || x.dtype != DataType::Float32
        {
            return Err(error(format!(
                "expected F32 activation [{},{}], got {:?} {:?}",
                r.rows, r.k, x.dtype, x.shape
            )));
        }
        for (y, n) in outputs.iter().zip(widths) {
            if y.shape.split_last() != Some((n, prefix))
                || y.dtype != DataType::Float32
                || (!y.is_contiguous() && (r.rows > self.shared.tile || widths.len() > 1))
            {
                return Err(error(format!(
                    "expected dense F32 projection output [{},{n}], got {:?} {:?}",
                    r.rows, y.dtype, y.shape
                )));
            }
            host::validate_host_output("ANE projection", y)?;
        }
        let shared = &self.shared;
        let pairing = shared
            .pairing
            .as_ref()
            .filter(|p| {
                r.rows == 1 && normalization.is_some() && p.active.load(Ordering::Relaxed) > 1
            })
            .map(|p| p.wait);
        let mut guard = shared.programs.lock(pairing.is_some())?;
        if guard.value.is_none() {
            guard.value = Some(shared.bind_procedures(r, &self.counters)?);
        }
        if let (Some(wait), Some((norm, scale)), Some(skip)) = (pairing, normalization, skip) {
            let y = &mut outputs[0];
            let timing = self.counters.timing.get().map(|t| &t[1]);
            shared.programs.submit(
                guard,
                wait,
                |bank, row| {
                    let start = timing.map(|_| std::time::Instant::now());
                    let p = decode_program(bank, row + 1)?;
                    let mut dst = p.input.as_f32_slice_mut().map_err(error)?;
                    norm.write_surface(
                        skip,
                        scale,
                        &mut dst[row * r.k..(row + 1) * r.k],
                        ctx.for_workspace(ctx.workspace()),
                    )?;
                    drop(dst);
                    if let (Some(t), Some(start)) = (timing, start) {
                        t.input_ns
                            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    Ok(())
                },
                |bank, width| {
                    let p = decode_program(bank, width)?;
                    let start = timing.map(|_| std::time::Instant::now());
                    p.run().map_err(|e| {
                        error(format!(
                            "SwiGLU decode width {width}: {e}. Retry without pairing"
                        ))
                    })?;
                    if let (Some(t), Some(start)) = (timing, start) {
                        t.run_ns
                            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        t.calls.fetch_add(1, Ordering::Relaxed);
                    }
                    self.counters.calls.fetch_add(1, Ordering::Relaxed);
                    if width == 2 {
                        self.counters.paired.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(())
                },
                |bank, row| {
                    let start = timing.map(|_| std::time::Instant::now());
                    let result = decode_program(bank, row + 1)?.outputs[0]
                        .as_f32_slice()
                        .map_err(error)?;
                    norm::publish(
                        post,
                        y,
                        skip,
                        Some((0, &result[row * r.n..(row + 1) * r.n])),
                        ctx.for_workspace(ctx.workspace()),
                    )?;
                    drop(result);
                    if let (Some(t), Some(start)) = (timing, start) {
                        t.output_ns
                            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    Ok(())
                },
            )?;
            self.counters.rows.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let staged_attention = if let Boundary::Attention(a) = &self.boundary
            && r.rows > shared.tile
        {
            let [dst] = ep::WorkspaceLayout::new([norm::activation(r.rows, r.k)?])?
                .bind(ctx.workspace())?;
            a.run(x, extra, dst.ptr())?;
            // SAFETY: the prepared workspace is disjoint from the projection
            // operands and attention initialized all rows. This boundary has
            // no output normalization or other consumer of the workspace.
            Some(unsafe { std::slice::from_raw_parts(dst.ptr().0.cast::<f32>(), r.rows * r.k) })
        } else {
            None
        };
        let _surfaces = shared.lock_surfaces()?;
        let programs = guard
            .value
            .as_ref()
            .ok_or_else(|| error("missing compiled ANE program"))?;
        // The extra two-row view is reserved for paired decode only.
        let programs = &programs[..programs.len() - usize::from(shared.pairing.is_some())];
        let timing = self
            .counters
            .timing
            .get()
            .map(|t| &t[usize::from(r.rows == 1)]);
        let mut start = 0;
        let (counts, _) = shared.exact_prefill.map_or_else(
            || tiles::schedule(r.rows, shared.tile, shared.decode),
            |shapes| shapes.schedule(r.rows),
        );
        for p in programs
            .iter()
            .zip(counts)
            .flat_map(|(p, n)| std::iter::repeat_n(p, n))
        {
            let count = (r.rows - start).min(p.procedure.width);
            let values = count * r.k;
            let input_begin = timing.map(|_| std::time::Instant::now());
            {
                let src = match staged_attention {
                    Some(src) => src,
                    None => host::contiguous_f32_slice(x)?,
                };
                let mut dst = p.input.as_f32_slice_mut().map_err(error)?;
                if let Boundary::Attention(a) = &self.boundary
                    && staged_attention.is_none()
                {
                    a.run(
                        x,
                        extra,
                        ep::DevicePtrMut(dst[..values].as_mut_ptr().cast()),
                    )?;
                } else if let Boundary::Heads(layout) = self.boundary {
                    if let Some(gate) = gate {
                        layout.write_gated(
                            src,
                            gate,
                            start,
                            &mut dst[..values],
                            std::convert::identity,
                        )?;
                    } else {
                        layout.write(src, start, &mut dst[..values])?;
                    }
                } else if let Some((norm, scale)) = normalization {
                    let src = &src[start * r.k..start * r.k + values];
                    let dest = dst
                        .get_mut(..values)
                        .ok_or_else(|| error("ANE input surface shorter than its RMS tile"))?;
                    norm.write_surface(src, scale, dest, ctx.for_workspace(ctx.workspace()))?;
                } else {
                    dst[..values].copy_from_slice(&src[start * r.k..start * r.k + values]);
                }
                // A larger procedure may have written the same surface.
                dst[values..].fill(0.);
            }
            let run_begin = timing.map(|_| std::time::Instant::now());
            p.run().map_err(|e| {
                error(format!(
                    "ANE projection rows {start}..{}: {e}",
                    start + count
                ))
            })?;
            let output_begin = timing.map(|_| std::time::Instant::now());
            let mut staged_output = 0;
            for (i, ((y, &n), surface)) in
                outputs.iter_mut().zip(widths).zip(&p.outputs).enumerate()
            {
                let result = surface.as_f32_slice().map_err(error)?;
                let valid = &result[..count * n];
                if let Some(Some(layout)) = self.layouts.banks.get(i) {
                    let bias = multi::bias(inputs, i)
                        .map(host::contiguous_f32_slice)
                        .transpose()?;
                    layout.publish(y, start, valid, bias, cache)?;
                    if bias.is_none() && layout.mode.is_none() {
                        staged_output += valid.len();
                    }
                    continue;
                }
                if widths.len() > 1
                    && let Some(bias) = multi::bias(inputs, i)
                {
                    multi::publish(y, start * n, valid, bias)?;
                    continue;
                }
                if let Some(skip) = skip {
                    norm::publish(
                        post,
                        y,
                        skip,
                        Some((start * n, valid)),
                        ctx.for_workspace(ctx.workspace()),
                    )?;
                    continue;
                }
                staged_output += valid.len();
                if count == r.rows {
                    host::write_dense_f32(y, valid)?;
                } else {
                    let shape = [valid.len()];
                    let offset = y
                        .byte_offset
                        .checked_add(start * n * 4)
                        .ok_or_else(|| error("tiled ANE output offset overflow"))?;
                    let mut view = TensorMut::new(y.data, y.dtype, &shape, &[1], y.device)
                        .with_byte_offset(offset);
                    host::write_dense_f32(&mut view, valid)?;
                }
            }
            if let (Some(t), Some(a), Some(b), Some(c)) =
                (timing, input_begin, run_begin, output_begin)
            {
                let output_ns = c.elapsed().as_nanos() as u64;
                t.input_ns
                    .fetch_add((b - a).as_nanos() as u64, Ordering::Relaxed);
                t.run_ns
                    .fetch_add((c - b).as_nanos() as u64, Ordering::Relaxed);
                t.output_ns.fetch_add(output_ns, Ordering::Relaxed);
                t.calls.fetch_add(1, Ordering::Relaxed);
            }
            let direct = gate.is_some()
                || normalization.is_some()
                || (matches!(self.boundary, Boundary::Attention(_)) && staged_attention.is_none());
            let staged_input = if direct { 0 } else { values };
            if staged_input + staged_output > 0 {
                self.counters
                    .staged_bytes
                    .fetch_add((staged_input + staged_output) * 4, Ordering::Relaxed);
            }
            if p.procedure.width > count {
                self.counters
                    .padding_rows
                    .fetch_add(p.procedure.width - count, Ordering::Relaxed);
            }
            self.counters.calls.fetch_add(1, Ordering::Relaxed);
            start += count;
        }
        if start != r.rows {
            return Err(error(format!(
                "ANE procedures covered {start} of {} projection rows. Rebuild the program bank for this tile cap",
                r.rows
            )));
        }
        self.counters.rows.fetch_add(r.rows, Ordering::Relaxed);
        Ok(())
    }
}

impl ExecutionProvider for MixedPrecisionProvider {
    fn name(&self) -> &str {
        "ane-mixed"
    }
    fn device_type(&self) -> DeviceType {
        self.host.device_type()
    }
    fn device_id(&self) -> DeviceId {
        self.host.device_id()
    }
    fn initialize(&mut self, _: &ep::EpConfig) -> Result<()> {
        probe()
    }
    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }
    fn resource_domain(&self) -> Option<&ep::resources::ResourceDomain> {
        self.host.resource_domain()
    }
    fn host_payload_funding(&self) -> Option<ep::HostPayloadFunding> {
        self.host.host_payload_funding()
    }
    fn workspace_preparation_context(&self) -> ep::WorkspaceContextReader {
        self.host.workspace_preparation_context()
    }
    fn weight_delivery(&self, n: &Node, v: u64) -> ep::NodeWeightDelivery {
        self.host.weight_delivery(&residual::host_node(n), v)
    }
    fn prepare_static_constants(
        &self,
        n: &Node,
        v: u64,
        flags: &[bool],
        values: &[Option<ep::KernelConstantInput<'_>>],
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>> {
        match residual::host_node(n) {
            std::borrow::Cow::Borrowed(n) => {
                self.host.prepare_static_constants(n, v, flags, values)
            }
            std::borrow::Cow::Owned(node) => self.host.prepare_static_constants(
                &node,
                v,
                &flags[..flags.len().min(node.inputs().len())],
                &values[..values.len().min(node.inputs().len())],
            ),
        }
    }
    fn create_node_run_state(&self, n: &Node, v: u64) -> Result<Option<Box<dyn ep::NodeRunState>>> {
        self.host.create_node_run_state(&residual::host_node(n), v)
    }
    fn supports_op(
        &self,
        n: &Node,
        v: u64,
        s: &[Shape],
        d: &[DataType],
        l: &[TensorLayout],
    ) -> KernelMatch {
        if let Some(count) = residual::projection_inputs(n) {
            if d.get(count..n.inputs().len()).is_none_or(|suffix| {
                if n.attr(context::OPSET).is_some() {
                    suffix
                        != [
                            DataType::Float32,
                            DataType::Float32,
                            DataType::Float32,
                            DataType::Bool,
                        ]
                } else {
                    !suffix.iter().all(|t| *t == DataType::Float32)
                }
            }) {
                return KernelMatch::unsupported(
                    "expected F32 projection auxiliaries and a final Bool mask for masked attention",
                );
            }
            return self.host.supports_op(
                &residual::plain(n),
                v,
                &s[..s.len().min(count)],
                &d[..count],
                &l[..l.len().min(count)],
            );
        }
        self.host.supports_op(n, v, s, d, l)
    }
    fn retains_model_function(
        &self,
        n: &Node,
        v: u64,
        d: &[DataType],
        f: &nxrt_ir::onnx::FunctionProto,
        local: bool,
    ) -> bool {
        self.host.retains_model_function(n, v, d, f, local)
    }
    fn partition_preparation_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        self.host.partition_preparation_passes()
    }
    fn custom_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        let mut passes = self.host.custom_passes();
        if let Some(boundary) = self.profile.prefill_boundary() {
            for pass in &mut passes {
                pass.set_fusion_boundary(boundary.clone());
            }
        }
        passes.push(Box::new(residual::Fuse {
            profile: self.profile,
            packed: self.packed.clone(),
            direct_normalization: self.direct_normalization,
        }));
        passes
    }
    fn claim_graph(&self, g: &Graph) -> Result<Vec<nxrt_ir::NodeId>> {
        let mut ids = self.host.claim_graph(g)?;
        let claimed: std::collections::HashSet<_> = ids.iter().copied().collect();
        for (id, node) in g.nodes().iter() {
            if (self.profile.candidate(g, node)
                || (self.packed.is_some() && packed::candidate(g, node)))
                && !claimed.contains(&id)
            {
                ids.push(id);
            }
        }
        Ok(ids)
    }
    fn get_graph_kernel(
        &self,
        req: ep::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        v: u64,
    ) -> Result<Box<dyn Kernel>> {
        if let Some(target) = &self.packed
            && packed::candidate(req.graph, req.node)
            && req.inputs == req.node.inputs()
        {
            if let Some(kernel) = target.compile(&req, shapes, self.counters.clone())? {
                if self.calibrate {
                    // Do not admit a second, dense copy of a mapped matrix just to
                    // time the host path. Both lanes read the original packed bank.
                    let mut streamed = req.node.clone();
                    streamed
                        .attributes
                        .insert("_nxrt_stream_decoded_rows".into(), Attribute::Int(1));
                    let host = self.host.get_kernel(&streamed, shapes, v)?;
                    return Ok(Box::new(calibration::CalibratedProjection::new(
                        host,
                        kernel,
                        req.node.id(),
                        self.counters.clone(),
                    )));
                }
                return Ok(kernel);
            }
            if !self.profile.linear_prefill {
                return self.host.get_kernel(req.node, shapes, v);
            }
        }
        if self.profile.candidate(req.graph, req.node) && req.inputs == req.node.inputs() {
            let residual = residual::projection_inputs(req.node);
            let heads = heads::Heads::compile(req.node, shapes)?;
            let attention = || context::Attention::compile(self.host.as_ref(), req.node, shapes);
            let host = || -> Result<Box<dyn Kernel>> {
                if let Some(count) = residual {
                    let projection = self.host.get_kernel(
                        &residual::plain(req.node),
                        shapes
                            .get(..count)
                            .ok_or_else(|| error("missing residual projection weight shapes"))?,
                        v,
                    )?;
                    let transform = if req.node.attr(context::OPSET).is_some() {
                        Some(HostInput::Attention(attention()?))
                    } else if let Some(layout) = heads {
                        Some(HostInput::Heads(layout))
                    } else {
                        norm::Norm::compile(self.host.as_ref(), req.node, shapes, None)?
                            .map(HostInput::Rms)
                    };
                    Ok(Box::new(residual::Host {
                        layouts: output_heads::compile(req.node, shapes)?,
                        projection,
                        transform,
                        post: norm::Post::compile(self.host.as_ref(), req.node, shapes)?,
                    }))
                } else {
                    self.host.get_kernel(req.node, shapes, v)
                }
            };
            if let Some(region) = Region::parse(req.node, shapes)
                && self.profile.select(req.node, &region)
            {
                let banks: Arc<[_]> = (0..region.op.formats().len())
                    .map(|i| retained(&req, region.op.weight_slot(i)))
                    .collect::<Result<_>>()?;
                let key = BankKey::new(&region, &banks);
                if let Some(plan) = &self.admission
                    && !plan.permits(req.node.id(), region.parameters() * 2, &key)?
                {
                    return host();
                }
                let mut cache = self
                    .programs
                    .lock()
                    .map_err(|_| error("ANE cache poisoned; recreate the provider"))?;
                let shared = if let Some(local) = cache.banks.get(&key) {
                    local.program.clone()
                } else {
                    let pairing = self
                        .pool
                        .as_ref()
                        .and_then(|pool| pool.pairing.clone())
                        .filter(|_| {
                            self.profile.decode(&region) && self.profile.tile_rows.get() > 2
                        });
                    let candidate = SharedProgram {
                        banks: banks.clone(),
                        // Paired decode writes rows from two workers into the same bank.
                        surfaces: pairing.is_none().then(|| cache.surfaces.clone()),
                        compiled: Arc::default(),
                        programs: Default::default(),
                        pairing,
                        tile: self.profile.tile_rows.get(),
                        exact_prefill: self.profile.shapes(&region),
                        decode: self.profile.decode(&region),
                        blockwise: self.blockwise,
                    };
                    let program = match &self.pool {
                        Some(pool) => pool.bind(req.node.id(), &key, candidate)?,
                        None => Arc::new(candidate),
                    };
                    cache.banks.insert(
                        key,
                        LocalProgram {
                            _owners: banks,
                            program: program.clone(),
                        },
                    );
                    program
                };
                return Ok(Box::new(Projection {
                    layouts: output_heads::compile(req.node, shapes)?,
                    post: norm::Post::compile(self.host.as_ref(), req.node, shapes)?,
                    boundary: match norm::Norm::compile(
                        self.host.as_ref(),
                        req.node,
                        shapes,
                        Some(shared.tile),
                    )? {
                        Some(norm) => Boundary::Normalized(norm),
                        None if req.node.attr(context::OPSET).is_some() => {
                            Boundary::Attention(attention()?)
                        }
                        None if residual.is_some() => {
                            heads.map_or(Boundary::Residual, Boundary::Heads)
                        }
                        None => Boundary::Plain,
                    },
                    region,
                    shared,
                    immutable: true,
                    counters: self.counters.clone(),
                }));
            }
            return host();
        }
        self.host.get_graph_kernel(req, shapes, v)
    }
    fn get_kernel(&self, n: &Node, s: &[Vec<usize>], v: u64) -> Result<Box<dyn Kernel>> {
        self.host.get_kernel(n, s, v)
    }
    fn allocate(&self, size: usize, alignment: usize) -> Result<ep::DeviceBuffer> {
        self.host.allocate(size, alignment)
    }
    fn deallocate(&self, b: ep::DeviceBuffer) -> Result<()> {
        self.host.deallocate(b)
    }
    fn synchronous_host_workspace(&self) -> Option<&dyn ep::SynchronousHostWorkspace> {
        self.host.synchronous_host_workspace()
    }
    fn allocate_workspace(
        &self,
        c: ep::CapacityRange,
        a: usize,
        r: nxrt_memory_api::MemoryRole,
    ) -> Result<ep::WorkspaceAllocation> {
        self.host.allocate_workspace(c, a, r)
    }
    fn deallocate_workspace(&self, w: ep::WorkspaceAllocation) -> Result<()> {
        self.host.deallocate_workspace(w)
    }
    fn replace_workspace(
        &self,
        o: &mut Option<ep::WorkspaceAllocation>,
        c: ep::CapacityRange,
        a: usize,
        r: nxrt_memory_api::MemoryRole,
    ) -> Result<ep::WorkspaceAllocation> {
        self.host.replace_workspace(o, c, a, r)
    }
    fn copy(&self, a: &ep::DeviceBuffer, b: &mut ep::DeviceBuffer, n: usize) -> Result<()> {
        self.host.copy(a, b, n)
    }
    fn copy_async(
        &self,
        a: &ep::DeviceBuffer,
        b: &mut ep::DeviceBuffer,
        n: usize,
    ) -> Result<ep::Fence> {
        self.host.copy_async(a, b, n)
    }
    fn sync(&self) -> Result<()> {
        self.host.sync()
    }
}
fn candidate(g: &Graph, n: &Node) -> bool {
    if matches!(n.op_type.as_str(), residual::OP | norm::OP | norm::SWIGLU)
        && residual::projection_inputs(n) == Some(4)
    {
        return matches!(n.inputs(),[_,_,_,_,Some(skip),..] if g.value(*skip).dtype()==DataType::Float32)
            && candidate(g, &residual::plain(n));
    }
    let [Some(x), Some(gate), Some(up), Some(down), biases @ ..] = n.inputs() else {
        return false;
    };
    n.domain() == nxrt_ir::RUNTIME_DOMAIN
        && n.op_type == "BlockQuantizedSwiGLU"
        && matches!(n.outputs(),[Some(y)] if g.value(*y).dtype()==DataType::Float32)
        && biases.iter().all(Option::is_none)
        && g.effective_opset(n) == Some(1)
        && g.value(*x).dtype() == DataType::Float32
        && [gate, up, down]
            .iter()
            .all(|id| g.is_constant_initializer(**id) && g.value(**id).dtype() == DataType::Uint8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, ValueId};

    #[test]
    fn only_native_program_resource_denials_are_recoverable() {
        use objc2_foundation::{NSDictionary, NSError, NSNumber, NSString};
        let native = |domain: &str, code, stage, status| {
            let stage = NSNumber::numberWithInteger(stage);
            let status = NSNumber::numberWithInteger(status);
            let info = NSDictionary::from_slices(
                &[
                    &*NSString::from_str("_ANEErrorLoadStage"),
                    &*NSString::from_str("_ANEErrorUnderlyingStatus"),
                ],
                &[stage.as_ref(), status.as_ref()],
            );
            // SAFETY: keys are NSStrings and both NSNumber values are Objective-C objects.
            let ns = unsafe {
                NSError::errorWithDomain_code_userInfo(
                    &NSString::from_str(domain),
                    code,
                    Some(&info),
                )
            };
            ane::Error::Ane(ane::AneError::NSError(ns))
        };
        let compile = |cause| ane::Error::Compilation {
            operations: "linear".into(),
            source: Box::new(cause),
        };
        let domain = "com.apple.appleneuralengine";
        assert!(program_capacity_error(&compile(native(domain, 54, 4, 5))));
        assert!(!program_capacity_error(&native(domain, 54, 4, 5)));
        for cause in [
            native("other", 54, 4, 5),
            native(domain, 55, 4, 5),
            native(domain, 54, 3, 5),
            native(domain, 54, 4, 6),
            ane::Error::Ane(ane::AneError::NSError(NSError::new(
                54,
                &NSString::from_str(domain),
            ))),
            ane::Error::Metadata("no ANE resources"),
        ] {
            assert!(!program_capacity_error(&compile(cause)));
        }
    }

    fn fixture() -> (Node, Vec<Vec<usize>>) {
        let mut op = Node::new(
            NodeId(0),
            "BlockQuantizedSwiGLU",
            (0..4).map(|i| Some(ValueId(i))).collect(),
            vec![ValueId(4)],
        )
        .with_domain(nxrt_ir::RUNTIME_DOMAIN);
        for (key, value) in [("K", 512), ("N_ff", 1024), ("N", 512)] {
            op.attributes.insert(key.into(), Attribute::Int(value));
        }
        op.attributes.insert(
            "formats".into(),
            Attribute::Strings(vec![b"gguf:q4_0".to_vec(); 3]),
        );
        (
            op,
            vec![
                vec![1, 128, 512],
                vec![1024, 16, 18],
                vec![1024, 16, 18],
                vec![512, 32, 18],
            ],
        )
    }
    #[test]
    fn split_columns_read_each_original_row_without_repacking() {
        assert_eq!(
            hidden_slices(8960, Format::Q4_0).collect::<Vec<_>>(),
            [0..4480, 4480..8960]
        );
        let odd = hidden_slices(8448, Format::Q4K).collect::<Vec<_>>();
        assert_eq!(odd, [0..4352, 4352..8448]);
        let mut raw = vec![0u8; 6 * 18];
        for (i, block) in raw.chunks_exact_mut(18).enumerate() {
            block[..2].copy_from_slice(&f16::ONE.to_le_bytes());
            block[2..].fill((i as u8 + 8) * 17);
        }
        let (codes, scales) = signed_slice(&raw, [3, 64], 1..3, 32..64).unwrap();
        assert_eq!(scales, [1., 1.]);
        assert_eq!(&codes[..16], &[0x33; 16]);
        assert_eq!(&codes[16..], &[0x55; 16]);
        let slice = decode_slice(Format::Q4_0, &raw, [3, 64], 1..3, 32..64).unwrap();
        for (i, value) in slice.iter().enumerate() {
            assert_eq!(value.to_f32(), if i < 32 { 3. } else { 5. });
        }
        assert!(decode_slice(Format::Q4_0, &raw, [3, 64], 0..3, 16..48).is_err());
        assert!(decode_slice(Format::Q4_0, &raw, [3, 64], 1..4, 0..32).is_err());
    }

    #[test]
    fn signed_constants_validate_span_and_actual_fp16_products() {
        let mut b = [0x99; 18];
        b[..2].copy_from_slice(&f16::MAX.to_le_bytes());
        assert!(signed_slice(&b, [1, 32], 0..1, 0..32).is_ok());
        assert!(signed_slice(&b[1..], [1, 32], 0..1, 0..32).is_err());
        assert!(signed_slice(&b, [1, 32], 0..1, 1..32).is_err());
        for byte in [0x9a, 0xa9, 0x09, 0x90] {
            b[2] = byte;
            assert!(signed_slice(&b, [1, 32], 0..1, 0..32).is_err());
        }
        b[..2].copy_from_slice(&f16::NAN.to_le_bytes());
        assert!(signed_slice(&b, [1, 32], 0..1, 0..32).is_err());
    }
    #[test]
    fn q4_0_narrowing_matches_scalar_for_every_half_scale() {
        let mut block = [0u8; 18];
        for (i, pair) in block[2..].iter_mut().enumerate() {
            *pair = ((15 - i) << 4 | i) as u8;
        }
        for bits in 0..=u16::MAX {
            block[..2].copy_from_slice(&bits.to_le_bytes());
            let mut values = [0f32; 32];
            nxrt_quantization::dequantize_gguf_rows(Format::Q4_0, &block, 1, 32, &mut values)
                .unwrap();
            let expected = values.map(f16::from_f32);
            let bank = decode_slice(Format::Q4_0, &block, [1, 32], 0..1, 0..32);
            if expected.iter().all(|v| v.is_finite()) {
                assert_eq!(
                    bank.unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    expected.map(f16::to_bits),
                    "scale bits {bits:#06x}"
                );
            } else {
                assert!(bank.is_err(), "scale bits {bits:#06x}");
            }
        }
    }

    #[test]
    fn mapped_bank_uses_exact_rows_including_a_partial_final_tile() {
        let mut src = vec![0u8; 513 * 18];
        for row in src.chunks_exact_mut(18) {
            row[..2].copy_from_slice(&f16::ONE.to_le_bytes());
            row[2..].fill(0x99);
        }
        let bank = decode_slice(Format::Q4_0, &src, [513, 32], 0..513, 0..32).unwrap();
        assert_eq!(bank.len(), 513 * 32);
        assert!(bank.iter().all(|&x| x == f16::ONE));
        assert!(decode_slice(Format::Q4_0, &src[1..], [513, 32], 0..513, 0..32).is_err());
        src[..2].copy_from_slice(&f16::INFINITY.to_le_bytes());
        assert!(decode_slice(Format::Q4_0, &src, [513, 32], 0..513, 0..32).is_err());
    }
    #[test]
    fn arithmetic_and_geometry_are_binding() {
        let (mut op, mut shapes) = fixture();
        op.attributes
            .insert("block_layout_version".into(), Attribute::Int(2));
        assert!(Region::parse(&op, &shapes).is_none());
        op.attributes
            .insert("block_layout_version".into(), Attribute::Int(1));
        assert!(Region::parse(&op, &shapes).is_some());
        shapes[3][1] -= 1;
        assert!(Region::parse(&op, &shapes).is_none());
        shapes[3][1] += 1;
        op.attributes.insert(
            "activation_arithmetic".into(),
            Attribute::String(b"q8_0".to_vec()),
        );
        assert!(Region::parse(&op, &shapes).is_none());
    }
    #[test]
    fn siblings_share_identical_mappings_only() {
        let (op, shapes) = fixture();
        let region = Region::parse(&op, &shapes).unwrap();
        let pool = ProgramPool::default();
        let bind_at = |pool: &ProgramPool, node, v, tile, blockwise| {
            let banks: [_; 3] = std::array::from_fn(|_| nxrt_ir::TensorBytes::from(vec![v; 16]));
            let key = BankKey::new(&region, &banks);
            pool.bind(
                nxrt_ir::NodeId(node),
                &key,
                SharedProgram {
                    exact_prefill: None,
                    banks: banks.into(),
                    surfaces: pool.pairing.is_none().then(Arc::default),
                    compiled: Arc::default(),
                    programs: Default::default(),
                    pairing: pool.pairing.clone(),
                    tile,
                    blockwise,
                    decode: true,
                },
            )
        };
        let bind = |v, tile, blockwise| bind_at(&pool, 3, v, tile, blockwise);
        let first = bind(1, 128, false).unwrap();
        let bytes = std::num::NonZeroUsize::new(48).unwrap();
        let shorter = pool.prefix_view(&[(3, bytes)], &[(7, bytes)]).unwrap();
        let prefix = bind_at(&shorter, 7, 1, 128, false).unwrap();
        assert!(Arc::ptr_eq(&first.compiled, &prefix.compiled));
        assert!(bind_at(&shorter, 7, 2, 128, false).is_err());
        assert!(bind_at(&shorter, 3, 1, 128, false).is_err());
        let sibling = bind(1, 128, false).unwrap();
        assert!(Arc::ptr_eq(&first.compiled, &sibling.compiled));
        assert!(!Arc::ptr_eq(
            first.surfaces.as_ref().unwrap(),
            sibling.surfaces.as_ref().unwrap()
        ));
        let paired = ProgramPool::with_decode_pairing(std::num::NonZeroU16::MIN);
        let a = bind_at(&paired, 3, 1, 128, false).unwrap();
        let b = bind_at(&paired, 3, 1, 128, false).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        assert!(bind(2, 128, false).is_err());
        assert!(bind(1, 64, false).is_err());
        assert!(bind(1, 128, true).is_err());
    }

    #[test]
    fn cache_ignores_batch_size_but_separates_weights_and_geometry() {
        let (op, shapes) = fixture();
        let mut r = Region::parse(&op, &shapes).unwrap();
        let banks: [_; 3] = std::array::from_fn(|i| nxrt_ir::TensorBytes::from(vec![i as u8; 16]));
        let key = BankKey::new(&r, &banks);
        r.rows = 1;
        assert!(key == BankKey::new(&r, &banks.clone()));
        let mut other = banks.clone();
        other[1] = vec![9; 16].into();
        assert!(key != BankKey::new(&r, &other));
        r.k *= 2;
        assert!(key != BankKey::new(&r, &banks));
        r.k /= 2;
        let Operation::SwiGlu {
            ref mut formats, ..
        } = r.op
        else {
            panic!()
        };
        formats[0] = Format::Q8_0;
        assert!(key != BankKey::new(&r, &banks));
    }

    #[test]
    #[ignore = "requires Apple Neural Engine and IOSurface access"]
    fn workers_share_compilation_and_reuse_only_their_own_ports() -> Result<()> {
        const K: usize = 64;
        const TILE: usize = 128;
        let pool = ProgramPool::default();
        let worker = |value: f32| -> Result<_> {
            let counters = Counters::default();
            let surfaces = Arc::default();
            let mut bindings = vec![];
            for layer in 1..=5 {
                // Grow the output independently of the input, then reuse
                // the larger surface for narrower banks as well.
                let region = Region {
                    rows: TILE,
                    k: K,
                    n: if layer % 2 == 0 { 2 * K } else { K },
                    op: Operation::Linear(Format::Q8_0),
                };
                // Each row projects column zero with a different layer gain.
                let mut row = [0u8; 68];
                row[..2].copy_from_slice(&f16::ONE.to_le_bytes());
                row[2] = layer as u8;
                let banks = [nxrt_ir::TensorBytes::from(row.repeat(region.n))];
                let key = BankKey::new(&region, &banks);
                let program = pool.bind(
                    nxrt_ir::NodeId(layer),
                    &key,
                    SharedProgram {
                        exact_prefill: None,
                        banks: banks.into(),
                        surfaces: Some(Arc::clone(&surfaces)),
                        compiled: Arc::default(),
                        programs: Default::default(),
                        pairing: None,
                        tile: TILE,
                        blockwise: false,
                        decode: false,
                    },
                )?;
                let bound = program.bind_procedures(&region, &counters)?;
                bindings.push(bound);
            }
            let mut addresses = vec![];
            // Exercise even the first binding after its slot was replaced.
            let ports = surfaces.lock().unwrap();
            for (i, bound) in bindings.iter().enumerate() {
                let layer = i + 1;
                let full = &bound[0];
                full.input.as_f32_slice_mut().map_err(error)?.fill(value);
                full.run().map_err(error)?;
                let output = &full.outputs[0];
                assert!(
                    output
                        .as_f32_slice()
                        .map_err(error)?
                        .iter()
                        .all(|&v| v == value * layer as f32)
                );
                addresses.push((
                    full.input.base_address().as_ptr() as usize,
                    output.base_address().as_ptr() as usize,
                ));
            }
            assert_eq!(addresses[0].0, addresses[1].0);
            assert_ne!(addresses[0].1, addresses[1].1);
            assert!(addresses[1..].iter().all(|a| a == &addresses[1]));
            let bytes = TILE * K * 4;
            // One input and two output allocations. Four input reuses and
            // three output reuses of widths K, 2K and K.
            assert_eq!(counters.surface_bytes(), (4 * bytes, 8 * bytes));
            drop(ports);
            Ok((counters.snapshot().0, addresses[1], surfaces))
        };
        std::thread::scope(|scope| {
            let peer = scope.spawn(|| worker(-2.));
            let (a, left, _owner) = worker(1.)?;
            let (b, right, _peer) = peer.join().unwrap()?;
            assert_eq!(a + b, 5);
            assert_ne!(left.0, right.0);
            assert_ne!(left.1, right.1);
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires Apple Neural Engine and IOSurface access"]
    fn shared_swiglu_handles_partial_tiles_and_decode() -> Result<()> {
        for blockwise in [false, true] {
            run_shared_swiglu(blockwise, false)?;
            run_shared_swiglu(blockwise, true)?;
        }
        Ok(())
    }
    fn run_shared_swiglu(blockwise: bool, pair: bool) -> Result<()> {
        // Identity matrices in Q4_0. The expected activation at every element
        // is x * SiLU(x), independent of the preceding request's padding.
        const K: usize = 64;
        let mut bytes = vec![0x88u8; K * 2 * 18];
        for (i, block) in bytes.chunks_exact_mut(18).enumerate() {
            block[..2].copy_from_slice(&f16::ONE.to_le_bytes());
            let col = i / 2;
            if col / 32 == i % 2 {
                block[2 + col % 16] += if col % 32 < 16 { 1 } else { 16 };
            }
        }
        let bank = nxrt_ir::TensorBytes::from(bytes);
        let shared = Arc::new(SharedProgram {
            exact_prefill: None,
            banks: vec![bank.clone(); 3].into(),
            surfaces: None,
            compiled: Arc::default(),
            programs: Default::default(),
            pairing: pair.then(|| Pairing {
                active: Arc::default(),
                wait: std::time::Duration::ZERO,
            }),
            tile: 128,
            blockwise,
            decode: true,
        });
        let counters = Arc::<Counters>::default();
        assert!(counters.timings().is_none());
        counters.enable_timing();
        for rows in [32, 1, 33, 65, 31, 34, 1, 128, 129, 182, 257] {
            let region = Region {
                rows,
                k: K,
                n: K,
                op: Operation::SwiGlu {
                    hidden: K,
                    formats: [Format::Q4_0; 3],
                },
            };
            let mut projection = Projection {
                layouts: Default::default(),
                boundary: Boundary::Plain,
                post: None,
                region,
                shared: shared.clone(),
                immutable: true,
                counters: counters.clone(),
            };
            let data: Vec<_> = (0..rows * K)
                .map(|i| ((i + rows) % 65) as f32 / 8. - 4.)
                .collect();
            let shape = [rows, K];
            let strides = [K as i64, 1];
            let x = TensorView::new(
                ep::DevicePtr(data.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let w = TensorView::new(
                ep::DevicePtr(bank.as_ptr().cast()),
                DataType::Uint8,
                &[K, 2, 18],
                &[36, 18, 1],
                DeviceId::cpu(),
            );
            let mut out = vec![f32::NAN; rows * K + 2];
            let y = TensorMut::new(
                ep::DevicePtrMut(out.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(4);
            projection.execute(&[x, w, w, w], &mut [y])?;
            let mut fused = vec![f32::NAN; rows * K + 2];
            let y = TensorMut::new(
                ep::DevicePtrMut(fused.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(4);
            projection.boundary = Boundary::Residual;
            assert!(!projection.can_run_in_place(0));
            projection.execute(&[x, w, w, w, x], &mut [y])?;
            assert!(fused[0].is_nan() && fused[rows * K + 1].is_nan());
            for ((v, a), b) in data.iter().zip(&out[1..]).zip(&fused[1..]) {
                assert_eq!(v + a, *b);
            }
            assert!(out[0].is_nan() && out[rows * K + 1].is_nan());
            for (value, result) in data.iter().zip(&out[1..]) {
                let expected = value * value / (1. + (-value).exp());
                assert!(
                    (expected - result).abs() < 0.015 * (1. + expected),
                    "{rows} rows: x={value} expected {expected}, got {result}"
                );
            }
        }
        let guard = shared.programs.lock(false).unwrap();
        let programs = guard.value.as_ref().unwrap();
        assert_eq!(programs.len(), 5 + usize::from(pair));
        if pair {
            // Row zero is prepared and consumed through the solo view even
            // when the other owner dispatches both rows through the wider view.
            let solo = decode_program(&guard.value, 1)?;
            let both = decode_program(&guard.value, 2)?;
            solo.input.as_f32_slice_mut().map_err(error)?.fill(1.);
            both.input.as_f32_slice_mut().map_err(error)?[K..].fill(-2.);
            both.procedure
                .executable
                .run(&[&both.input], Some(&[&both.outputs[0]]), None)
                .map_err(error)?;
            for (view, offset, x) in [(solo, 0, 1f32), (both, K, -2f32)] {
                let expected = x * x / (1. + (-x).exp());
                let result = view.outputs[0].as_f32_slice().map_err(error)?;
                assert!(
                    result[offset..offset + K]
                        .iter()
                        .all(|v| (v - expected).abs() < 0.015)
                );
            }
        }
        for p in programs {
            assert_eq!(p.input.base_address(), programs[0].input.base_address());
            assert_eq!(
                p.outputs[0].base_address(),
                programs[0].outputs[0].base_address()
            );
            assert_ne!(p.input.base_address(), p.outputs[0].base_address());
        }
        assert_eq!(counters.snapshot(), (1, 30, 1786));
        assert_eq!(counters.staged_bytes(), 893 * K * (8 + 4));
        let [prefill, decode] = counters.timings().unwrap();
        assert_eq!((prefill[0], decode[0]), (26, 4));
        assert!(prefill[2] > 0 && decode[2] > 0);
        Ok(())
    }

    #[test]
    fn linear_surface_layout_preserves_elements_and_prices_only_bindable_tiles() {
        assert_eq!(output_layout(33, 64), Some([33, 64]));
        assert_eq!(output_layout(128, 260), Some([2080, 16]));
        assert_eq!(output_layout(17, 17), None);
        assert_eq!(output_layout(usize::MAX, 17), None);
        let region = Region {
            rows: 84,
            k: 8192,
            n: 260,
            op: Operation::Linear(Format::Q8_0),
        };
        let mut p = Profile {
            linear_prefill: true,
            host_gflops: 1.,
            ..profile()
        };
        let op = Node::new(NodeId(0), "BlockQuantizedMatMul", vec![], vec![]);
        assert!(p.select(&op, &region));
        let nz = |n| std::num::NonZeroUsize::new(n).unwrap();
        p.exact_prefill = ExactPrefill::new(&[nz(128), nz(83)]);
        assert!(p.validate().is_err());
        p.min_rows = nz(2);
        p.validate().unwrap();
        // A 260-column output is dense at 128 rows but not at 83.
        assert!(p.shapes(&region).is_none());
        let baseline = p.savings_us(&op, &region);
        p.exact_prefill = ExactPrefill::new(&[nz(128), nz(84)]);
        assert!(p.shapes(&region).is_some());
        assert!(p.savings_us(&op, &region) > baseline);
        p.tile_rows = std::num::NonZeroUsize::new(127).unwrap();
        assert!(p.validate().is_err());
        assert!(!p.select(&op, &region));
    }

    #[test]
    #[ignore = "requires Apple Neural Engine and IOSurface access"]
    fn shared_linear_publishes_only_valid_rows() -> Result<()> {
        let exact = ExactPrefill::new(
            &[433, 379, 307, 84].map(|n| std::num::NonZeroUsize::new(n).unwrap()),
        );
        check_linear_bank::<64, 32>(Format::Q8_0, 433, exact)?;
        check_linear_rows::<64, 32>(Format::Q4_0, 128)?;
        check_linear_rows::<64, 32>(Format::Q8_0, 224)?;
        check_linear_rows::<64, 32>(Format::Q8_0, 320)?;
        check_linear_rows::<64, 17>(Format::Q4_0, 256)?;
        check_linear_rows::<8192, 260>(Format::Q8_0, 192)
    }

    fn check_linear_rows<const K: usize, const N: usize>(
        format: Format,
        tile: usize,
    ) -> Result<()> {
        check_linear_bank::<K, N>(format, tile, None)
    }

    fn check_linear_bank<const K: usize, const N: usize>(
        format: Format,
        tile: usize,
        exact_prefill: Option<ExactPrefill>,
    ) -> Result<()> {
        // Select N consecutive values from the second half of each input row.
        let (block, size) = format.block();
        let stride = K / block * size;
        let mut bytes = vec![if format == Format::Q4_0 { 0x88 } else { 0 }; N * stride];
        for (i, row) in bytes.chunks_exact_mut(stride).enumerate() {
            let col = K / 2 + i;
            let start = col / block * size;
            let selected = &mut row[start..start + size];
            selected[..2].copy_from_slice(&f16::ONE.to_le_bytes());
            if format == Format::Q4_0 {
                selected[2 + col % 16] += if col % 32 < 16 { 1 } else { 16 };
            } else {
                selected[2 + col % 32] = 1;
            }
        }
        // Reverse the weight rows so stale output from another bank is observable.
        let reverse: Vec<_> = bytes
            .chunks_exact(stride)
            .rev()
            .flatten()
            .copied()
            .collect();
        let banks = [
            nxrt_ir::TensorBytes::from(bytes),
            nxrt_ir::TensorBytes::from(reverse),
        ];
        for blockwise in [false, true] {
            if blockwise && format != Format::Q4_0 {
                continue;
            }
            let surfaces = Arc::default();
            let programs = banks.each_ref().map(|bank| {
                Arc::new(SharedProgram {
                    exact_prefill,
                    banks: Arc::new([bank.clone()]),
                    surfaces: Some(Arc::clone(&surfaces)),
                    compiled: Arc::default(),
                    programs: Default::default(),
                    pairing: None,
                    tile,
                    blockwise,
                    decode: false,
                })
            });
            let counters = Arc::<Counters>::default();
            let lengths = if exact_prefill.is_some() {
                [433, 379, 307, 84, 84, 307, 379, 433]
            } else {
                [tile + 1, 32, 65, 144, 247, 471, 671, 672]
            };
            for (index, rows) in lengths.into_iter().enumerate() {
                let bank = &banks[index % 2];
                let shared = &programs[index % 2];
                let mut kernel = Projection {
                    layouts: Default::default(),
                    boundary: Boundary::Plain,
                    post: None,
                    region: Region {
                        rows,
                        k: K,
                        n: N,
                        op: Operation::Linear(format),
                    },
                    shared: shared.clone(),
                    immutable: false,
                    counters: counters.clone(),
                };
                let data: Vec<_> = (0..rows * K)
                    .map(|i| ((i + rows) % 127) as f32 / 16. - 4.)
                    .collect();
                let shape = [rows, K];
                let x = TensorView::new(
                    ep::DevicePtr(data.as_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &[K as i64, 1],
                    DeviceId::cpu(),
                );
                let weight_shape = [N, K / block, size];
                let weight_strides = [stride as i64, size as i64, 1];
                let w = TensorView::new(
                    ep::DevicePtr(bank.as_ptr().cast()),
                    DataType::Uint8,
                    &weight_shape,
                    &weight_strides,
                    DeviceId::cpu(),
                );
                let mut out = vec![f32::NAN; rows * N + 2];
                let shape_y = [rows, N];
                let mut y = || {
                    TensorMut::new(
                        ep::DevicePtrMut(out.as_mut_ptr().cast()),
                        DataType::Float32,
                        &shape_y,
                        &[N as i64, 1],
                        DeviceId::cpu(),
                    )
                    .with_byte_offset(4)
                };
                kernel.set_constant_inputs(&[false, false]);
                assert!(kernel.execute(&[x, w], &mut [y()]).is_err());
                kernel.set_constant_inputs(&[false, true]);
                kernel.execute(&[x, w], &mut [y()])?;
                assert!(out[0].is_nan() && out[rows * N + 1].is_nan());
                for (x, y) in data.chunks_exact(K).zip(out[1..].chunks_exact(N)) {
                    let expected = &x[K / 2..K / 2 + N];
                    if index % 2 == 0 {
                        assert_eq!(expected, y);
                    } else {
                        assert!(expected.iter().rev().eq(y));
                    }
                }
            }
            let rows = lengths.iter().sum();
            let launches = lengths.iter().map(|n| n.div_ceil(tile)).sum();
            assert_eq!(counters.snapshot(), (2, launches, rows));
            let padded: usize = lengths
                .iter()
                .map(|&n| executed_rows(n, tile, false) - n)
                .sum();
            assert_eq!(
                counters.padding_rows(),
                if exact_prefill.is_some() { 0 } else { padded }
            );
            assert_eq!(counters.staged_bytes(), rows * (K + N) * 4);
            let (allocated, reused) = counters.surface_bytes();
            assert!(allocated > 0);
            assert_eq!(allocated, reused);
            let other = programs[1].programs.lock(false)?;
            let other = &other.value.as_ref().unwrap()[0];
            assert_ne!(other.input.base_address(), other.outputs[0].base_address());
            let shared = &programs[0];
            let guard = shared.programs.lock(false)?;
            let programs = guard.value.as_ref().unwrap();
            for procedure in programs {
                assert_eq!(procedure.input.base_address(), other.input.base_address());
                assert_eq!(
                    procedure.outputs[0].base_address(),
                    other.outputs[0].base_address()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn placement_prices_the_whole_projection_schedule() {
        assert_eq!(
            procedure_widths(128, true).collect::<Vec<_>>(),
            [128, 96, 64, 32, 1]
        );
        assert_eq!(
            procedure_widths(192, false).collect::<Vec<_>>(),
            [192, 160, 128, 64]
        );
        assert_eq!(executed_rows(336, 192, false), 352);
        let plan = |rows, tile, decode| {
            procedure_widths(tile, decode)
                .zip(tiles::schedule(rows, tile, decode).0)
                .flat_map(|(w, n)| std::iter::repeat_n(w, n))
                .collect::<Vec<_>>()
        };
        assert_eq!(plan(247, 224, false), [192, 64]);
        assert_eq!(plan(672, 320, false), [288, 288, 96]);
        assert_eq!(plan(1536, 416, false), [384; 4]);
        assert_eq!(executed_rows(471, 224, false), 480);
        assert_eq!(plan(225, 224, true), [224, 1]);
        assert_eq!(plan(384, 224, false), [192, 192]);
        assert_eq!(
            procedure_widths(160, true).collect::<Vec<_>>(),
            [160, 128, 96, 64, 1]
        );
        assert_eq!(
            procedure_widths(256, false).collect::<Vec<_>>(),
            [256, 192, 128, 64]
        );
        for tile in [
            1, 17, 32, 33, 84, 96, 127, 128, 129, 160, 192, 256, 257, 384, 1024,
        ] {
            for decode in [true, false] {
                let widths = procedure_widths(tile, decode).collect::<Vec<_>>();
                assert!(
                    widths.len() <= 4 + usize::from(decode)
                        && widths.windows(2).all(|w| w[0] > w[1])
                );
                assert!(widths[1..].iter().all(|&w| w == 1 || w.is_multiple_of(32)));
            }
        }
        assert_eq!(executed_rows(129, 128, true), 129);
        assert_eq!(executed_rows(129, 128, false), 160);
        assert_eq!(executed_rows(182, 128, false), 192);
    }

    pub(super) fn profile() -> Profile {
        Profile {
            tile_rows: std::num::NonZeroUsize::new(128).unwrap(),
            exact_prefill: None,
            min_rows: std::num::NonZeroUsize::MIN,
            host_gflops: 500.,
            host_multi_gflops: 1000.,
            host_gemv_gflops: 60.,
            linear_prefill: false,
            ane_gemv_gflops: 250.,
            ane_gflops: 5000.,
            dispatch_us: 160.,
            staging_gb_s: 20.,
            max_program_bytes: 64 << 20,
        }
    }

    #[test]
    #[ignore = "constructing the mixed provider probes the Neural Engine"]
    fn residual_state_inventory_uses_the_registered_host_projection() {
        let host = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
        let provider = MixedPrecisionProvider::new(host, profile()).unwrap();
        let (mut op, _) = fixture();
        op.op_type = residual::OP.into();
        op.extend_inputs([Some(ValueId(5))]);
        assert!(provider.create_node_run_state(&op, 1).unwrap().is_none());
    }

    #[test]
    fn crossover_accounts_for_dispatch_staging_and_weight_storage() {
        let (op, mut shapes) = fixture();
        let p = profile();
        let long = Region::parse(&op, &shapes).unwrap();
        assert!(p.select(&op, &long));
        assert!(
            !Profile {
                min_rows: std::num::NonZeroUsize::new(129).unwrap(),
                ..p
            }
            .select(&op, &long)
        );
        shapes[0][1] = 1;
        assert!(!p.select(&op, &Region::parse(&op, &shapes).unwrap()));
        assert!(
            !Profile {
                staging_gb_s: 0.1,
                ..p
            }
            .select(&op, &long)
        );
        assert!(
            !Profile {
                max_program_bytes: 1024,
                ..p
            }
            .select(&op, &long)
        );
        assert!(
            Profile {
                ane_gflops: f64::NAN,
                ..p
            }
            .validate()
            .is_err()
        );
    }
}
