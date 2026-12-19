//! CUDA packed activation arithmetic (`q8_k`, `q8_0`) for GGUF projections.
//!
//! Activations are quantized once per row into ggml `block_q8_K` or
//! `block_q8_0` values held in caller-workspace planes, then each output
//! feature folds its exact integer block dots in K order. The arithmetic
//! matches the CPU EP's reference bit for bit; see
//! `docs/quantization/PACKED_ACTIVATION_ARITHMETIC.md`.

use cudarc::driver::{LaunchConfig, PushKernelArg, sys::CUdeviceptr};
use nxrt_ep_api::{EpError, Result};
use nxrt_ir::packed_arithmetic::ActivationArithmetic;

use super::block_quantized_matmul::BlockFormat;
use crate::error::driver_err;
use crate::runtime::CudaRuntime;

const MODULE: &str = "q8_projection_v5";
const SOURCE: &str = include_str!("q8_projection.cu");
const PLANE_ALIGN: usize = 256;
const WARPS_PER_CTA: u32 = 4;

/// Latch code for a q8 arithmetic violation (non-finite activation,
/// activation scale not representable in f16, or non-finite weight scale) in a
/// captured or sync-deferred projection; eager runs report the precise
/// violation synchronously.
pub const Q8_CAPTURE_ERROR_ARITHMETIC: u32 = 65_536;

/// Weight formats with a CUDA integer activation dot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Q8Format {
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    Q4_0,
    Q5_0,
}

impl Q8Format {
    /// The CUDA kernel for `arithmetic` over `format`, if implemented.
    pub(super) fn new(arithmetic: ActivationArithmetic, format: BlockFormat) -> Option<Self> {
        use nxrt_ir::dequantize_packed::Format;
        match (arithmetic, format) {
            (ActivationArithmetic::Q8K, BlockFormat::Onnx(Format::Q4K)) => Some(Self::Q4K),
            (ActivationArithmetic::Q8K, BlockFormat::Q5K | BlockFormat::Onnx(Format::Q5K)) => {
                Some(Self::Q5K)
            }
            (ActivationArithmetic::Q8K, BlockFormat::Q6K | BlockFormat::Onnx(Format::Q6K)) => {
                Some(Self::Q6K)
            }
            (ActivationArithmetic::Q8_0, BlockFormat::Q8_0 | BlockFormat::Onnx(Format::Q8_0)) => {
                Some(Self::Q8_0)
            }
            (ActivationArithmetic::Q8_0, BlockFormat::Onnx(Format::Q4_0)) => Some(Self::Q4_0),
            (ActivationArithmetic::Q8_0, BlockFormat::Onnx(Format::Q5_0)) => Some(Self::Q5_0),
            _ => None,
        }
    }

    fn arithmetic(self) -> ActivationArithmetic {
        match self {
            Self::Q4K | Self::Q5K | Self::Q6K => ActivationArithmetic::Q8K,
            Self::Q8_0 | Self::Q4_0 | Self::Q5_0 => ActivationArithmetic::Q8_0,
        }
    }

    /// Byte alignment the selected projection kernel's weight loads need at
    /// the packed origin: the Q4_K/Q5_K row kernel reads blocks with 16-byte
    /// vector loads; the tile kernel and every other format stage weights with
    /// 2-byte loads (every block size is even).
    fn weight_alignment(self, tiled: bool) -> usize {
        match self {
            Self::Q4K | Self::Q5K if !tiled => 16,
            _ => 2,
        }
    }

    /// Activation values per quantized block.
    fn block_values(self) -> usize {
        match self.arithmetic() {
            ActivationArithmetic::Q8K => 256,
            _ => 32,
        }
    }

    fn quantize_entry(self) -> &'static str {
        match self.arithmetic() {
            ActivationArithmetic::Q8K => "q8k_quantize_f32",
            _ => "q8_0_quantize_f32",
        }
    }

    fn project_entry(self) -> &'static str {
        match self {
            Self::Q4K => "q8k_project_q4_k",
            Self::Q5K => "q8k_project_q5_k",
            Self::Q6K => "q8k_project_q6_k",
            Self::Q8_0 => "q8_0_project_q8_0",
            Self::Q4_0 => "q8_0_project_q4_0",
            Self::Q5_0 => "q8_0_project_q5_0",
        }
    }

    /// Tiled multi-row entry with the same argument list as
    /// [`Self::project_entry`].
    fn gemm_entry(self) -> &'static str {
        match self {
            Self::Q4K => "q8k_gemm_q4_k",
            Self::Q5K => "q8k_gemm_q5_k",
            Self::Q6K => "q8k_gemm_q6_k",
            Self::Q8_0 => "q8_0_gemm_q8_0",
            Self::Q4_0 => "q8_0_gemm_q4_0",
            Self::Q5_0 => "q8_0_gemm_q5_0",
        }
    }

    /// Tensor-core (sm_80+) tiled entry with the same argument list as
    /// [`Self::gemm_entry`].
    fn mma_entry(self) -> &'static str {
        match self {
            Self::Q4K => "q8k_mma_q4_k",
            Self::Q5K => "q8k_mma_q5_k",
            Self::Q6K => "q8k_mma_q6_k",
            Self::Q8_0 => "q8_0_mma_q8_0",
            Self::Q4_0 => "q8_0_mma_q4_0",
            Self::Q5_0 => "q8_0_mma_q5_0",
        }
    }

    /// Pipelined tensor-core entry (`q8g_k` / `q8g_0` in `q8_projection.cu`)
    /// with the same argument list as [`Self::mma_entry`], for `mi` 16-row
    /// fragments per warp (a CTA covers `32 * mi` rows).
    fn pipelined_entry(self, mi: usize) -> Option<&'static str> {
        Some(match (self, mi) {
            (Self::Q4K, 4) => "q8g_q4_k_m4",
            (Self::Q5K, 4) => "q8g_q5_k_m4",
            (Self::Q6K, 4) => "q8g_q6_k_m4",
            (Self::Q8_0, 4) => "q8g_q8_0_m4",
            (Self::Q4_0, 4) => "q8g_q4_0_m4",
            (Self::Q5_0, 4) => "q8g_q5_0_m4",
            (Self::Q4K, 2) => "q8g_q4_k_m2",
            (Self::Q5K, 2) => "q8g_q5_k_m2",
            (Self::Q6K, 2) => "q8g_q6_k_m2",
            (Self::Q8_0, 2) => "q8g_q8_0_m2",
            (Self::Q4_0, 2) => "q8g_q4_0_m2",
            (Self::Q5_0, 2) => "q8g_q5_0_m2",
            _ => return None,
        })
    }

    /// Byte alignment the pipelined tiles' weight loads need: Q6_K
    /// super-blocks (210 bytes) are read with 2-byte loads, q8_0-family block
    /// pairs with 4-byte loads.
    fn pipelined_alignment(self) -> usize {
        match self {
            Self::Q6K => 2,
            Self::Q8_0 | Self::Q4_0 | Self::Q5_0 => 4,
            Self::Q4K | Self::Q5K => 16,
        }
    }

    /// Whether the pipelined tiles can read every weight row of a bank with
    /// `blocks` blocks per row: q8_0-family tiles fetch whole block pairs.
    fn pipelined_admits_blocks(self, blocks: usize) -> bool {
        self.arithmetic() == ActivationArithmetic::Q8K || blocks.is_multiple_of(2)
    }

    /// Block-task row entry (`q8t_project_*`) with the argument list of
    /// [`Self::project_entry`]; it needs a 4-byte aligned bank. Q8_0 keeps the
    /// warp-per-feature kernel, which already streams its 34-byte blocks at
    /// full bandwidth.
    fn task_entry(self) -> Option<&'static str> {
        match self {
            Self::Q4_0 => Some("q8t_project_q4_0"),
            Self::Q5_0 => Some("q8t_project_q5_0"),
            _ => None,
        }
    }

    /// Expert-grouped tensor-core entry; every format shares one argument
    /// list (`bsums` is unused by the q8_0 family).
    fn grouped_entry(self) -> &'static str {
        match self {
            Self::Q4K => "q8k_grouped_q4_k",
            Self::Q5K => "q8k_grouped_q5_k",
            Self::Q6K => "q8k_grouped_q6_k",
            Self::Q8_0 => "q8_0_grouped_q8_0",
            Self::Q4_0 => "q8_0_grouped_q4_0",
            Self::Q5_0 => "q8_0_grouped_q5_0",
        }
    }

    /// Pipelined expert-grouped entry with the argument list of
    /// [`Self::grouped_entry`] and 64-route tiles; it needs a bank aligned to
    /// [`Self::pipelined_alignment`].
    fn pipelined_grouped_entry(self) -> Option<&'static str> {
        match self {
            Self::Q4K => Some("q8g_grouped_q4_k"),
            Self::Q5K => Some("q8g_grouped_q5_k"),
            Self::Q6K => Some("q8g_grouped_q6_k"),
            Self::Q8_0 | Self::Q4_0 | Self::Q5_0 => None,
        }
    }

    /// Expert-indexed row entry for int32 or int64 group indices.
    fn routed_entry(self, indices_i64: bool) -> &'static str {
        match (self, indices_i64) {
            (Self::Q4K, false) => "q8k_routed_q4_k_i32",
            (Self::Q5K, false) => "q8k_routed_q5_k_i32",
            (Self::Q6K, false) => "q8k_routed_q6_k_i32",
            (Self::Q8_0, false) => "q8_0_routed_q8_0_i32",
            (Self::Q4_0, false) => "q8_0_routed_q4_0_i32",
            (Self::Q5_0, false) => "q8_0_routed_q5_0_i32",
            (Self::Q4K, true) => "q8k_routed_q4_k_i64",
            (Self::Q5K, true) => "q8k_routed_q5_k_i64",
            (Self::Q6K, true) => "q8k_routed_q6_k_i64",
            (Self::Q8_0, true) => "q8_0_routed_q8_0_i64",
            (Self::Q4_0, true) => "q8_0_routed_q4_0_i64",
            (Self::Q5_0, true) => "q8_0_routed_q5_0_i64",
        }
    }
}

/// Rows at which the shared-memory tile kernel (each weight byte read once per
/// `GEMM_TILE_ROWS` rows) replaces the warp-per-output row kernel (each weight
/// byte read once per row).
const GEMM_MIN_ROWS: usize = 8;
/// Rows and columns per tile CTA (`Q8_TM`, `Q8_TN` in `q8_projection.cu`).
const GEMM_TILE_ROWS: usize = 64;
const GEMM_TILE_COLS: usize = 32;
const GEMM_THREADS: u32 = 128;
/// Output columns per tensor-core CTA (`Q8M_TN`); its rows equal
/// `GEMM_TILE_ROWS` (`Q8M_TM`) and it also runs `GEMM_THREADS` threads.
const MMA_TILE_COLS: usize = 64;
/// Pipelined tensor-core tiles (`Q8G_*` in `q8_projection.cu`): columns per
/// CTA, threads, and the shared-memory row pitch of one 128-value K step.
const PIPELINED_TILE_COLS: usize = 128;
const PIPELINED_THREADS: u32 = 256;
const PIPELINED_PITCH: usize = 144;
/// Block-task row kernels (`Q8T_ROWS` in `q8_projection.cu`): output features
/// per CTA, threads, and the shared-memory budget for their per-block results.
const TASK_ROWS: usize = 16;
const TASK_THREADS: u32 = 256;
const TASK_SHARED_BYTES: usize = 48 << 10;
const MAX_GRID_Y: usize = 65_535;

#[cfg(test)]
thread_local! {
    /// Test override of the tile choice: 0 selects the legacy tensor-core
    /// tiles, 2 or 4 the pipelined tiles with that many fragments per warp.
    static FORCE_TILE_MI: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// The projection entry `launch` last ran on this thread.
    static LAST_ENTRY: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Fragments per warp (`MI`) of the pipelined tiles for this projection, or
/// `None` for the legacy tiles. Tall tiles (128 rows) halve the weight decode
/// per output, so they are used whenever they still give every SM two CTAs.
fn pipelined_mi(runtime: &CudaRuntime, p: &Q8Projection) -> Option<usize> {
    if p.format.pipelined_entry(4).is_none()
        || !p
            .packed
            .is_multiple_of(p.format.pipelined_alignment() as u64)
        || !p
            .format
            .pipelined_admits_blocks(p.k.div_ceil(p.format.block_values()))
    {
        return None;
    }
    #[cfg(test)]
    if let Some(forced) = FORCE_TILE_MI.with(std::cell::Cell::get) {
        return (forced != 0).then_some(forced);
    }
    let sms = runtime.capabilities().multiprocessor_count() as usize;
    let tall = p.rows.div_ceil(128) * p.n.div_ceil(PIPELINED_TILE_COLS);
    Some(if tall >= 2 * sms { 4 } else { 2 })
}

/// Whether CUDA's `BlockQuantizedMatMul` implements `arithmetic` for the GGUF
/// projection format `name`. This is CUDA's predicate for the shared
/// `NXRT_PACKED_ACTIVATION_ARITHMETIC` policy.
pub(crate) fn implements(arithmetic: ActivationArithmetic, name: &str) -> bool {
    arithmetic == ActivationArithmetic::Float32
        || BlockFormat::parse_projection(name)
            .ok()
            .and_then(|format| Q8Format::new(arithmetic, format))
            .is_some()
}

/// Byte offsets of the activation planes inside one caller workspace. The
/// first plane holds the eager status word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Q8Layout {
    pub status: usize,
    pub codes: usize,
    pub scales: usize,
    /// Per-16-code sums; q8_k only (zero bytes for q8_0).
    pub bsums: usize,
    pub total: usize,
}

fn align(value: usize) -> Option<usize> {
    value.checked_next_multiple_of(PLANE_ALIGN)
}

impl Q8Layout {
    /// Workspace layout for `rows` activation rows of depth `k`.
    pub(super) fn new(format: Q8Format, rows: usize, k: usize) -> Result<Self> {
        let overflow = || {
            EpError::KernelFailed(format!(
                "BlockQuantizedMatMul {} activation workspace for rows={rows}, K={k} overflows usize; reduce the batch or projection depth",
                format.arithmetic().name()
            ))
        };
        let values = format.block_values();
        let blocks = rows.checked_mul(k.div_ceil(values)).ok_or_else(overflow)?;
        let sums_per_block = if format.arithmetic() == ActivationArithmetic::Q8K {
            32
        } else {
            0
        };
        let codes = PLANE_ALIGN;
        let scales = blocks
            .checked_mul(values)
            .and_then(|bytes| codes.checked_add(bytes))
            .and_then(align)
            .ok_or_else(overflow)?;
        let bsums = blocks
            .checked_mul(4)
            .and_then(|bytes| scales.checked_add(bytes))
            .and_then(align)
            .ok_or_else(overflow)?;
        let total = blocks
            .checked_mul(sums_per_block)
            .and_then(|bytes| bsums.checked_add(bytes))
            .and_then(align)
            .ok_or_else(overflow)?;
        Ok(Self {
            status: 0,
            codes,
            scales,
            bsums,
            total,
        })
    }
}

/// Device pointers and geometry for one integer-activation projection.
pub(super) struct Q8Projection {
    pub format: Q8Format,
    pub activation: CUdeviceptr,
    pub packed: CUdeviceptr,
    pub bias: CUdeviceptr,
    pub output: CUdeviceptr,
    pub workspace: CUdeviceptr,
    pub layout: Q8Layout,
    /// Word receiving violation codes.
    pub status: CUdeviceptr,
    /// Nonzero: OR this single bit instead of the precise violation code.
    pub status_override: u32,
    pub rows: usize,
    pub k: usize,
    pub n: usize,
    /// The device runs int8 `mma.sync` (sm_80+); multi-row projections then
    /// use the tensor-core tiles.
    pub tensor_cores: bool,
}

/// Decode an eager status word into an actionable error.
pub(super) fn status_error(format: Q8Format, rows: usize, k: usize, status: u32) -> Option<String> {
    if status == 0 {
        return None;
    }
    let mut causes = Vec::new();
    if status & 1 != 0 {
        causes.push("the activation contains non-finite values");
    }
    if status & 2 != 0 {
        causes.push("an activation block scale cannot be stored as a finite nonzero f16");
    }
    if status & 4 != 0 {
        causes.push("a weight block has a non-finite scale");
    }
    Some(format!(
        "activation_arithmetic='{}' projection (M={rows}, K={k}, format {format:?}): {}; select activation_arithmetic='float32' with block_layout_version=1",
        format.arithmetic().name(),
        causes.join(" and ")
    ))
}

fn as_i32(name: &str, value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| {
        EpError::KernelFailed(format!(
            "BlockQuantizedMatMul integer activation {name}={value} exceeds the kernel's 32-bit index range; split the projection"
        ))
    })
}

/// Device addresses of the quantized activation planes.
struct Q8Planes {
    codes: CUdeviceptr,
    scales: CUdeviceptr,
    bsums: CUdeviceptr,
}

/// Quantize `rows` activation rows of depth `k` into the workspace planes.
#[allow(clippy::too_many_arguments)]
fn launch_quantize(
    runtime: &CudaRuntime,
    format: Q8Format,
    activation: CUdeviceptr,
    workspace: CUdeviceptr,
    layout: &Q8Layout,
    status: CUdeviceptr,
    status_override: u32,
    rows: usize,
    k: usize,
) -> Result<Q8Planes> {
    let blocks = k.div_ceil(format.block_values());
    let (k_i32, blocks_i32) = (as_i32("K", k)?, as_i32("blocks", blocks)?);
    let rows = rows as u64;
    let planes = Q8Planes {
        codes: workspace + layout.codes as u64,
        scales: workspace + layout.scales as u64,
        bsums: workspace + layout.bsums as u64,
    };
    let quantize = runtime.nvrtc_function(MODULE, SOURCE, format.quantize_entry())?;
    let warps = rows.checked_mul(blocks as u64).ok_or_else(|| {
        EpError::KernelFailed("integer activation block count overflows u64".into())
    })?;
    let threads = 256u32;
    let grid = u32::try_from(warps.div_ceil(u64::from(threads / 32))).map_err(|_| {
        EpError::KernelFailed(format!(
            "integer activation quantization needs {warps} warps, beyond one CUDA grid; split the batch"
        ))
    })?;
    let mut builder = runtime.stream().launch_builder(&quantize);
    builder
        .arg(&activation)
        .arg(&planes.codes)
        .arg(&planes.scales);
    if format.arithmetic() == ActivationArithmetic::Q8K {
        builder.arg(&planes.bsums);
    }
    builder
        .arg(&status)
        .arg(&status_override)
        .arg(&rows)
        .arg(&k_i32)
        .arg(&blocks_i32);
    // SAFETY: the activation covers rows*K floats and the workspace layout
    // covers every plane for rows*blocks blocks.
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (grid.max(1), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map_err(|error| driver_err(&format!("launch {}", format.quantize_entry()), error))?;
    Ok(planes)
}

/// Device pointers and geometry for one expert-indexed projection
/// `y[r, :] = W[indices[r]] @ x[r / selections, :]` with integer activations.
pub(super) struct Q8RoutedProjection {
    pub format: Q8Format,
    pub activation: CUdeviceptr,
    pub packed: CUdeviceptr,
    pub indices: CUdeviceptr,
    pub indices_i64: bool,
    pub output: CUdeviceptr,
    pub workspace: CUdeviceptr,
    /// Planes for `rows` activation rows.
    pub layout: Q8Layout,
    /// Arithmetic violations, as in [`Q8Projection`].
    pub status: CUdeviceptr,
    pub status_override: u32,
    /// Receives `route_bit` for an out-of-range expert id.
    pub route_status: CUdeviceptr,
    pub route_bit: u32,
    pub rows: usize,
    pub routes: usize,
    pub groups: usize,
    pub selections: usize,
    pub k: usize,
    pub n: usize,
    /// Expert-bucketing tables at this device address select the grouped
    /// tensor-core tiles (see [`Q8Grouping`]); `None` runs the per-route rows.
    pub grouping: Option<(CUdeviceptr, Q8Grouping)>,
}

/// Fewest routes that use expert-grouped tiles. Below it (decode-sized
/// batches) the warp-per-output route kernel already reads each selected
/// expert row once, and tile staging would dominate.
const GROUPED_MIN_ROUTES: usize = 64;
const ROUTE_THREADS: u32 = 256;
const ROUTE_MAX_GRID: u64 = 4096;

/// Byte offsets of the device tables that bucket routes by expert for the
/// grouped tensor-core tiles: per-expert counts (reused as the scatter
/// cursor), exclusive route and tile offsets, and the expert-sorted routes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Q8Grouping {
    counts: usize,
    route_offsets: usize,
    tile_offsets: usize,
    sorted: usize,
    pub total: usize,
}

impl Q8Grouping {
    /// The grouping tables when a routed projection of `routes` routes over
    /// `groups` experts runs as expert-grouped tensor-core tiles: int8 MMA is
    /// available, the batch is large enough that each expert's weights are
    /// better read once per tile than once per route, and the worst-case tile
    /// count (`ceil(routes / 64)` plus one partial tile per expert) fits the
    /// grid and the kernel's 32-bit route ids.
    pub(super) fn plan(tensor_cores: bool, routes: usize, groups: usize) -> Option<Self> {
        let tiles = routes
            .div_ceil(GEMM_TILE_ROWS)
            .checked_add(groups.min(routes))?;
        if !tensor_cores
            || routes < GROUPED_MIN_ROUTES.max(groups)
            || tiles > MAX_GRID_Y
            || i32::try_from(routes).is_err()
            || i32::try_from(groups.checked_add(1)?).is_err()
        {
            return None;
        }
        let table = |entries: usize| align(entries.checked_mul(4)?);
        let counts = 0;
        let route_offsets = counts + table(groups)?;
        let tile_offsets = route_offsets + table(groups + 1)?;
        let sorted = tile_offsets + table(groups + 1)?;
        let total = sorted.checked_add(table(routes)?)?;
        Some(Self {
            counts,
            route_offsets,
            tile_offsets,
            sorted,
            total,
        })
    }
}

/// Quantize the activation rows once, then project every route through its
/// expert with the row kernels' arithmetic, either per route or as
/// expert-grouped tensor-core tiles.
pub(super) fn launch_routed(runtime: &CudaRuntime, p: &Q8RoutedProjection) -> Result<()> {
    if p.routes == 0 || p.n == 0 {
        return Ok(());
    }
    let f32_align = std::mem::align_of::<f32>();
    let index_align = if p.indices_i64 { 8 } else { 4 };
    let misaligned = [
        (
            "packed_B",
            p.packed,
            p.format.weight_alignment(p.grouping.is_some()),
        ),
        ("A", p.activation, f32_align),
        ("group_indices", p.indices, index_align),
        ("Y", p.output, f32_align),
    ]
    .into_iter()
    .find(|&(_, pointer, alignment)| pointer % alignment as u64 != 0);
    if let Some((name, pointer, alignment)) = misaligned {
        return Err(EpError::KernelFailed(format!(
            "PackedGroupedMatMul integer activation_arithmetic {:?} needs {name} to start on a {alignment}-byte boundary, but its device origin 0x{pointer:x} does not; materialize {name} into its own allocation",
            p.format
        )));
    }
    let planes = launch_quantize(
        runtime,
        p.format,
        p.activation,
        p.workspace,
        &p.layout,
        p.status,
        p.status_override,
        p.rows,
        p.k,
    )?;
    let blocks = p.k.div_ceil(p.format.block_values());
    if let Some((base, grouping)) = p.grouping {
        return launch_grouped(runtime, p, &planes, blocks, base, grouping);
    }
    let entry = p.format.routed_entry(p.indices_i64);
    let project = runtime.nvrtc_function(MODULE, SOURCE, entry)?;
    let grid_x = u32::try_from(p.n.div_ceil(WARPS_PER_CTA as usize)).map_err(|_| {
        EpError::KernelFailed(format!(
            "integer activation routed projection N={} exceeds CUDA gridDim.x; split the projection",
            p.n
        ))
    })?;
    let grid_y = u32::try_from(p.routes.min(MAX_GRID_Y)).expect("clamped grid_y fits u32");
    let (routes, groups, selections) =
        (p.routes as u64, p.groups as u64, p.selections.max(1) as u64);
    let (n, blocks_i32) = (as_i32("N", p.n)?, as_i32("blocks", blocks)?);
    let mut builder = runtime.stream().launch_builder(&project);
    builder
        .arg(&p.packed)
        .arg(&planes.codes)
        .arg(&planes.scales)
        .arg(&planes.bsums)
        .arg(&p.indices)
        .arg(&p.output)
        .arg(&p.status)
        .arg(&p.status_override)
        .arg(&p.route_status)
        .arg(&p.route_bit)
        .arg(&routes)
        .arg(&groups)
        .arg(&selections)
        .arg(&n)
        .arg(&blocks_i32);
    // SAFETY: the bank holds `groups` experts of N weight rows, indices and
    // output cover every route, and the scalar ABI matches the routed entries.
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (WARPS_PER_CTA * 32, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map_err(|error| driver_err(&format!("launch {entry}"), error))?;
    Ok(())
}

/// Bucket routes by expert on the device, then run one tensor-core tile per
/// (expert, up to 64 routes) grid row. Grid rows past the last expert tile
/// exit immediately.
fn launch_grouped(
    runtime: &CudaRuntime,
    p: &Q8RoutedProjection,
    planes: &Q8Planes,
    blocks: usize,
    base: CUdeviceptr,
    grouping: Q8Grouping,
) -> Result<()> {
    let at = |offset: usize| base + offset as u64;
    let (counts, route_offsets, tile_offsets, sorted) = (
        at(grouping.counts),
        at(grouping.route_offsets),
        at(grouping.tile_offsets),
        at(grouping.sorted),
    );
    let routes = p.routes as u64;
    let (groups, selections) = (
        as_i32("groups", p.groups)?,
        as_i32("selections", p.selections.max(1))?,
    );
    let (n, blocks_i32) = (as_i32("N", p.n)?, as_i32("blocks", blocks)?);
    let suffix = if p.indices_i64 { "i64" } else { "i32" };
    let route_grid = routes
        .div_ceil(u64::from(ROUTE_THREADS))
        .clamp(1, ROUTE_MAX_GRID) as u32;
    let route_config = LaunchConfig {
        grid_dim: (route_grid, 1, 1),
        block_dim: (ROUTE_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    runtime.bind()?;
    // SAFETY: the grouping tables lie inside the caller workspace, which stays
    // owned through completion (including graph replay); the stream orders the
    // clear before the histogram.
    unsafe {
        cudarc::driver::result::memset_d8_async(counts, 0, p.groups * 4, runtime.stream_ptr())
    }
    .map_err(|error| driver_err("clear grouped route counts", error))?;
    let histogram_entry = format!("q8_route_histogram_{suffix}");
    let histogram = runtime.nvrtc_function(MODULE, SOURCE, &histogram_entry)?;
    let mut builder = runtime.stream().launch_builder(&histogram);
    builder
        .arg(&p.indices)
        .arg(&routes)
        .arg(&groups)
        .arg(&counts)
        .arg(&p.output)
        .arg(&n)
        .arg(&p.route_status)
        .arg(&p.route_bit);
    // SAFETY: indices and output cover every route; counts covers `groups`.
    unsafe { builder.launch(route_config) }
        .map_err(|error| driver_err(&format!("launch {histogram_entry}"), error))?;
    let scan = runtime.nvrtc_function(MODULE, SOURCE, "q8_route_scan")?;
    let mut builder = runtime.stream().launch_builder(&scan);
    builder
        .arg(&counts)
        .arg(&route_offsets)
        .arg(&tile_offsets)
        .arg(&groups);
    // SAFETY: the offset tables cover `groups + 1` entries.
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map_err(|error| driver_err("launch q8_route_scan", error))?;
    let scatter_entry = format!("q8_route_scatter_{suffix}");
    let scatter = runtime.nvrtc_function(MODULE, SOURCE, &scatter_entry)?;
    let mut builder = runtime.stream().launch_builder(&scatter);
    builder
        .arg(&p.indices)
        .arg(&routes)
        .arg(&groups)
        .arg(&route_offsets)
        .arg(&counts)
        .arg(&sorted);
    // SAFETY: the sorted table covers every valid route.
    unsafe { builder.launch(route_config) }
        .map_err(|error| driver_err(&format!("launch {scatter_entry}"), error))?;

    let entry = p.format.grouped_entry();
    // Pipelined 64-route tiles when the bank is aligned for their weight
    // loads and the device grants their shared memory; otherwise the legacy
    // tensor-core tiles.
    let pipelined = p.format.pipelined_grouped_entry().filter(|_| {
        #[cfg(test)]
        if FORCE_TILE_MI.with(std::cell::Cell::get) == Some(0) {
            return false;
        }
        p.packed
            .is_multiple_of(p.format.pipelined_alignment() as u64)
    });
    let mut chosen = None;
    if let Some(entry) = pipelined {
        let function = runtime.nvrtc_function(MODULE, SOURCE, entry)?;
        let bytes = ((2 * GEMM_TILE_ROWS + PIPELINED_TILE_COLS) * PIPELINED_PITCH) as u32;
        if runtime
            .configure_dynamic_shared_memory(&function, bytes)
            .is_ok()
        {
            chosen = Some((entry, function, bytes));
        }
    }
    let (entry, project, tile_cols, threads, shared_mem_bytes) = match chosen {
        Some((entry, function, bytes)) => (
            entry,
            function,
            PIPELINED_TILE_COLS,
            PIPELINED_THREADS,
            bytes,
        ),
        None => (
            entry,
            runtime.nvrtc_function(MODULE, SOURCE, entry)?,
            MMA_TILE_COLS,
            GEMM_THREADS,
            0,
        ),
    };
    let grid_x = u32::try_from(p.n.div_ceil(tile_cols)).map_err(|_| {
        EpError::KernelFailed(format!(
            "integer activation grouped projection N={} exceeds CUDA gridDim.x; split the projection",
            p.n
        ))
    })?;
    let grid_y = (p.routes.div_ceil(GEMM_TILE_ROWS) + p.groups.min(p.routes)) as u32;
    let mut builder = runtime.stream().launch_builder(&project);
    builder
        .arg(&p.packed)
        .arg(&planes.codes)
        .arg(&planes.scales)
        .arg(&planes.bsums)
        .arg(&p.output)
        .arg(&p.status)
        .arg(&p.status_override)
        .arg(&sorted)
        .arg(&route_offsets)
        .arg(&tile_offsets)
        .arg(&groups)
        .arg(&selections)
        .arg(&n)
        .arg(&blocks_i32);
    // SAFETY: the bank holds `groups` experts of N weight rows; the bucketing
    // tables were produced above on this stream; `Q8Grouping::plan` bounded
    // the worst-case tile count by the grid limit.
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes,
        })
    }
    .map_err(|error| driver_err(&format!("launch {entry}"), error))?;
    #[cfg(test)]
    LAST_ENTRY.with(|last| last.set(Some(entry)));
    Ok(())
}

/// Quantize every activation row, then project. Both launches are
/// stream-ordered and capture-safe.
pub(super) fn launch(runtime: &CudaRuntime, p: &Q8Projection) -> Result<()> {
    if p.rows == 0 || p.n == 0 {
        return Ok(());
    }
    let tiled = p.rows >= GEMM_MIN_ROWS && p.rows.div_ceil(GEMM_TILE_ROWS) <= MAX_GRID_Y;
    let f32_align = std::mem::align_of::<f32>();
    let misaligned = [
        ("packed_B", p.packed, p.format.weight_alignment(tiled)),
        ("A", p.activation, f32_align),
        ("bias", p.bias, f32_align),
        ("Y", p.output, f32_align),
    ]
    .into_iter()
    .find(|&(_, pointer, alignment)| pointer % alignment as u64 != 0);
    if let Some((name, pointer, alignment)) = misaligned {
        return Err(EpError::KernelFailed(format!(
            "BlockQuantizedMatMul integer activation_arithmetic {:?} with M={} needs {name} to start on a {alignment}-byte boundary, but its device origin 0x{pointer:x} does not; materialize {name} into its own allocation",
            p.format, p.rows
        )));
    }
    let blocks = p.k.div_ceil(p.format.block_values());
    let (n, blocks_i32) = (as_i32("N", p.n)?, as_i32("blocks", blocks)?);
    let rows = p.rows as u64;
    let planes = launch_quantize(
        runtime,
        p.format,
        p.activation,
        p.workspace,
        &p.layout,
        p.status,
        p.status_override,
        p.rows,
        p.k,
    )?;
    let (codes, scales, bsums) = (planes.codes, planes.scales, planes.bsums);

    // A pipelined tile that does not fit the device's shared-memory budget
    // degrades to the shorter tile, then to the legacy tensor-core tiles.
    let mut chosen = None;
    if tiled && p.tensor_cores {
        let preferred = pipelined_mi(runtime, p);
        for mi in [preferred, preferred.filter(|&mi| mi > 2).map(|_| 2)]
            .into_iter()
            .flatten()
        {
            let entry = p
                .format
                .pipelined_entry(mi)
                .expect("pipelined_mi admits only formats with pipelined tiles");
            let function = runtime.nvrtc_function(MODULE, SOURCE, entry)?;
            let bytes = ((2 * 32 * mi + PIPELINED_TILE_COLS) * PIPELINED_PITCH) as u32;
            if runtime
                .configure_dynamic_shared_memory(&function, bytes)
                .is_ok()
            {
                chosen = Some((mi, entry, function, bytes));
                break;
            }
        }
    }
    let mut shared_mem_bytes = 0u32;
    let mut pipelined = None;
    // Single-row Q4_0/Q5_0 projections over a 4-byte aligned bank use the
    // block-task kernel when its per-CTA results fit shared memory.
    let task = (!tiled)
        .then(|| p.format.task_entry())
        .flatten()
        .filter(|_| p.packed.is_multiple_of(4) && blocks * TASK_ROWS * 4 <= TASK_SHARED_BYTES);
    let (entry, project) = match chosen {
        Some((mi, entry, function, bytes)) => {
            shared_mem_bytes = bytes;
            pipelined = Some(mi);
            (entry, function)
        }
        None if task.is_some() => {
            let entry = task.expect("checked task entry");
            shared_mem_bytes = (blocks * TASK_ROWS * 4) as u32;
            (entry, runtime.nvrtc_function(MODULE, SOURCE, entry)?)
        }
        None => {
            let entry = match (tiled, p.tensor_cores) {
                (true, true) => p.format.mma_entry(),
                (true, false) => p.format.gemm_entry(),
                (false, _) => p.format.project_entry(),
            };
            (entry, runtime.nvrtc_function(MODULE, SOURCE, entry)?)
        }
    };
    let (grid, block) = if let Some(mi) = pipelined {
        let tile_rows = 32 * mi;
        let grid_x = u32::try_from(p.n.div_ceil(PIPELINED_TILE_COLS)).map_err(|_| {
            EpError::KernelFailed(format!(
                "integer activation projection N={} exceeds CUDA gridDim.x; split the projection",
                p.n
            ))
        })?;
        let grid_y = u32::try_from(p.rows.div_ceil(tile_rows)).expect("checked grid_y fits u32");
        ((grid_x, grid_y, 1), PIPELINED_THREADS)
    } else if tiled {
        let tile_cols = if p.tensor_cores {
            MMA_TILE_COLS
        } else {
            GEMM_TILE_COLS
        };
        let grid_x = u32::try_from(p.n.div_ceil(tile_cols)).map_err(|_| {
            EpError::KernelFailed(format!(
                "integer activation projection N={} exceeds CUDA gridDim.x; split the projection",
                p.n
            ))
        })?;
        let grid_y =
            u32::try_from(p.rows.div_ceil(GEMM_TILE_ROWS)).expect("checked grid_y fits u32");
        ((grid_x, grid_y, 1), GEMM_THREADS)
    } else if task.is_some() {
        let grid_x = u32::try_from(p.n.div_ceil(TASK_ROWS)).map_err(|_| {
            EpError::KernelFailed(format!(
                "integer activation projection N={} exceeds CUDA gridDim.x; split the projection",
                p.n
            ))
        })?;
        let grid_y = u32::try_from(p.rows.min(MAX_GRID_Y)).expect("clamped grid_y fits u32");
        ((grid_x, grid_y, 1), TASK_THREADS)
    } else {
        let grid_x = u32::try_from(p.n.div_ceil(WARPS_PER_CTA as usize)).map_err(|_| {
            EpError::KernelFailed(format!(
                "integer activation projection N={} exceeds CUDA gridDim.x; split the projection",
                p.n
            ))
        })?;
        let grid_y = u32::try_from(p.rows.min(MAX_GRID_Y)).expect("clamped grid_y fits u32");
        ((grid_x, grid_y, 1), WARPS_PER_CTA * 32)
    };
    let mut builder = runtime.stream().launch_builder(&project);
    builder.arg(&p.packed).arg(&codes).arg(&scales);
    if p.format.arithmetic() == ActivationArithmetic::Q8K {
        builder.arg(&bsums).arg(&p.bias).arg(&p.output);
    } else {
        builder
            .arg(&p.bias)
            .arg(&p.output)
            .arg(&p.status)
            .arg(&p.status_override);
    }
    builder.arg(&rows).arg(&n).arg(&blocks_i32);
    // SAFETY: packed holds N rows of `blocks` weight blocks, the output covers
    // rows*N floats, and the scalar ABI matches the selected entry.
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: grid,
            block_dim: (block, 1, 1),
            shared_mem_bytes,
        })
    }
    .map_err(|error| driver_err(&format!("launch {entry}"), error))?;
    #[cfg(test)]
    LAST_ENTRY.with(|last| last.set(Some(entry)));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_implements_the_cpu_integer_arithmetic_formats() {
        for (format, q8_k, q8_0) in [
            ("gguf:q4_k", true, false),
            ("gguf:q5_k", true, false),
            ("gguf:q6_k", true, false),
            ("gguf:q8_0", false, true),
            ("gguf:q4_0", false, true),
            ("gguf:q5_0", false, true),
            ("gguf:q3_k", false, false),
            ("gguf:q4_1", false, false),
        ] {
            assert_eq!(
                implements(ActivationArithmetic::Q8K, format),
                q8_k,
                "{format}"
            );
            assert_eq!(
                implements(ActivationArithmetic::Q8_0, format),
                q8_0,
                "{format}"
            );
            assert!(
                implements(ActivationArithmetic::Float32, format),
                "{format}"
            );
        }
    }

    #[test]
    fn layout_planes_are_aligned_disjoint_and_sized() {
        let q8_k = Q8Layout::new(Q8Format::Q4K, 3, 2048 + 7).unwrap();
        let blocks = 3 * 9;
        assert_eq!(q8_k.codes % PLANE_ALIGN, 0);
        assert!(q8_k.scales >= q8_k.codes + blocks * 256);
        assert!(q8_k.bsums >= q8_k.scales + blocks * 4);
        assert!(q8_k.total >= q8_k.bsums + blocks * 32);
        assert_eq!(q8_k.total % PLANE_ALIGN, 0);

        let q8_0 = Q8Layout::new(Q8Format::Q5_0, 3, 1000).unwrap();
        let blocks = 3 * 32;
        assert!(q8_0.scales >= q8_0.codes + blocks * 32);
        assert!(q8_0.total >= q8_0.scales + blocks * 4);
        assert!(Q8Layout::new(Q8Format::Q4K, usize::MAX, 512).is_err());
    }

    #[test]
    fn eager_status_names_every_violation() {
        let error = status_error(Q8Format::Q8_0, 2, 64, 1 | 4).unwrap();
        assert!(
            error.contains("non-finite values")
                && error.contains("non-finite scale")
                && error.contains("float32"),
            "{error}"
        );
        assert!(status_error(Q8Format::Q4K, 1, 256, 0).is_none());
    }

    /// The tensor-core tiles, the dp4a tiles and the warp-per-output row
    /// kernel compute identical integer dots and fold them with identical f32
    /// expressions, so all three must agree bit for bit (partial row and
    /// column tiles, a partial final K block, and bias included).
    #[test]
    fn tensor_core_dp4a_and_row_kernels_agree_bitwise() {
        let Some((_provider, runtime)) = crate::test_support::maybe_native_runtime() else {
            eprintln!("skipping q8 kernel agreement test: CUDA runtime unavailable");
            return;
        };
        let tensor_cores = runtime.capabilities().arch_tier().has_tensor_cores();
        // K = 1080 leaves a partial final block in every format and, for the
        // q8_0 family, a half-filled final pipelined step (34 blocks).
        let (rows, k, n) = (70usize, 1080usize, 70usize);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let alloc = |bytes: &[u8]| {
            let ptr = runtime.alloc_raw(bytes.len().max(4)).unwrap();
            // SAFETY: the fresh allocation covers `bytes`.
            unsafe { runtime.htod(bytes, ptr).unwrap() };
            ptr
        };
        let activation: Vec<f32> = (0..rows * k)
            .map(|i| {
                if i % 97 == 0 {
                    0.0
                } else {
                    (next() % 20_001) as f32 / 4096.0 - 2.44
                }
            })
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.125 - 3.0).collect();
        let activation_ptr = alloc(
            &activation
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        );
        let bias_ptr = alloc(
            &bias
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        );
        for (format, block_bytes, scale_offsets) in [
            (Q8Format::Q4K, 144usize, &[0usize, 2][..]),
            (Q8Format::Q5K, 176, &[0, 2][..]),
            (Q8Format::Q6K, 210, &[208][..]),
            (Q8Format::Q8_0, 34, &[0][..]),
            (Q8Format::Q4_0, 18, &[0][..]),
            (Q8Format::Q5_0, 22, &[0][..]),
        ] {
            let blocks = k.div_ceil(format.block_values());
            let mut packed: Vec<u8> = (0..n * blocks * block_bytes)
                .map(|_| next() as u8)
                .collect();
            for block in packed.chunks_exact_mut(block_bytes) {
                for &offset in scale_offsets {
                    // Finite f16 scales in [2^-7, 2^2).
                    let bits = (((next() % 9) as u16 + 8) << 10) | (next() as u16 & 0x3ff);
                    block[offset..offset + 2].copy_from_slice(&bits.to_ne_bytes());
                }
            }
            let packed_ptr = alloc(&packed);
            // The same bank at a 2-byte offset exercises the tiles' unaligned
            // (scalar) weight decode.
            let mut shifted = vec![0u8; 2];
            shifted.extend_from_slice(&packed);
            let shifted_ptr = alloc(&shifted);
            let layout = Q8Layout::new(format, rows, k).unwrap();
            let workspace = runtime.alloc_raw(layout.total).unwrap();
            let run_with = |rows_run: usize,
                            first_row: usize,
                            tensor_cores: bool,
                            packed: CUdeviceptr|
             -> Vec<u8> {
                let output = runtime.alloc_raw(rows_run * n * 4).unwrap();
                // SAFETY: the workspace covers its four-byte status word.
                unsafe { runtime.htod(&[0; 4], workspace).unwrap() };
                launch(
                    &runtime,
                    &Q8Projection {
                        format,
                        activation: activation_ptr + (first_row * k * 4) as u64,
                        packed,
                        bias: bias_ptr,
                        output,
                        workspace,
                        layout: Q8Layout::new(format, rows_run, k).unwrap(),
                        status: workspace,
                        status_override: 0,
                        rows: rows_run,
                        k,
                        n,
                        tensor_cores,
                    },
                )
                .unwrap();
                let mut bytes = vec![0u8; rows_run * n * 4];
                let mut status = [0u8; 4];
                // SAFETY: both reads stay inside their live allocations.
                unsafe {
                    runtime.dtoh(&mut bytes, output).unwrap();
                    runtime.dtoh(&mut status, workspace).unwrap();
                    runtime.free_raw(output).unwrap();
                }
                assert_eq!(
                    u32::from_ne_bytes(status),
                    0,
                    "{format:?} reported a violation"
                );
                bytes
            };
            let run = |rows_run: usize, first_row: usize, tensor_cores: bool| {
                run_with(rows_run, first_row, tensor_cores, packed_ptr)
            };
            let dp4a_tiles = run(rows, 0, false);
            let rows_kernel: Vec<u8> = (0..rows).flat_map(|row| run(1, row, false)).collect();
            let row_entry = LAST_ENTRY.with(std::cell::Cell::get);
            assert_eq!(
                row_entry,
                Some(format.task_entry().unwrap_or(format.project_entry())),
                "{format:?} single-row entry"
            );
            // A 2-byte aligned bank keeps the warp-per-feature row kernel
            // (Q4_K/Q5_K row kernels need 16-byte banks and refuse it).
            if format.weight_alignment(false) <= 2 {
                let rows_unaligned: Vec<u8> = (0..rows)
                    .flat_map(|row| run_with(1, row, false, shifted_ptr + 2))
                    .collect();
                assert_eq!(
                    LAST_ENTRY.with(std::cell::Cell::get),
                    Some(format.project_entry()),
                    "{format:?} single-row entry over an unaligned bank"
                );
                assert!(
                    rows_unaligned == rows_kernel,
                    "{format:?}: row kernels over aligned and unaligned banks differ"
                );
            }
            assert!(
                dp4a_tiles == rows_kernel,
                "{format:?}: dp4a tiles differ from the row kernel"
            );
            if tensor_cores {
                let entry = || LAST_ENTRY.with(std::cell::Cell::get);
                for mi in [0usize, 2, 4] {
                    FORCE_TILE_MI.with(|forced| forced.set(Some(mi)));
                    let mma_tiles = run(rows, 0, true);
                    let aligned_entry = entry();
                    // Misaligned Q4_K/Q5_K and q8_0-family banks keep the
                    // legacy tiles; Q6_K's pipelined tiles read 2-byte aligned
                    // banks directly.
                    let unaligned = run_with(rows, 0, true, shifted_ptr + 2);
                    let unaligned_entry = entry();
                    FORCE_TILE_MI.with(|forced| forced.set(None));
                    let tiles = |aligned: bool| match mi {
                        0 => Some(format.mma_entry()),
                        _ if aligned || format == Q8Format::Q6K => format.pipelined_entry(mi),
                        _ => Some(format.mma_entry()),
                    };
                    assert_eq!(aligned_entry, tiles(true), "{format:?} mi={mi}");
                    assert_eq!(
                        unaligned_entry,
                        tiles(false),
                        "{format:?} mi={mi} unaligned"
                    );
                    assert!(
                        mma_tiles == rows_kernel,
                        "{format:?}: tensor-core tiles (mi={mi}) differ from the row kernel"
                    );
                    assert!(
                        unaligned == rows_kernel,
                        "{format:?}: tensor-core tiles (mi={mi}) over an unaligned bank differ from the row kernel"
                    );
                }
            }
            // SAFETY: the allocations are live and unused from here on.
            unsafe {
                runtime.free_raw(workspace).unwrap();
                runtime.free_raw(packed_ptr).unwrap();
                runtime.free_raw(shifted_ptr).unwrap();
            }
        }
        // SAFETY: both allocations are live and unused from here on.
        unsafe {
            runtime.free_raw(activation_ptr).unwrap();
            runtime.free_raw(bias_ptr).unwrap();
        }
    }

    /// The block-task row kernels against the warp-per-feature row kernel over
    /// 257 blocks (more than one CTA of tasks), 17 features (a partial final
    /// CTA, whose last block ends the bank on its 16-bit load), signed weight
    /// scales, and a non-finite weight scale reported with and without the
    /// capture override.
    #[test]
    fn task_row_kernels_match_row_kernels_and_report_weight_scales() {
        let Some((_provider, runtime)) = crate::test_support::maybe_native_runtime() else {
            eprintln!("skipping q8 task kernel test: CUDA runtime unavailable");
            return;
        };
        let (blocks, n) = (257usize, 17usize);
        let k = blocks * 32;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let alloc = |bytes: &[u8]| {
            let ptr = runtime.alloc_raw(bytes.len().max(4)).unwrap();
            // SAFETY: the fresh allocation covers `bytes`.
            unsafe { runtime.htod(bytes, ptr).unwrap() };
            ptr
        };
        let activation: Vec<u8> = (0..k)
            .flat_map(|_| ((next() % 20_001) as f32 / 4096.0 - 2.44).to_ne_bytes())
            .collect();
        let bias: Vec<u8> = (0..n)
            .flat_map(|i| (i as f32 * 0.25 - 2.0).to_ne_bytes())
            .collect();
        let activation_ptr = alloc(&activation);
        let bias_ptr = alloc(&bias);
        for (format, block_bytes) in [(Q8Format::Q4_0, 18usize), (Q8Format::Q5_0, 22)] {
            let mut packed: Vec<u8> = (0..n * blocks * block_bytes)
                .map(|_| next() as u8)
                .collect();
            for block in packed.chunks_exact_mut(block_bytes) {
                // Finite f16 scales of either sign with magnitude in [2^-7, 2^2).
                let sign = ((next() & 1) as u16) << 15;
                let bits = sign | (((next() % 9) as u16 + 8) << 10) | (next() as u16 & 0x3ff);
                block[..2].copy_from_slice(&bits.to_ne_bytes());
            }
            let layout = Q8Layout::new(format, 1, k).unwrap();
            let workspace = runtime.alloc_raw(layout.total).unwrap();
            let run = |packed: &[u8], shift: usize, status_override: u32| {
                let mut shifted = vec![0u8; shift];
                shifted.extend_from_slice(packed);
                let bank = alloc(&shifted);
                let output = runtime.alloc_raw(n * 4).unwrap();
                // SAFETY: the workspace covers its four-byte status word.
                unsafe { runtime.htod(&[0; 4], workspace).unwrap() };
                launch(
                    &runtime,
                    &Q8Projection {
                        format,
                        activation: activation_ptr,
                        packed: bank + shift as u64,
                        bias: bias_ptr,
                        output,
                        workspace,
                        layout,
                        status: workspace,
                        status_override,
                        rows: 1,
                        k,
                        n,
                        tensor_cores: false,
                    },
                )
                .unwrap();
                let entry = LAST_ENTRY.with(std::cell::Cell::get);
                let mut bytes = vec![0u8; n * 4];
                let mut status = [0u8; 4];
                // SAFETY: both reads stay inside their live allocations.
                unsafe {
                    runtime.dtoh(&mut bytes, output).unwrap();
                    runtime.dtoh(&mut status, workspace).unwrap();
                    runtime.free_raw(output).unwrap();
                    runtime.free_raw(bank).unwrap();
                }
                (bytes, u32::from_ne_bytes(status), entry)
            };
            let (task, task_status, task_entry) = run(&packed, 0, 0);
            let (rows, rows_status, rows_entry) = run(&packed, 2, 0);
            assert_eq!(task_entry, format.task_entry(), "{format:?} aligned entry");
            assert_eq!(
                rows_entry,
                Some(format.project_entry()),
                "{format:?} shifted entry"
            );
            assert_eq!(
                (task_status, rows_status),
                (0, 0),
                "{format:?} finite bank status"
            );
            assert!(task == rows, "{format:?}: task and row kernels differ");

            // +inf weight scale in feature 5, block 200.
            let offset = (5 * blocks + 200) * block_bytes;
            packed[offset..offset + 2].copy_from_slice(&0x7c00u16.to_ne_bytes());
            for status_override in [0, Q8_CAPTURE_ERROR_ARITHMETIC] {
                let (_, task_status, _) = run(&packed, 0, status_override);
                let (_, rows_status, _) = run(&packed, 2, status_override);
                let expected = if status_override == 0 {
                    4
                } else {
                    status_override
                };
                assert_eq!(
                    (task_status, rows_status),
                    (expected, expected),
                    "{format:?} non-finite weight scale status (override {status_override})"
                );
            }
            // SAFETY: the workspace is live and unused from here on.
            unsafe { runtime.free_raw(workspace).unwrap() };
        }
        // SAFETY: both allocations are live and unused from here on.
        unsafe {
            runtime.free_raw(activation_ptr).unwrap();
            runtime.free_raw(bias_ptr).unwrap();
        }
    }

    /// Pipelined expert-grouped tiles, legacy grouped tiles and the per-route
    /// row kernel agree bit for bit: skewed experts (one spans two tiles, one
    /// is empty), an odd super-block count, partial column tiles, and a
    /// 2-byte shifted bank that keeps the legacy tiles.
    #[test]
    fn pipelined_grouped_tiles_match_legacy_tiles_and_route_rows_bitwise() {
        let Some((_provider, runtime)) = crate::test_support::maybe_native_runtime() else {
            eprintln!("skipping grouped q8 tile test: CUDA runtime unavailable");
            return;
        };
        if !runtime.capabilities().arch_tier().has_tensor_cores() {
            eprintln!("skipping grouped q8 tile test: no int8 tensor cores");
            return;
        }
        let (rows, selections, groups, k, n) = (150usize, 2usize, 5usize, 768usize, 200usize);
        let routes = rows * selections;
        let mut state = 0xd1b5_4a32_d192_ed03u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let alloc = |bytes: &[u8]| {
            let ptr = runtime.alloc_raw(bytes.len().max(4)).unwrap();
            // SAFETY: the fresh allocation covers `bytes`.
            unsafe { runtime.htod(bytes, ptr).unwrap() };
            ptr
        };
        let activation: Vec<u8> = (0..rows * k)
            .flat_map(|_| ((next() % 20_001) as f32 / 4096.0 - 2.44).to_ne_bytes())
            .collect();
        let activation_ptr = alloc(&activation);
        let indices: Vec<u8> = (0..routes)
            .flat_map(|r| [0i32, 0, 1, 3, 0, 4, 1, 0][r % 8].to_ne_bytes())
            .collect();
        let indices_ptr = alloc(&indices);
        let grouping = Q8Grouping::plan(true, routes, groups).expect("grouped tiles");
        let tables = runtime.alloc_raw(grouping.total).unwrap();
        for (format, block_bytes, scale_offsets) in [
            (Q8Format::Q4K, 144usize, &[0usize, 2][..]),
            (Q8Format::Q5K, 176, &[0, 2][..]),
            (Q8Format::Q6K, 210, &[208][..]),
        ] {
            let mut packed: Vec<u8> = (0..groups * n * (k / 256) * block_bytes)
                .map(|_| next() as u8)
                .collect();
            for block in packed.chunks_exact_mut(block_bytes) {
                for &offset in scale_offsets {
                    let bits = (((next() % 9) as u16 + 8) << 10) | (next() as u16 & 0x3ff);
                    block[offset..offset + 2].copy_from_slice(&bits.to_ne_bytes());
                }
            }
            let mut shifted = vec![0u8; 2];
            shifted.extend_from_slice(&packed);
            let (packed_ptr, shifted_ptr) = (alloc(&packed), alloc(&shifted));
            let layout = Q8Layout::new(format, rows, k).unwrap();
            let workspace = runtime.alloc_raw(layout.total).unwrap();
            let run = |bank: CUdeviceptr, grouped: bool| {
                let output = alloc(&vec![0xffu8; routes * n * 4]);
                // SAFETY: the workspace covers its four-byte status word.
                unsafe { runtime.htod(&[0; 4], workspace).unwrap() };
                launch_routed(
                    &runtime,
                    &Q8RoutedProjection {
                        format,
                        activation: activation_ptr,
                        packed: bank,
                        indices: indices_ptr,
                        indices_i64: false,
                        output,
                        workspace,
                        layout,
                        status: workspace,
                        status_override: 0,
                        route_status: 0,
                        route_bit: 0,
                        rows,
                        routes,
                        groups,
                        selections,
                        k,
                        n,
                        grouping: grouped.then_some((tables, grouping)),
                    },
                )
                .unwrap();
                let entry = LAST_ENTRY.with(std::cell::Cell::get);
                let mut bytes = vec![0u8; routes * n * 4];
                let mut status = [0u8; 4];
                // SAFETY: both reads stay inside their live allocations.
                unsafe {
                    runtime.dtoh(&mut bytes, output).unwrap();
                    runtime.dtoh(&mut status, workspace).unwrap();
                    runtime.free_raw(output).unwrap();
                }
                assert_eq!(u32::from_ne_bytes(status), 0, "{format:?} status");
                (bytes, entry)
            };
            let (pipelined, pipelined_entry) = run(packed_ptr, true);
            assert_eq!(pipelined_entry, format.pipelined_grouped_entry());
            FORCE_TILE_MI.with(|forced| forced.set(Some(0)));
            let (legacy, legacy_entry) = run(packed_ptr, true);
            FORCE_TILE_MI.with(|forced| forced.set(None));
            assert_eq!(legacy_entry, Some(format.grouped_entry()));
            let (unaligned, unaligned_entry) = run(shifted_ptr + 2, true);
            let unaligned_expected = if format == Q8Format::Q6K {
                format.pipelined_grouped_entry()
            } else {
                Some(format.grouped_entry())
            };
            assert_eq!(
                unaligned_entry, unaligned_expected,
                "{format:?} shifted bank"
            );
            LAST_ENTRY.with(|last| last.set(None));
            let (route_rows, _) = run(packed_ptr, false);
            assert!(
                pipelined
                    .chunks_exact(4)
                    .all(|v| !f32::from_ne_bytes(v.try_into().unwrap()).is_nan()),
                "{format:?}: pipelined grouped tiles left outputs unwritten"
            );
            assert!(
                pipelined == route_rows,
                "{format:?}: pipelined grouped tiles differ from route rows"
            );
            assert!(
                legacy == route_rows,
                "{format:?}: legacy grouped tiles differ from route rows"
            );
            assert!(
                unaligned == route_rows,
                "{format:?}: shifted-bank grouped tiles differ"
            );
            // SAFETY: these allocations are live and unused from here on.
            unsafe {
                runtime.free_raw(workspace).unwrap();
                runtime.free_raw(packed_ptr).unwrap();
                runtime.free_raw(shifted_ptr).unwrap();
            }
        }
        // SAFETY: these allocations are live and unused from here on.
        unsafe {
            runtime.free_raw(tables).unwrap();
            runtime.free_raw(indices_ptr).unwrap();
            runtime.free_raw(activation_ptr).unwrap();
        }
    }

    /// Achieved weight bandwidth of a full M-row projection (`launch`:
    /// quantize + row/tile kernel) at `Q8_PROBE_GEMV="m,k,n,format"` with
    /// format one of q4_k, q5_k, q6_k, q8_0, q4_0. Large decode GEMVs (an LM
    /// head) amortize launch cost; small ones need graph capture instead.
    #[test]
    #[ignore = "timing probe; run on an idle GPU with --ignored --nocapture"]
    fn q8_projection_bandwidth_probe() {
        let Some((_provider, runtime)) = crate::test_support::maybe_native_runtime() else {
            return;
        };
        let spec = std::env::var("Q8_PROBE_GEMV").unwrap_or_else(|_| "1,1024,248320,q6_k".into());
        let parts: Vec<&str> = spec.split(',').collect();
        let (rows, k, n): (usize, usize, usize) = (
            parts[0].parse().unwrap(),
            parts[1].parse().unwrap(),
            parts[2].parse().unwrap(),
        );
        let (format, qk, block_bytes) = match parts[3] {
            "q4_k" => (Q8Format::Q4K, 256, 144),
            "q5_k" => (Q8Format::Q5K, 256, 176),
            "q6_k" => (Q8Format::Q6K, 256, 210),
            "q8_0" => (Q8Format::Q8_0, 32, 34),
            "q4_0" => (Q8Format::Q4_0, 32, 18),
            other => panic!("unknown probe format {other}"),
        };
        let blocks = k / qk;
        let mut packed = vec![0u8; n * blocks * block_bytes];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for byte in packed.iter_mut() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state as u8;
        }
        // Finite, modest f16 scales at every scale offset of each format.
        let scale_offsets: &[usize] = match format {
            Q8Format::Q4K | Q8Format::Q5K => &[0, 2],
            Q8Format::Q6K => &[208],
            _ => &[0],
        };
        for block in packed.chunks_exact_mut(block_bytes) {
            for &offset in scale_offsets {
                block[offset..offset + 2].copy_from_slice(&0x2c00u16.to_ne_bytes());
            }
        }
        let activation: Vec<u8> = (0..rows * k)
            .flat_map(|i| ((i % 97) as f32 / 50.0 - 0.9).to_ne_bytes())
            .collect();
        let alloc = |bytes: &[u8]| {
            let ptr = runtime.alloc_raw(bytes.len()).unwrap();
            // SAFETY: the fresh allocation covers `bytes`.
            unsafe { runtime.htod(bytes, ptr).unwrap() };
            ptr
        };
        let (activation_ptr, packed_ptr) = (alloc(&activation), alloc(&packed));
        let layout = Q8Layout::new(format, rows, k).unwrap();
        let workspace = runtime.alloc_raw(layout.total).unwrap();
        let output = runtime.alloc_raw(rows * n * 4).unwrap();
        let tensor_cores = runtime.capabilities().arch_tier().has_tensor_cores();
        if let Some(mi) = std::env::var("Q8_PROBE_MI")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            FORCE_TILE_MI.with(|forced| forced.set(Some(mi)));
        }
        let run = |iterations: usize| {
            for _ in 0..iterations {
                launch(
                    &runtime,
                    &Q8Projection {
                        format,
                        activation: activation_ptr,
                        packed: packed_ptr,
                        bias: 0,
                        output,
                        workspace,
                        layout,
                        status: workspace,
                        status_override: 0,
                        rows,
                        k,
                        n,
                        tensor_cores,
                    },
                )
                .unwrap();
            }
            runtime.drain_for_unmap().unwrap();
        };
        run(10);
        let iterations = 50;
        let start = std::time::Instant::now();
        run(iterations);
        let us = start.elapsed().as_secs_f64() * 1e6 / iterations as f64;
        let gbps = packed.len() as f64 / (us * 1e-6) / 1e9;
        eprintln!(
            "q8 projection {format:?} M={rows} K={k} N={n}: {us:.1} us/call, {gbps:.0} GB/s weights ({:.1} MB)",
            packed.len() as f64 / 1e6
        );
        // SAFETY: every allocation is live and unused from here on.
        unsafe {
            for ptr in [activation_ptr, packed_ptr, workspace, output] {
                runtime.free_raw(ptr).unwrap();
            }
        }
    }

    /// Tensor-core tile throughput at a MoE prefill projection shape
    /// (M=2048, K=2048, N=1792, Q4_K). `Q8_PROBE_DEFINES` (comma-separated)
    /// prepends `#define`s to compile an experiment variant.
    #[test]
    #[ignore = "timing probe; run on an idle sm_80+ GPU with --ignored --nocapture"]
    fn q8_mma_tile_throughput_probe() {
        let Some((_provider, runtime)) = crate::test_support::maybe_native_runtime() else {
            return;
        };
        let (rows, k, n) = (2048usize, 2048usize, 1792usize);
        let format = Q8Format::Q4K;
        let blocks = k / 256;
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let activation: Vec<u8> = (0..rows * k)
            .flat_map(|_| ((next() % 2001) as f32 / 500.0 - 2.0).to_ne_bytes())
            .collect();
        let mut packed = vec![0u8; n * blocks * 144];
        for (i, byte) in packed.iter_mut().enumerate() {
            *byte = if i % 144 < 4 { 0x30 } else { next() as u8 };
        }
        let alloc = |bytes: &[u8]| {
            let ptr = runtime.alloc_raw(bytes.len()).unwrap();
            // SAFETY: the fresh allocation covers `bytes`.
            unsafe { runtime.htod(bytes, ptr).unwrap() };
            ptr
        };
        let (activation_ptr, packed_ptr) = (alloc(&activation), alloc(&packed));
        let layout = Q8Layout::new(format, rows, k).unwrap();
        let workspace = runtime.alloc_raw(layout.total).unwrap();
        let output = runtime.alloc_raw(rows * n * 4).unwrap();
        let planes = launch_quantize(
            &runtime,
            format,
            activation_ptr,
            workspace,
            &layout,
            workspace,
            0,
            rows,
            k,
        )
        .unwrap();
        let defines = std::env::var("Q8_PROBE_DEFINES").unwrap_or_default();
        let source: String = defines
            .split(',')
            .filter(|d| !d.is_empty())
            .map(|d| format!("#define {d} 1\n"))
            .chain(std::iter::once(SOURCE.to_owned()))
            .collect();
        let module = format!("q8_probe_{}", defines.replace(',', "_"));
        let source: &'static str = Box::leak(source.into_boxed_str());
        let module: &'static str = Box::leak(module.into_boxed_str());
        // Q8_PROBE_MI=2|4 times the pipelined tiles; unset, the legacy tiles.
        let mi: Option<usize> = std::env::var("Q8_PROBE_MI")
            .ok()
            .and_then(|v| v.parse().ok());
        let entry = mi.map_or(format.mma_entry(), |mi| format.pipelined_entry(mi).unwrap());
        let function = runtime.nvrtc_function(module, source, entry).unwrap();
        let (grid, block, shared) = match mi {
            Some(mi) => {
                let shared = ((64 * mi + PIPELINED_TILE_COLS) * PIPELINED_PITCH) as u32;
                runtime
                    .configure_dynamic_shared_memory(&function, shared)
                    .unwrap();
                (
                    (
                        n.div_ceil(PIPELINED_TILE_COLS) as u32,
                        rows.div_ceil(32 * mi) as u32,
                        1,
                    ),
                    PIPELINED_THREADS,
                    shared,
                )
            }
            None => (
                (
                    n.div_ceil(MMA_TILE_COLS) as u32,
                    rows.div_ceil(GEMM_TILE_ROWS) as u32,
                    1,
                ),
                GEMM_THREADS,
                0,
            ),
        };
        let (null, rows_u64, n_i32, blocks_i32) = (0u64, rows as u64, n as i32, blocks as i32);
        let run = |iterations: usize| {
            for _ in 0..iterations {
                let mut builder = runtime.stream().launch_builder(&function);
                builder
                    .arg(&packed_ptr)
                    .arg(&planes.codes)
                    .arg(&planes.scales)
                    .arg(&planes.bsums)
                    .arg(&null)
                    .arg(&output)
                    .arg(&rows_u64)
                    .arg(&n_i32)
                    .arg(&blocks_i32);
                // SAFETY: arguments match the dense tensor-core entry.
                unsafe {
                    builder.launch(LaunchConfig {
                        grid_dim: grid,
                        block_dim: (block, 1, 1),
                        shared_mem_bytes: shared,
                    })
                }
                .unwrap();
            }
            runtime.drain_for_unmap().unwrap();
        };
        run(20);
        let iterations = 100;
        let start = std::time::Instant::now();
        run(iterations);
        let ms = start.elapsed().as_secs_f64() * 1e3 / iterations as f64;
        let tops = 2.0 * (rows * k * n) as f64 / (ms * 1e-3) / 1e12;
        eprintln!(
            "q8 tiles Q4_K mi={mi:?} M={rows} K={k} N={n} [{defines}]: {ms:.3} ms/call, {tops:.1} TOPS, {} regs, {} B local, {} B shared",
            function.num_regs().unwrap(),
            function.local_size_bytes().unwrap(),
            function.shared_size_bytes().unwrap()
        );
        // SAFETY: every allocation is live and unused from here on.
        unsafe {
            for ptr in [activation_ptr, packed_ptr, workspace, output] {
                runtime.free_raw(ptr).unwrap();
            }
        }
    }
}
