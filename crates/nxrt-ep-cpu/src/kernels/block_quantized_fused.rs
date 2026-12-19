//! Fused block-quantized CPU operators (`pkg.nxrt._private`, `since_version = 1`):
//!
//! 1. [`BlockQuantizedMultiMatMul`] (`OP_MULTI`): fuses `2..=8` sibling packed
//!    projections sharing one activation `x` (such as Q/K/V, Q/K/V + attention
//!    output gate, and mixed `Q4_K`/`Q6_K`/`Q8_0` banks) into a single
//!    `shard_limit`-bounded Rayon dispatch with 16-column-aligned L1/L2 tile reuse.
//! 2. [`BlockQuantizedSwiGLU`] (`OP_SWIGLU`): fuses packed `gate` + `up` +
//!    `SiLU(gate) * up` (+ optional packed `down` projection) using L1-resident
//!    `16 x 64` stack strips and reusable `WorkspaceLayout` hidden storage,
//!    eliminating 3–4 intermediate `[rows, N_ff]` tensor materializations per FFN.
//! 3. [`BlockQuantizedShortConv`] (`OP_SHORTCONV`): fuses packed `[B|C|X]` input
//!    projection, slice/split pre-gating (`B * X`), transpose `[B, S, H] -> [B, H, S]`,
//!    stateful causal depthwise 1-D convolution (`CausalConvWithState`), inverse
//!    transpose, post-gating (`C * conv`), and optional packed `out_proj` into
//!    reusable `WorkspaceLayout` buffers with 0-ULP bit parity.
//!
//! ## Canonical Arithmetic Contract
//!
//! Every node carries canonical `activation_arithmetic` / `block_layout_version`
//! metadata (`nxrt_ir::packed_arithmetic::ActivationArithmetic`), plus
//! optional per-bank `bank_arithmetics: Strings` so composite integer policies
//! (`q8_k` on `Q4_K`/`Q6_K`, `q8_0` on `Q8_0`) share the exact same operator
//! schemas. Both `unsupported_reason` and `create` fail closed whenever any bank
//! specifies non-`float32` arithmetic until its matching integer executor arm is
//! wired in.

use std::alloc::Layout;
use std::borrow::Cow;

use nxrt_ep_api::{
    CapacityRange, EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata,
    TensorMut, TensorView, WorkspaceLayout, WorkspacePreparation, WorkspaceRequirement,
    WorkspaceView,
};
use nxrt_ir::causal_conv_with_state::Dilation;
use nxrt_ir::packed_arithmetic::ActivationArithmetic;
use nxrt_ir::{Attribute, DataType, Node};

use super::activations::silu_f32_chunk;
use super::block_quantized_matmul::Rows8Bank;
use super::block_quantized_matmul::{
    BlockFormat, PackedProjectionRows, choose_fused_col_chunk, optional_int_attr,
    project_col_strip_serial, required_positive_attr, run_bounded_fused_tiles,
};
use super::check_arity;
use super::decoded_projection::DecodedProjectionPlan;
use super::packed_projection::IntegerRowDot;
use crate::dtype::{
    output_direct_write_eligible, slice_byte_range, to_dense, to_dense_f32_widen,
    write_dense_f32_narrow,
};

pub const OP_MULTI: &str = "BlockQuantizedMultiMatMul";
pub const OP_SWIGLU: &str = "BlockQuantizedSwiGLU";
pub const OP_SHORTCONV: &str = "BlockQuantizedShortConv";

/// Maximum number of sibling banks supported by `BlockQuantizedMultiMatMul`.
pub const MAX_MULTI_BANKS: usize = 8;

/// Optional per-bank arithmetic override attribute (`Strings`), aligned 1-to-1
/// with `formats`. Defaults to `[ActivationArithmetic::from_node(node); formats.len()]`.
pub const BANK_ARITHMETICS_ATTR: &str = "bank_arithmetics";

/// Per-bank activation arithmetic mode parsed from canonical node attributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedBankArithmetic {
    Float32,
    Q8_0,
    Q8K,
}

impl FusedBankArithmetic {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::Q8_0 => "q8_0",
            Self::Q8K => "q8_k",
        }
    }

    fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw {
            "float32" => Ok(Self::Float32),
            "q8_0" => Ok(Self::Q8_0),
            "q8_k" => Ok(Self::Q8K),
            other => Err(format!(
                "unsupported bank arithmetic {other:?}; expected 'float32', 'q8_0', or 'q8_k'"
            )),
        }
    }
}

/// A bank's governed persistent rows8 repack, held for one execution.
type Rows8Weight = std::sync::Arc<super::weight_cache::GrantedWeight<Vec<u8>>>;

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);
// SAFETY: Every parallel tile writes exclusively to disjoint column/channel strips
// (`COL_ALIGN = 16` floats = 64-byte cache lines) within caller-validated buffers.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

fn op_err(op: &str, detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{op}: {detail}"))
}

fn parse_formats_attr(op: &str, node: &Node, expected_len: usize) -> Result<Vec<BlockFormat>> {
    let attr = node
        .attr("formats")
        .ok_or_else(|| op_err(op, "missing required strings attribute 'formats'"))?;
    let Attribute::Strings(raw_list) = attr else {
        return Err(op_err(op, "attribute 'formats' must be a list of strings"));
    };
    if raw_list.len() != expected_len {
        return Err(op_err(
            op,
            format!(
                "attribute 'formats' must have length {expected_len}, got {}",
                raw_list.len()
            ),
        ));
    }
    let mut formats = Vec::with_capacity(expected_len);
    for (idx, bytes) in raw_list.iter().enumerate() {
        let s = std::str::from_utf8(bytes).map_err(|_| {
            op_err(
                op,
                format!("attribute 'formats[{idx}]' must be valid UTF-8"),
            )
        })?;
        let fmt = BlockFormat::parse_projection(s)
            .map_err(|e| op_err(op, format!("invalid formats[{idx}]={s:?}: {e}")))?;
        formats.push(fmt);
    }
    Ok(formats)
}

/// Parse canonical node-level `ActivationArithmetic` plus optional `bank_arithmetics`.
fn parse_bank_arithmetics(
    op: &str,
    node: &Node,
    expected_banks: usize,
) -> Result<(ActivationArithmetic, Vec<FusedBankArithmetic>)> {
    let base = ActivationArithmetic::from_node(node).map_err(|detail| op_err(op, detail))?;
    let base_bank = match base {
        ActivationArithmetic::Float32 => FusedBankArithmetic::Float32,
        ActivationArithmetic::Q8_0 => FusedBankArithmetic::Q8_0,
        ActivationArithmetic::Q8K => FusedBankArithmetic::Q8K,
    };
    let arithmetics = match node.attr(BANK_ARITHMETICS_ATTR) {
        None => vec![base_bank; expected_banks],
        Some(Attribute::Strings(items)) => {
            if items.len() != expected_banks {
                return Err(op_err(
                    op,
                    format!(
                        "attribute '{BANK_ARITHMETICS_ATTR}' must have length {expected_banks}, got {}",
                        items.len()
                    ),
                ));
            }
            let mut parsed = Vec::with_capacity(expected_banks);
            for (idx, raw) in items.iter().enumerate() {
                let text = std::str::from_utf8(raw).map_err(|_| {
                    op_err(
                        op,
                        format!("attribute '{BANK_ARITHMETICS_ATTR}[{idx}]' must be valid UTF-8"),
                    )
                })?;
                parsed.push(FusedBankArithmetic::parse(text).map_err(|d| op_err(op, d))?);
            }
            parsed
        }
        Some(_) => {
            return Err(op_err(
                op,
                format!("attribute '{BANK_ARITHMETICS_ATTR}' must be a list of strings"),
            ));
        }
    };
    Ok((base, arithmetics))
}

fn activation_arithmetic(mode: FusedBankArithmetic) -> ActivationArithmetic {
    match mode {
        FusedBankArithmetic::Float32 => ActivationArithmetic::Float32,
        FusedBankArithmetic::Q8_0 => ActivationArithmetic::Q8_0,
        FusedBankArithmetic::Q8K => ActivationArithmetic::Q8K,
    }
}

/// Whether a fused bank may carry `arithmetic` for weight `format`; the same
/// admission [`bank_integer_dots`] enforces when a fused kernel is created.
pub(crate) fn bank_arithmetic_supported(
    arithmetic: ActivationArithmetic,
    format: BlockFormat,
) -> bool {
    IntegerRowDot::new(arithmetic, format).is_ok()
}

/// Per-bank integer executors (`None` = float32 bank). Every integer bank must
/// pair its arithmetic with a weight format that arithmetic implements
/// (`q8_k`: Q4_K/Q6_K, `q8_0`: Q4_0/Q8_0), otherwise admission fails closed.
fn bank_integer_dots(
    op: &str,
    arithmetics: &[FusedBankArithmetic],
    formats: &[BlockFormat],
) -> Result<Vec<Option<IntegerRowDot>>> {
    arithmetics
        .iter()
        .zip(formats)
        .enumerate()
        .map(|(idx, (&mode, &format))| {
            IntegerRowDot::new(activation_arithmetic(mode), format).map_err(|e| {
                op_err(
                    op,
                    format!(
                        "bank {idx} weight format {format:?} cannot use '{}' activation arithmetic ({e}); \
                         set {BANK_ARITHMETICS_ATTR}[{idx}] to an arithmetic that implements this format or 'float32'",
                        mode.as_str()
                    ),
                )
            })
        })
        .collect()
}

/// Distinct integer activation arithmetics in one operator (`q8_0`, `q8_k`).
const MAX_DISTINCT_ARITHMETICS: usize = 2;

/// Per-row stride and total bytes of `rows` activation rows of depth `k`
/// quantized under `dot`'s arithmetic.
fn quantized_geometry(
    op: &str,
    dot: IntegerRowDot,
    rows: usize,
    k: usize,
) -> Result<(usize, usize)> {
    let overflow = || {
        op_err(
            op,
            format!(
                "{} quantized activation storage for rows={rows}, K={k} overflows usize; reduce the batch or sequence length",
                dot.arithmetic().name()
            ),
        )
    };
    let stride = dot.activation_bytes(k).ok_or_else(overflow)?;
    Ok((stride, stride.checked_mul(rows).ok_or_else(overflow)?))
}

/// Declared quantized-activation workspace bytes for the integer banks in
/// `dots` consuming one `[rows, k]` input: one buffer per distinct arithmetic.
fn quantized_bytes(
    op: &str,
    dots: &[Option<IntegerRowDot>],
    rows: usize,
    k: usize,
) -> Result<usize> {
    let mut seen: [Option<ActivationArithmetic>; MAX_DISTINCT_ARITHMETICS] =
        [None; MAX_DISTINCT_ARITHMETICS];
    let mut total = 0usize;
    for dot in dots.iter().flatten() {
        if seen.contains(&Some(dot.arithmetic())) {
            continue;
        }
        let slot = seen.iter_mut().find(|slot| slot.is_none()).ok_or_else(|| {
            op_err(op, "more distinct integer activation arithmetics than q8_0 and q8_k; declare at most those two")
        })?;
        *slot = Some(dot.arithmetic());
        total = total
            .checked_add(quantized_geometry(op, *dot, rows, k)?.1)
            .ok_or_else(|| op_err(op, format!("quantized activation storage for rows={rows}, K={k} overflows usize; reduce the batch or sequence length")))?;
    }
    Ok(total)
}

/// One quantized copy of the activation rows per distinct integer arithmetic,
/// shared by every bank using it (quantize once per operator, not per bank),
/// carved from the operator's declared quantized-activation workspace.
struct QuantizedActivations<'a> {
    entries: [Option<(ActivationArithmetic, usize, &'a [u8])>; MAX_DISTINCT_ARITHMETICS],
}

impl<'a> QuantizedActivations<'a> {
    /// `storage` must hold at least [`quantized_bytes`] for the same `dots`,
    /// `rows` and `k`; every used byte is overwritten.
    fn new(
        op: &str,
        dots: &[Option<IntegerRowDot>],
        x: &[f32],
        rows: usize,
        k: usize,
        storage: &'a mut [u8],
    ) -> Result<Self> {
        let mut entries: [Option<(ActivationArithmetic, usize, &'a [u8])>;
            MAX_DISTINCT_ARITHMETICS] = [None; MAX_DISTINCT_ARITHMETICS];
        let mut rest = storage;
        for dot in dots.iter().flatten() {
            if entries
                .iter()
                .flatten()
                .any(|entry| entry.0 == dot.arithmetic())
            {
                continue;
            }
            let (stride, bytes) = quantized_geometry(op, *dot, rows, k)?;
            if rest.len() < bytes {
                return Err(op_err(
                    op,
                    format!(
                        "quantized activation workspace has {} bytes left but {} rows of K={k} need {bytes}; bind the workspace declared by workspace_requirement",
                        rest.len(),
                        dot.arithmetic().name()
                    ),
                ));
            }
            let (target, tail) = std::mem::take(&mut rest).split_at_mut(bytes);
            rest = tail;
            quantize_rows_into(*dot, x, rows, k, stride, target)?;
            let target: &'a [u8] = target;
            let slot = entries.iter_mut().find(|slot| slot.is_none()).ok_or_else(|| {
                op_err(op, "more distinct integer activation arithmetics than q8_0 and q8_k; declare at most those two")
            })?;
            *slot = Some((dot.arithmetic(), stride, target));
        }
        Ok(Self { entries })
    }

    fn rows(&self, arithmetic: ActivationArithmetic) -> (&'a [u8], usize) {
        let entry = self
            .entries
            .iter()
            .flatten()
            .find(|entry| entry.0 == arithmetic)
            .expect("every integer bank arithmetic is quantized before projection");
        (entry.2, entry.1)
    }
}

/// Quantize `rows` activation rows of depth `k` under `dot`'s arithmetic into
/// exactly `rows * stride` bytes of `target`. Runs in parallel across workers
/// during multi-row prefill while preserving deterministic error reporting.
fn quantize_rows_into(
    dot: IntegerRowDot,
    x: &[f32],
    rows: usize,
    k: usize,
    stride: usize,
    target: &mut [u8],
) -> Result<()> {
    if stride == 0 || rows == 0 {
        return Ok(());
    }
    let shard_limit = current_shard_limit();
    if rows >= 8 && rows.saturating_mul(k) >= 32 * 1024 && shard_limit > 1 {
        let rows_per_tile = rows.div_ceil(shard_limit).max(4);
        let num_tiles = rows.div_ceil(rows_per_tile);
        let target_base = target.as_mut_ptr() as usize;
        let first_err = std::sync::Mutex::new(None::<(usize, EpError)>);
        run_bounded_fused_tiles(shard_limit, num_tiles, |tile_idx| {
            let r_start = tile_idx * rows_per_tile;
            let r_end = (r_start + rows_per_tile).min(rows);
            for row in r_start..r_end {
                let values = &x[row * k..(row + 1) * k];
                // SAFETY: tiles partition `0..rows` into strictly disjoint `stride`-byte spans.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (target_base as *mut u8).add(row * stride),
                        stride,
                    )
                };
                if let Err(e) = dot.quantize(row, values, dst) {
                    let mut guard = first_err.lock().unwrap();
                    if guard.as_ref().is_none_or(|(prev, _)| row < *prev) {
                        *guard = Some((row, e));
                    }
                    break;
                }
            }
        });
        if let Some((_, e)) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        return Ok(());
    }
    for (row, (values, target)) in x
        .chunks_exact(k)
        .zip(target.chunks_exact_mut(stride))
        .take(rows)
        .enumerate()
    {
        dot.quantize(row, values, target)?;
    }
    Ok(())
}

/// Integer executor plus optional persistent rows8 repack for one bank.
#[derive(Clone, Copy)]
struct IntegerBankWeights<'w> {
    dot: IntegerRowDot,
    packed: &'w [u8],
    rows8: Option<&'w [u8]>,
    row_bytes: usize,
    /// Total output features of the bank (rows8 group geometry).
    n: usize,
}

impl<'w> IntegerBankWeights<'w> {
    fn new(
        dot: IntegerRowDot,
        format: BlockFormat,
        packed: &'w [u8],
        rows8: Option<&'w [u8]>,
        k: usize,
        n: usize,
    ) -> Self {
        Self {
            dot,
            packed,
            rows8,
            row_bytes: k.div_ceil(format.qk()) * format.block_bytes(),
            n,
        }
    }
}

/// Per-bank governed rows8 slots: `Some` only for explicit q8_k banks on
/// Q4_K weights whose `[n, k]` admits the rows8 repack.
type Rows8Banks = std::sync::Arc<Vec<Option<Rows8Bank>>>;

fn rows8_banks(
    memory: &crate::DerivedWeightMemory,
    integer: &[Option<IntegerRowDot>],
    formats: &[BlockFormat],
    dims: &[(usize, usize)],
) -> Rows8Banks {
    integer
        .iter()
        .zip(formats)
        .zip(dims)
        .map(|((dot, &format), &(k, n))| {
            dot.and_then(|dot| Rows8Bank::new(memory.clone(), dot.arithmetic(), format, k, n))
        })
        .collect::<Vec<_>>()
        .into()
}

fn share_rows8(banks: &Rows8Banks) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
    if banks.iter().any(Option::is_some) {
        Some(banks.clone())
    } else {
        None
    }
}

fn adopt_rows8(
    banks: &mut Rows8Banks,
    state: std::sync::Arc<dyn std::any::Any + Send + Sync>,
) -> Result<bool> {
    let Ok(shared) = state.downcast::<Vec<Option<Rows8Bank>>>() else {
        return Ok(false);
    };
    if banks.len() != shared.len() {
        return Ok(false);
    }
    for (current, candidate) in banks.iter().zip(shared.iter()) {
        match (current, candidate) {
            (Some(current), Some(candidate)) if current.can_share_with(candidate)? => {}
            (None, None) => {}
            _ => return Ok(false),
        }
    }
    *banks = shared;
    Ok(true)
}

/// The persistent rows8 repack for a constant bank weight; `None` for
/// non-constant weights, ineligible banks, or a declined governed grant (the
/// bank then uses original-layout tiled dots with identical bits).
fn resolve_rows8(
    op: &'static str,
    bank: Option<&Rows8Bank>,
    constant: bool,
    view: &TensorView,
    packed: &[u8],
) -> Result<Option<Rows8Weight>> {
    match bank {
        Some(bank) if constant => bank.weight(op, view, packed),
        _ => Ok(None),
    }
}

fn constant_slot(constant_inputs: &[bool], slot: usize) -> bool {
    constant_inputs.get(slot).copied().unwrap_or(false)
}

/// Byte workspace region, declared in `f32` units like the other regions.
fn layout_bytes(op: &str, label: &str, bytes: usize) -> Result<Layout> {
    layout_f32(op, label, bytes.div_ceil(4))
}

/// Run `strip(col_start, col_len)` over `0..n` in bounded parallel column tiles
/// (or one serial strip), returning the first error.
fn run_col_strips(
    n: usize,
    rows: usize,
    k: usize,
    shard_limit: usize,
    scratch: &mut [f32],
    width: usize,
    strip: impl Fn(usize, usize, &mut [f32]) -> Result<()> + Sync,
) -> Result<()> {
    let Some(chunk_cols) = choose_fused_col_chunk(n, rows, k, shard_limit) else {
        return strip(0, n, scratch);
    };
    let count = scratch
        .len()
        .checked_div(width)
        .unwrap_or(0)
        .min(shard_limit);
    let slots =
        crate::scoped_scratch::ScratchSlots::new("packed projection", scratch, width, count)?;
    let failure = crate::scoped_scratch::DispatchFailure::new();
    super::block_quantized_matmul::run_indexed_tiles(
        shard_limit,
        n.div_ceil(chunk_cols),
        |shard, idx| {
            let start = idx * chunk_cols;
            let project = |buf: &mut [f32]| strip(start, (n - start).min(chunk_cols), buf);
            let result = if shard < count {
                // SAFETY: each logical shard drains strips sequentially and
                // all callbacks join before this workspace can be reused.
                unsafe { slots.with_slot(shard, project) }
            } else {
                project(&mut [])
            };
            failure.record(result);
        },
    );
    failure.finish()
}

/// Integer projection of a freshly produced `input [rows, k]` into
/// `dst [rows, n]`: quantizes `input` once into `storage` (after its producer
/// finished), then every output equals standalone integer `dot + bias`.
#[allow(clippy::too_many_arguments)]
fn project_integer_bank(
    op: &str,
    bank: IntegerBankWeights<'_>,
    input: &[f32],
    rows: usize,
    k: usize,
    bias: Option<&[f32]>,
    storage: &mut [u8],
    dst: SendMutPtr,
    shard_limit: usize,
) -> Result<()> {
    let dots = [Some(bank.dot)];
    let quantized = QuantizedActivations::new(op, &dots, input, rows, k, storage)?;
    let (activations, stride) = quantized.rows(bank.dot.arithmetic());
    let n = bank.n;
    run_col_strips(
        n,
        rows,
        k,
        shard_limit,
        &mut [],
        0,
        |col_start, col_len, _| {
            let ptr = dst;
            // SAFETY: column strips are disjoint and `dst` owns `rows * n` floats.
            unsafe {
                integer_col_strip(
                    bank,
                    activations,
                    stride,
                    rows,
                    bias,
                    col_start,
                    col_len,
                    n,
                    col_start,
                    ptr.0,
                )
            }
        },
    )
}

/// Integer counterpart of `project_col_strip_serial`: each output equals the
/// standalone BlockQuantizedMatMul integer result (`dot + bias`) bit for bit,
/// through the bank's persistent rows8 GEMM tiles when admitted.
///
/// # Safety
/// `dst_ptr` must be valid for exclusive writes at
/// `row * dst_stride + dst_col_offset + (0..col_len)` for every `row < rows`.
#[allow(clippy::too_many_arguments)]
unsafe fn integer_col_strip(
    bank: IntegerBankWeights<'_>,
    activations: &[u8],
    activation_stride: usize,
    rows: usize,
    bias: Option<&[f32]>,
    col_start: usize,
    col_len: usize,
    dst_stride: usize,
    dst_col_offset: usize,
    dst_ptr: *mut f32,
) -> Result<()> {
    let features = col_start..col_start + col_len;
    let emit = |row: usize, feature: usize, value: f32| {
        let value = value + bias.map_or(0., |bias| bias[feature]);
        // SAFETY: the caller owns this row/column strip exclusively.
        unsafe { *dst_ptr.add(row * dst_stride + dst_col_offset + feature - col_start) = value };
    };
    match bank.rows8 {
        Some(rows8) => bank.dot.strip_rows8(
            bank.packed,
            rows8,
            bank.row_bytes,
            bank.n,
            activations,
            activation_stride,
            rows,
            features,
            emit,
        ),
        None => bank.dot.strip(
            bank.packed,
            bank.row_bytes,
            activations,
            activation_stride,
            rows,
            features,
            emit,
        ),
    }
}

fn require_compute_dtype(op: &str, name: &str, got: DataType) -> Result<()> {
    if matches!(
        got,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        Ok(())
    } else {
        Err(op_err(
            op,
            format!(
                "{name} has unsupported dtype {got:?}; requires Float32, Float16, or BFloat16 activation storage"
            ),
        ))
    }
}

fn require_packed_weight<'a>(
    op: &str,
    name: &str,
    view: &'a TensorView<'a>,
    n: usize,
    k: usize,
    format: BlockFormat,
) -> Result<Cow<'a, [u8]>> {
    if view.dtype != DataType::Uint8 {
        return Err(op_err(
            op,
            format!("{name} must have dtype Uint8, got {:?}", view.dtype),
        ));
    }
    let expected_shape = [n, k.div_ceil(format.qk()), format.block_bytes()];
    if view.shape != expected_shape {
        return Err(op_err(
            op,
            format!(
                "{name} must have shape {expected_shape:?} for format {format:?}, got {:?}",
                view.shape
            ),
        ));
    }
    if view.is_contiguous() {
        let geom = crate::strided::validate_host_storage::<u8>(op, name, view)?;
        let elements = geom.elements();
        if elements == 0 {
            return Ok(Cow::Borrowed(&[]));
        }
        // SAFETY: `view.is_contiguous()` and `validate_host_storage::<u8>`
        // verify Host-accessible `Uint8` descriptor geometry and representable
        // byte span (`elements`); allocation bounds, initialization, and
        // lifetime for `'a` remain obligations of the owning EP's `TensorView`
        // backing contract, and `read_ranges` guards direct-write output aliasing.
        let slice = unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), elements) };
        return Ok(Cow::Borrowed(slice));
    }
    to_dense::<u8>(view).map(Cow::Owned)
}

fn read_optional_bias<'a>(
    op: &str,
    name: &str,
    inputs: &'a [TensorView<'a>],
    slot: usize,
    expected_dtype: DataType,
    expected_len: usize,
) -> Result<Option<Cow<'a, [f32]>>> {
    let Some(view) = inputs.get(slot).filter(|v| !v.is_absent()) else {
        return Ok(None);
    };
    require_compute_dtype(op, name, view.dtype)?;
    if view.dtype != expected_dtype {
        return Err(op_err(
            op,
            format!(
                "{name} dtype {:?} must match activation dtype {expected_dtype:?}",
                view.dtype
            ),
        ));
    }
    if view.shape != [expected_len] {
        return Err(op_err(
            op,
            format!(
                "{name} must have shape [{expected_len}], got {:?}",
                view.shape
            ),
        ));
    }
    Ok(Some(to_dense_f32_widen(op, view)?))
}

fn checked_prefix_rows(op: &str, shape: &[usize], expected_k: usize) -> Result<usize> {
    if shape.is_empty() || shape.last() != Some(&expected_k) {
        return Err(op_err(
            op,
            format!("activation shape {shape:?} must have rank >= 1 and last dim K={expected_k}"),
        ));
    }
    let prefix = &shape[..shape.len() - 1];
    if prefix.contains(&0) {
        return Ok(0);
    }
    prefix
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            op_err(
                op,
                format!("activation shape {shape:?} overflows row count"),
            )
        })
}

fn layout_f32(op: &str, label: &str, elements: usize) -> Result<Layout> {
    Layout::array::<f32>(elements).map_err(|_| {
        op_err(
            op,
            format!("{label} workspace of {elements} f32 elements exceeds addressable memory"),
        )
    })
}

fn requirement_from_layout<const R: usize>(
    layout: &WorkspaceLayout<R>,
) -> Result<WorkspaceRequirement> {
    let bytes = layout.bytes() as u64;
    Ok(WorkspaceRequirement {
        capacity: CapacityRange::exact(bytes),
        alignment: layout.alignment(),
        ..WorkspaceRequirement::NONE
    })
}

/// Initialize `len` zeroed `f32`s inside an exclusive bound `WorkspaceView`.
///
/// # Safety
/// `view` must be exclusively owned for `'s` and hold at least `len * 4` aligned bytes.
#[inline]
unsafe fn init_workspace_f32<'s>(view: WorkspaceView, len: usize) -> &'s mut [f32] {
    if len == 0 {
        return &mut [];
    }
    let ptr = view.ptr().0.cast::<f32>();
    // SAFETY: `WorkspaceLayout::bind` verified alignment and `>= len * 4` byte capacity.
    unsafe {
        std::ptr::write_bytes(ptr, 0, len);
        std::slice::from_raw_parts_mut(ptr, len)
    }
}

/// Initialize `len` zeroed bytes inside an exclusive bound `WorkspaceView`.
///
/// # Safety
/// `view` must be exclusively owned for `'s` and hold at least `len` bytes.
#[inline]
unsafe fn init_workspace_bytes<'s>(view: WorkspaceView, len: usize) -> &'s mut [u8] {
    if len == 0 {
        return &mut [];
    }
    let ptr = view.ptr().0.cast::<u8>();
    // SAFETY: `WorkspaceLayout::bind` verified `>= len` byte capacity.
    unsafe {
        if len >= 131_072 && !crate::kernels::decoded_projection::in_explicit_rayon_pool() {
            let base = ptr as usize;
            const CHUNK: usize = 65_536;
            let num_chunks = len.div_ceil(CHUNK);
            crate::task_runtime::for_each_range(num_chunks, 1, |start, end| {
                let byte_start = start * CHUNK;
                let byte_end = (end * CHUNK).min(len);
                std::ptr::write_bytes((base as *mut u8).add(byte_start), 0, byte_end - byte_start);
            });
        } else {
            std::ptr::write_bytes(ptr, 0, len);
        }
        std::slice::from_raw_parts_mut(ptr, len)
    }
}

fn current_shard_limit() -> usize {
    DecodedProjectionPlan::for_current_pool(std::num::NonZeroUsize::new(1).unwrap()).shard_limit()
}

// ═════════════════════════════════════════════════════════════════════════════
// 1. BlockQuantizedMultiMatMul
// ═════════════════════════════════════════════════════════════════════════════

struct MultiMatMulConfig {
    k: usize,
    ns: Vec<usize>,
    formats: Vec<BlockFormat>,
    integer: Vec<Option<IntegerRowDot>>,
}

fn parse_multi_config(node: &Node) -> Result<MultiMatMulConfig> {
    let k = required_positive_attr(node, "K").map_err(|e| op_err(OP_MULTI, e))?;
    let ns_raw = node
        .attr("ns")
        .and_then(Attribute::as_ints)
        .ok_or_else(|| op_err(OP_MULTI, "missing required integer-list attribute 'ns'"))?;
    if !(2..=MAX_MULTI_BANKS).contains(&ns_raw.len()) {
        return Err(op_err(
            OP_MULTI,
            format!(
                "attribute 'ns' must contain 2..={MAX_MULTI_BANKS} output widths, got {}",
                ns_raw.len()
            ),
        ));
    }
    let mut ns = Vec::with_capacity(ns_raw.len());
    for (idx, &width) in ns_raw.iter().enumerate() {
        if width <= 0 {
            return Err(op_err(
                OP_MULTI,
                format!("attribute 'ns[{idx}]' must be positive, got {width}"),
            ));
        }
        ns.push(width as usize);
    }
    let formats = parse_formats_attr(OP_MULTI, node, ns.len())?;
    let (_, arithmetics) = parse_bank_arithmetics(OP_MULTI, node, ns.len())?;
    let integer = bank_integer_dots(OP_MULTI, &arithmetics, &formats)?;
    Ok(MultiMatMulConfig {
        k,
        ns,
        formats,
        integer,
    })
}

pub struct BlockQuantizedMultiMatMulKernel {
    k: usize,
    ns: Vec<usize>,
    formats: Vec<BlockFormat>,
    /// Integer executor per bank (`None` = float32 bank).
    integer: Vec<Option<IntegerRowDot>>,
    /// Governed persistent rows8 repack per bank (q8_k on Q4_K only).
    rows8: Rows8Banks,
    constant_inputs: Vec<bool>,
    total_n: usize,
}

/// Fused factories hold the CPU EP's derived-weight memory so integer banks
/// can retain governed persistent rows8 repacks like standalone matmuls.
#[derive(Default)]
pub struct BlockQuantizedMultiMatMulFactory {
    memory: crate::DerivedWeightMemory,
}

impl BlockQuantizedMultiMatMulFactory {
    pub(super) fn new(memory: crate::DerivedWeightMemory) -> Self {
        Self { memory }
    }

    fn build(&self, node: &Node) -> Result<BlockQuantizedMultiMatMulKernel> {
        let cfg = parse_multi_config(node)?;
        let total_n = cfg
            .ns
            .iter()
            .try_fold(0usize, |acc, &n| acc.checked_add(n))
            .ok_or_else(|| op_err(OP_MULTI, "sum of 'ns' output widths overflows usize"))?;
        let dims: Vec<_> = cfg.ns.iter().map(|&n| (cfg.k, n)).collect();
        let rows8 = rows8_banks(&self.memory, &cfg.integer, &cfg.formats, &dims);
        Ok(BlockQuantizedMultiMatMulKernel {
            k: cfg.k,
            ns: cfg.ns,
            formats: cfg.formats,
            integer: cfg.integer,
            rows8,
            constant_inputs: Vec::new(),
            total_n,
        })
    }
}

impl KernelFactory for BlockQuantizedMultiMatMulFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _dtypes: &[DataType],
    ) -> Option<String> {
        parse_multi_config(node).err().map(|e| e.to_string())
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(self.build(node)?))
    }
}

impl BlockQuantizedMultiMatMulKernel {
    fn workspace_for_rows(&self, rows: usize) -> Result<WorkspaceLayout<2>> {
        let elems = rows
            .checked_mul(self.total_n)
            .ok_or_else(|| op_err(OP_MULTI, "staging element count overflow"))?;
        let quantized = quantized_bytes(OP_MULTI, &self.integer, rows, self.k)?;
        WorkspaceLayout::new([
            layout_f32(OP_MULTI, "output_staging", elems)?,
            layout_bytes(OP_MULTI, "quantized_activations", quantized)?,
        ])
    }

    fn execute_impl(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let num_banks = self.ns.len();
        let min_inputs = 2 * num_banks;
        let max_inputs = 1 + 2 * num_banks;
        check_arity(OP_MULTI, inputs, outputs, min_inputs, max_inputs, num_banks)?;
        if outputs.len() != num_banks {
            return Err(op_err(
                OP_MULTI,
                format!("expected {num_banks} outputs, got {}", outputs.len()),
            ));
        }

        let x_view = &inputs[0];
        require_compute_dtype(OP_MULTI, "x", x_view.dtype)?;
        let rows = checked_prefix_rows(OP_MULTI, x_view.shape, self.k)?;
        let prefix = &x_view.shape[..x_view.shape.len() - 1];

        for (b, (&n_b, out)) in self.ns.iter().zip(outputs.iter()).enumerate() {
            require_compute_dtype(OP_MULTI, "y", out.dtype)?;
            if out.dtype != x_view.dtype {
                return Err(op_err(
                    OP_MULTI,
                    format!(
                        "output[{b}] dtype {:?} must match x dtype {:?}",
                        out.dtype, x_view.dtype
                    ),
                ));
            }
            if out.shape.len() != x_view.shape.len()
                || &out.shape[..out.shape.len() - 1] != prefix
                || out.shape.last() != Some(&n_b)
            {
                return Err(op_err(
                    OP_MULTI,
                    format!(
                        "output[{b}] shape {:?} must match prefix {prefix:?} + N={n_b}",
                        out.shape
                    ),
                ));
            }
        }

        let x = to_dense_f32_widen(OP_MULTI, x_view)?;
        let mut weights = Vec::with_capacity(num_banks);
        let mut biases = Vec::with_capacity(num_banks);
        let mut read_ranges = Vec::with_capacity(1 + 2 * num_banks);
        read_ranges.push(slice_byte_range(&x));

        for b in 0..num_banks {
            let w_slot = 1 + 2 * b;
            let b_slot = 2 + 2 * b;
            let w_bytes = require_packed_weight(
                OP_MULTI,
                "packed_w",
                &inputs[w_slot],
                self.ns[b],
                self.k,
                self.formats[b],
            )?;
            read_ranges.push(slice_byte_range(&w_bytes));
            let bias =
                read_optional_bias(OP_MULTI, "bias", inputs, b_slot, x_view.dtype, self.ns[b])?;
            if let Some(ref bv) = bias {
                read_ranges.push(slice_byte_range(bv));
            }
            weights.push(w_bytes);
            biases.push(bias);
        }

        if rows == 0 {
            for out in outputs.iter_mut() {
                write_dense_f32_narrow(OP_MULTI, out, &[])?;
            }
            return Ok(());
        }

        let mut rows8_weights = Vec::with_capacity(num_banks);
        for b in 0..num_banks {
            rows8_weights.push(resolve_rows8(
                OP_MULTI,
                self.rows8[b].as_ref(),
                constant_slot(&self.constant_inputs, 1 + 2 * b),
                &inputs[1 + 2 * b],
                &weights[b],
            )?);
        }

        let mut rows_metas = Vec::with_capacity(num_banks);
        for b in 0..num_banks {
            rows_metas.push(match self.integer[b] {
                Some(_) => None,
                None => Some(PackedProjectionRows::new(
                    self.formats[b],
                    &weights[b],
                    &x,
                    rows,
                    self.k,
                    self.ns[b],
                    biases[b].as_deref(),
                )?),
            });
        }
        // On aarch64, standalone Float32 Q8_0 routes through `project_q8_0_f32_neon`
        // (15-bit SDOT8/SDOT4 reductions whose rounding depends on bank width and
        // chunk partition) whenever it does not take the dense weight cache
        // (`workspace.is_none()`, non-constant weights, or `K * N >= 16_384`).
        // Mirror that exact selection rule so fused multi-matmul preserves
        // standalone `BlockQuantizedMatMul` arithmetic bit for bit.
        #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
        let mut neon_bank = [false; MAX_MULTI_BANKS];
        #[cfg(target_arch = "aarch64")]
        for b in 0..num_banks {
            let weight_slot = 1 + 2 * b;
            let standalone_uses_neon = workspace.is_none()
                || !constant_slot(&self.constant_inputs, weight_slot)
                || self.k.saturating_mul(self.ns[b]) >= 16 * 1024;
            neon_bank[b] = self.integer[b].is_none()
                && standalone_uses_neon
                && super::block_quantized_matmul::uses_q8_0_f32_neon(self.formats[b], self.k);
        }

        // Reserve staging first for outputs that cannot be written directly.
        let mut direct_flags = [false; MAX_MULTI_BANKS];
        let mut staged_elems = 0usize;
        for b in 0..num_banks {
            let elems = rows * self.ns[b];
            if output_direct_write_eligible(&outputs[b], elems, &read_ranges) {
                direct_flags[b] = true;
            } else {
                staged_elems += elems;
            }
        }

        let ws_layout = self.workspace_for_rows(rows)?;
        let quantized_len = quantized_bytes(OP_MULTI, &self.integer, rows, self.k)?;
        let mut fallback_staging = Vec::new();
        let mut fallback_quantized = Vec::new();
        let shard_limit = current_shard_limit();
        // Lend complete four-column tiles from unused direct-output staging.
        // Workers without a slot keep the stack path and can still steal work.
        let width = super::block_quantized_matmul::strip_scratch_width(rows, self.k);
        let slot_count = if workspace.is_some()
            && width != 0
            && (0..num_banks).any(|b| rows_metas[b].is_some() && !neon_bank[b] && self.ns[b] >= 4)
        {
            shard_limit.min((rows * self.total_n - staged_elems) / width)
        } else {
            0
        };
        let (staging, quantized_storage): (&mut [f32], &mut [u8]) = if let Some(ws) = workspace {
            let [staging, quantized] = ws_layout.bind(Some(ws))?;
            // SAFETY: both regions are disjoint, exclusively owned for this call,
            // and hold rows * total_n floats and quantized_len bytes. Slot
            // count is bounded by the floats remaining after staged outputs.
            unsafe {
                (
                    init_workspace_f32(staging, staged_elems + width * slot_count),
                    init_workspace_bytes(quantized, quantized_len),
                )
            }
        } else {
            fallback_staging.resize(staged_elems, 0.0);
            fallback_quantized.resize(quantized_len, 0);
            (
                fallback_staging.as_mut_slice(),
                fallback_quantized.as_mut_slice(),
            )
        };
        let (outputs_stage, scratch) = staging.split_at_mut(staged_elems);
        let staging_base = outputs_stage.as_mut_ptr();
        let slots = crate::scoped_scratch::ScratchSlots::new(OP_MULTI, scratch, width, slot_count)?;
        let quantized = QuantizedActivations::new(
            OP_MULTI,
            &self.integer,
            &x,
            rows,
            self.k,
            quantized_storage,
        )?;

        let mut bank_ptrs = [SendMutPtr(std::ptr::null_mut()); MAX_MULTI_BANKS];
        let mut staged_cursor = 0usize;
        for b in 0..num_banks {
            let elems = rows * self.ns[b];
            bank_ptrs[b] = if direct_flags[b] {
                SendMutPtr(outputs[b].data_ptr_mut::<f32>())
            } else {
                // SAFETY: `staged_cursor + elems <= staged_elems` within `staging_base`.
                let ptr = unsafe { staging_base.add(staged_cursor) };
                staged_cursor += elems;
                SendMutPtr(ptr)
            };
        }

        // One bank column strip: float32 banks use the shared FP32 strip,
        // integer banks reuse the operator's quantize-once activation rows.
        let project_tile = |shard: usize, b: usize, col_start: usize, col_len: usize| {
            let ptr = bank_ptrs[b];
            match (self.integer[b], rows_metas[b]) {
                (Some(dot), _) => {
                    let (activations, activation_stride) = quantized.rows(dot.arithmetic());
                    let bank = IntegerBankWeights::new(
                        dot,
                        self.formats[b],
                        &weights[b],
                        rows8_weights[b].as_deref().map(|w| w.as_slice()),
                        self.k,
                        self.ns[b],
                    );
                    // SAFETY: every tile writes exclusively to its
                    // `col_start..col_start + col_len` strip of `bank_ptrs[b]`.
                    unsafe {
                        integer_col_strip(
                            bank,
                            activations,
                            activation_stride,
                            rows,
                            biases[b].as_deref(),
                            col_start,
                            col_len,
                            self.ns[b],
                            col_start,
                            ptr.0,
                        )
                    }
                }
                (None, Some(rows_meta)) => {
                    // SAFETY: Every `(b, col_start, col_len)` tile writes exclusively to
                    // `col_start..col_start + col_len` of `bank_ptrs[b]`, with interior
                    // boundaries aligned to 16 floats (64-byte cache lines).
                    let project = |scratch: &mut [f32]| unsafe {
                        project_col_strip_serial(
                            self.formats[b],
                            rows_meta,
                            &x,
                            rows,
                            false,
                            scratch,
                            biases[b].as_deref(),
                            col_start,
                            col_len,
                            self.ns[b],
                            col_start,
                            ptr.0,
                        )
                    };
                    if shard < slot_count {
                        // SAFETY: joined shards exclusively drain their tiles
                        // in sequence. Serial execution uses slot zero alone.
                        unsafe { slots.with_slot(shard, project) }
                    } else {
                        project(&mut [])
                    }
                }
                (None, None) => unreachable!("float32 banks always have projection rows"),
            }
        };

        #[cfg(target_arch = "aarch64")]
        for b in 0..num_banks {
            if neon_bank[b] {
                let out_slice =
                    unsafe { std::slice::from_raw_parts_mut(bank_ptrs[b].0, rows * self.ns[b]) };
                unsafe {
                    super::block_quantized_matmul::project_q8_0_f32_neon(
                        &weights[b],
                        &x,
                        rows,
                        self.k,
                        self.ns[b],
                        biases[b].as_deref(),
                        out_slice,
                    );
                }
            }
        }

        let remaining_n: usize = (0..num_banks)
            .filter(|&b| !neon_bank[b])
            .map(|b| self.ns[b])
            .sum();
        let chunk_cols = if remaining_n > 0 {
            choose_fused_col_chunk(remaining_n, rows, self.k, shard_limit)
        } else {
            None
        };

        if let Some(tile_width) = chunk_cols {
            let mut tiles = Vec::with_capacity(remaining_n.div_ceil(tile_width) + num_banks);
            for (b, &n_b) in self.ns.iter().enumerate() {
                if neon_bank[b] {
                    continue;
                }
                let mut col = 0usize;
                while col < n_b {
                    let len = (n_b - col).min(tile_width);
                    tiles.push((b, col, len));
                    col += len;
                }
            }
            let failure = crate::scoped_scratch::DispatchFailure::new();
            super::block_quantized_matmul::run_indexed_tiles(
                shard_limit,
                tiles.len(),
                |shard, idx| {
                    let (b, col, len) = tiles[idx];
                    failure.record(project_tile(shard, b, col, len));
                },
            );
            failure.finish()?;
        } else {
            for (b, &n) in self.ns.iter().enumerate() {
                if neon_bank[b] {
                    continue;
                }
                project_tile(0, b, 0, n)?;
            }
        }
        if self.integer.iter().any(Option::is_some) {
            nxrt_ep_api::record_kernel_variant!(
                "block_quantized_fused.multi.integer",
                "per-bank arithmetics [{}] with quantize-once shared activations: rows={rows}, K={}, ns={:?}, formats={:?}, rows8 banks={:?}",
                self.integer
                    .iter()
                    .map(|dot| dot.map_or("float32", |dot| dot.arithmetic().name()))
                    .collect::<Vec<_>>()
                    .join(", "),
                self.k,
                self.ns,
                self.formats,
                rows8_weights
                    .iter()
                    .map(Option::is_some)
                    .collect::<Vec<_>>()
            );
        }
        for b in 0..num_banks {
            if !direct_flags[b] {
                let elems = rows * self.ns[b];
                // SAFETY: `bank_ptrs[b]` points to `elems` initialized floats in `staging_base`.
                let staged_slice = unsafe { std::slice::from_raw_parts(bank_ptrs[b].0, elems) };
                write_dense_f32_narrow(OP_MULTI, &mut outputs[b], staged_slice)?;
            }
        }
        Ok(())
    }
}

impl Kernel for BlockQuantizedMultiMatMulKernel {
    fn shareable_constant_state(&self) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        share_rows8(&self.rows8)
    }

    fn adopt_shareable_constant_state(
        &mut self,
        state: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        adopt_rows8(&mut self.rows8, state)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let Some(a) = inputs.first().filter(|m| m.present) else {
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
        };
        let rows = checked_prefix_rows(OP_MULTI, a.shape, self.k)?;
        let layout = self.workspace_for_rows(rows)?;
        Ok(WorkspacePreparation::Ready(requirement_from_layout(
            &layout,
        )?))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_impl(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        ctx: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.execute_impl(inputs, outputs, ctx.workspace())
    }

    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        self.constant_inputs = constant_inputs.to_vec();
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// 2. BlockQuantizedSwiGLU
// ═════════════════════════════════════════════════════════════════════════════

struct SwiGluConfig {
    k: usize,
    n_ff: usize,
    n: usize,
    has_down: bool,
    formats: Vec<BlockFormat>,
    integer: Vec<Option<IntegerRowDot>>,
}

fn parse_swiglu_config(node: &Node) -> Result<SwiGluConfig> {
    let k = required_positive_attr(node, "K").map_err(|e| op_err(OP_SWIGLU, e))?;
    let n_ff = required_positive_attr(node, "N_ff").map_err(|e| op_err(OP_SWIGLU, e))?;
    let n = required_positive_attr(node, "N").map_err(|e| op_err(OP_SWIGLU, e))?;
    let has_down = match optional_int_attr(node, "has_down").map_err(|e| op_err(OP_SWIGLU, e))? {
        Some(0) => false,
        Some(1) | None => true,
        Some(other) => {
            return Err(op_err(
                OP_SWIGLU,
                format!("attribute 'has_down' must be 0 or 1, got {other}"),
            ));
        }
    };
    if !has_down && n != n_ff {
        return Err(op_err(
            OP_SWIGLU,
            format!("when has_down=0, N ({n}) must equal N_ff ({n_ff})"),
        ));
    }
    let expected_banks = if has_down { 3 } else { 2 };
    let formats = parse_formats_attr(OP_SWIGLU, node, expected_banks)?;
    let (_, arithmetics) = parse_bank_arithmetics(OP_SWIGLU, node, expected_banks)?;
    let integer = bank_integer_dots(OP_SWIGLU, &arithmetics, &formats)?;
    Ok(SwiGluConfig {
        k,
        n_ff,
        n,
        has_down,
        formats,
        integer,
    })
}

pub struct BlockQuantizedSwiGluKernel {
    k: usize,
    n_ff: usize,
    n: usize,
    has_down: bool,
    fmt_gate: BlockFormat,
    fmt_up: BlockFormat,
    fmt_down: Option<BlockFormat>,
    /// Per-bank integer executors `[gate, up, down?]`; `None` = float32 bank.
    integer: Vec<Option<IntegerRowDot>>,
    /// Governed persistent rows8 repack per bank `[gate, up, down?]`.
    rows8: Rows8Banks,
    constant_inputs: Vec<bool>,
}

#[derive(Default)]
pub struct BlockQuantizedSwiGluFactory {
    memory: crate::DerivedWeightMemory,
}

impl BlockQuantizedSwiGluFactory {
    pub(super) fn new(memory: crate::DerivedWeightMemory) -> Self {
        Self { memory }
    }
}

impl KernelFactory for BlockQuantizedSwiGluFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _dtypes: &[DataType],
    ) -> Option<String> {
        parse_swiglu_config(node).err().map(|e| e.to_string())
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(self.build(node)?))
    }
}

impl BlockQuantizedSwiGluFactory {
    fn build(&self, node: &Node) -> Result<BlockQuantizedSwiGluKernel> {
        let cfg = parse_swiglu_config(node)?;
        let dims = [(cfg.k, cfg.n_ff), (cfg.k, cfg.n_ff), (cfg.n_ff, cfg.n)];
        let rows8 = rows8_banks(
            &self.memory,
            &cfg.integer,
            &cfg.formats,
            &dims[..cfg.formats.len()],
        );
        Ok(BlockQuantizedSwiGluKernel {
            k: cfg.k,
            n_ff: cfg.n_ff,
            n: cfg.n,
            has_down: cfg.has_down,
            fmt_gate: cfg.formats[0],
            fmt_up: cfg.formats[1],
            fmt_down: if cfg.has_down {
                Some(cfg.formats[2])
            } else {
                None
            },
            integer: cfg.integer,
            rows8,
            constant_inputs: Vec::new(),
        })
    }
}

impl BlockQuantizedSwiGluKernel {
    /// One quantized region reused sequentially: `x` for gate/up, then the
    /// freshly produced hidden intermediate for an integer down bank.
    fn quantized_bytes(&self, rows: usize) -> Result<usize> {
        let stage1 = quantized_bytes(OP_SWIGLU, &self.integer[..2], rows, self.k)?;
        let down = quantized_bytes(OP_SWIGLU, &self.integer[2..], rows, self.n_ff)?;
        Ok(stage1.max(down))
    }

    fn workspace_for_rows(&self, rows: usize) -> Result<WorkspaceLayout<3>> {
        let hidden_elems = if self.has_down {
            rows.checked_mul(self.n_ff)
                .ok_or_else(|| op_err(OP_SWIGLU, "SwiGLU hidden element count overflow"))?
        } else {
            0
        };
        let out_elems = rows
            .checked_mul(self.n)
            .ok_or_else(|| op_err(OP_SWIGLU, "SwiGLU output element count overflow"))?;
        WorkspaceLayout::new([
            layout_f32(OP_SWIGLU, "hidden", hidden_elems)?,
            layout_f32(OP_SWIGLU, "output_staging", out_elems)?,
            layout_bytes(
                OP_SWIGLU,
                "quantized_activations",
                self.quantized_bytes(rows)?,
            )?,
        ])
    }

    fn execute_impl(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let min_inputs = if self.has_down { 4 } else { 3 };
        check_arity(OP_SWIGLU, inputs, outputs, min_inputs, 7, 1)?;
        if outputs.len() != 1 {
            return Err(op_err(
                OP_SWIGLU,
                format!("expected 1 output, got {}", outputs.len()),
            ));
        }

        let x_view = &inputs[0];
        require_compute_dtype(OP_SWIGLU, "x", x_view.dtype)?;
        require_compute_dtype(OP_SWIGLU, "y", outputs[0].dtype)?;
        if outputs[0].dtype != x_view.dtype {
            return Err(op_err(
                OP_SWIGLU,
                format!(
                    "output dtype {:?} must match x dtype {:?}",
                    outputs[0].dtype, x_view.dtype
                ),
            ));
        }

        let rows = checked_prefix_rows(OP_SWIGLU, x_view.shape, self.k)?;
        nxrt_ep_api::record_kernel_variant_stage!(
            "projection",
            "block_quantized_fused.swiglu",
            "rows={rows}, K={}, Nff={}, N={}, formats={:?}/{:?}/{:?}, arithmetics=[{}]",
            self.k,
            self.n_ff,
            self.n,
            self.fmt_gate,
            self.fmt_up,
            self.fmt_down,
            self.integer
                .iter()
                .map(|dot| dot.map_or("float32", |dot| dot.arithmetic().name()))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let prefix = &x_view.shape[..x_view.shape.len() - 1];
        if outputs[0].shape.len() != x_view.shape.len()
            || &outputs[0].shape[..outputs[0].shape.len() - 1] != prefix
            || outputs[0].shape.last() != Some(&self.n)
        {
            return Err(op_err(
                OP_SWIGLU,
                format!(
                    "output shape {:?} must match prefix {prefix:?} + N={}",
                    outputs[0].shape, self.n
                ),
            ));
        }

        let x = to_dense_f32_widen(OP_SWIGLU, x_view)?;
        let w_gate = require_packed_weight(
            OP_SWIGLU,
            "w_gate",
            &inputs[1],
            self.n_ff,
            self.k,
            self.fmt_gate,
        )?;
        let w_up = require_packed_weight(
            OP_SWIGLU,
            "w_up",
            &inputs[2],
            self.n_ff,
            self.k,
            self.fmt_up,
        )?;
        let w_down = if let Some(fmt_down) = self.fmt_down {
            let view = inputs
                .get(3)
                .filter(|v| !v.is_absent())
                .ok_or_else(|| op_err(OP_SWIGLU, "has_down=1 requires w_down in slot 3"))?;
            Some(require_packed_weight(
                OP_SWIGLU, "w_down", view, self.n, self.n_ff, fmt_down,
            )?)
        } else {
            if inputs.get(3).is_some_and(|v| !v.is_absent()) {
                return Err(op_err(OP_SWIGLU, "has_down=0 forbids w_down in slot 3"));
            }
            None
        };

        let b_gate = read_optional_bias(OP_SWIGLU, "b_gate", inputs, 4, x_view.dtype, self.n_ff)?;
        let b_up = read_optional_bias(OP_SWIGLU, "b_up", inputs, 5, x_view.dtype, self.n_ff)?;
        let b_down = if self.has_down {
            read_optional_bias(OP_SWIGLU, "b_down", inputs, 6, x_view.dtype, self.n)?
        } else {
            if inputs.get(6).is_some_and(|v| !v.is_absent()) {
                return Err(op_err(OP_SWIGLU, "has_down=0 forbids b_down in slot 6"));
            }
            None
        };

        if rows == 0 {
            return write_dense_f32_narrow(OP_SWIGLU, &mut outputs[0], &[]);
        }

        let rows8_gate = resolve_rows8(
            OP_SWIGLU,
            self.rows8[0].as_ref(),
            constant_slot(&self.constant_inputs, 1),
            &inputs[1],
            &w_gate,
        )?;
        let rows8_up = resolve_rows8(
            OP_SWIGLU,
            self.rows8[1].as_ref(),
            constant_slot(&self.constant_inputs, 2),
            &inputs[2],
            &w_up,
        )?;
        let rows8_down = match w_down.as_deref() {
            Some(w_down) => resolve_rows8(
                OP_SWIGLU,
                self.rows8.get(2).and_then(Option::as_ref),
                constant_slot(&self.constant_inputs, 3),
                &inputs[3],
                w_down,
            )?,
            None => None,
        };

        let gate_meta = PackedProjectionRows::new(
            self.fmt_gate,
            &w_gate,
            &x,
            rows,
            self.k,
            self.n_ff,
            b_gate.as_deref(),
        )?;
        let up_meta = PackedProjectionRows::new(
            self.fmt_up,
            &w_up,
            &x,
            rows,
            self.k,
            self.n_ff,
            b_up.as_deref(),
        )?;

        let out_elems = rows * self.n;
        let mut read_ranges = Vec::with_capacity(7);
        read_ranges.push(slice_byte_range(&x));
        read_ranges.push(slice_byte_range(&w_gate));
        read_ranges.push(slice_byte_range(&w_up));
        if let Some(ref wd) = w_down {
            read_ranges.push(slice_byte_range(wd));
        }
        if let Some(ref bg) = b_gate {
            read_ranges.push(slice_byte_range(bg));
        }
        if let Some(ref bu) = b_up {
            read_ranges.push(slice_byte_range(bu));
        }
        if let Some(ref bd) = b_down {
            read_ranges.push(slice_byte_range(bd));
        }
        let direct_out = output_direct_write_eligible(&outputs[0], out_elems, &read_ranges);

        let ws_layout = self.workspace_for_rows(rows)?;
        let hidden_elems = if self.has_down { rows * self.n_ff } else { 0 };
        let quantized_len = self.quantized_bytes(rows)?;
        let mut fallback_hidden = Vec::new();
        let mut fallback_out = Vec::new();
        let mut fallback_quantized = Vec::new();
        // Reuse idle output staging for decoded strips. Both input banks
        // and the down projection run sequentially, with different K.
        let shard_limit = current_shard_limit();
        let width = |k| super::block_quantized_matmul::strip_scratch_width(rows, k);
        let gate_width = if self.integer[..2].iter().any(Option::is_none) {
            width(self.k)
        } else {
            0
        };
        let down_width = if self.has_down && self.integer[2].is_none() {
            width(self.n_ff)
        } else {
            0
        };
        let mut scratch: &mut [f32] = &mut [];
        // Stage 1 writes every element of `hidden_ptr` via raw pointer writes
        // before Stage 2 forms `&[f32]`, and Stage 2 writes every element of
        // `out_ptr` before reading it, avoiding multi-megabyte single-threaded
        // workspace zero-fills on every prefill layer.
        let (hidden_ptr, out_staging_ptr, quantized_storage): (
            *mut f32,
            Option<*mut f32>,
            &mut [u8],
        ) = if let Some(ws) = workspace {
            let [h_reg, o_reg, q_reg] = ws_layout.bind(Some(ws))?;
            let h = if hidden_elems > 0 {
                h_reg.ptr().0.cast::<f32>()
            } else {
                std::ptr::NonNull::<f32>::dangling().as_ptr()
            };
            let o = if direct_out {
                let needed = |w: usize| w * shard_limit.min(out_elems.checked_div(w).unwrap_or(0));
                let len = needed(gate_width).max(needed(down_width));
                // SAFETY: direct output never uses o_reg. Its exclusive
                // extent is out_elems floats, disjoint from h_reg and q_reg.
                scratch = unsafe { init_workspace_f32(o_reg, len) };
                None
            } else if self.has_down && rows == 1 && self.integer.get(2).copied().flatten().is_none()
            {
                // One-row float32 Stage 2 forms `&mut [f32]` on the destination;
                // pre-initialize this single-row staging slice (tiny, O(N)).
                Some(unsafe { init_workspace_f32(o_reg, out_elems) }.as_mut_ptr())
            } else {
                Some(o_reg.ptr().0.cast::<f32>())
            };
            // SAFETY: `q_reg` is disjoint and holds `quantized_len` bytes.
            let q = unsafe { init_workspace_bytes(q_reg, quantized_len) };
            (h, o, q)
        } else {
            if hidden_elems > 0 {
                fallback_hidden.resize(hidden_elems, 0.0);
            }
            if !direct_out {
                fallback_out.resize(out_elems, 0.0);
            }
            fallback_quantized.resize(quantized_len, 0);
            (
                fallback_hidden.as_mut_ptr(),
                (!direct_out).then_some(fallback_out.as_mut_ptr()),
                fallback_quantized.as_mut_slice(),
            )
        };

        let out_ptr = if direct_out {
            outputs[0].data_ptr_mut::<f32>()
        } else {
            out_staging_ptr.unwrap()
        };

        let stage1_dst_ptr = if self.has_down { hidden_ptr } else { out_ptr };
        let stage1_send = SendMutPtr(stage1_dst_ptr);

        // Stage 1: Fused `gate` + `up` + `SiLU(gate) * up` in L1-resident `32 x 64`
        // stack tiles (`24 KiB` total per worker), preserving exact 0-ULP order.
        const ROW_STEP: usize = 32;
        const SUB_COLS: usize = 64; // Multiple of `COL_ALIGN = 16` and `NC = 8`.
        let force_multirow = rows >= 3;
        let gate_int = self.integer[0];
        let up_int = self.integer[1];
        // `x` is quantized once per distinct arithmetic shared by gate and up.
        let x_quant = QuantizedActivations::new(
            OP_SWIGLU,
            &self.integer[..2],
            &x,
            rows,
            self.k,
            &mut *quantized_storage,
        )?;
        let gate_bank = gate_int.map(|dot| {
            IntegerBankWeights::new(
                dot,
                self.fmt_gate,
                &w_gate,
                rows8_gate.as_deref().map(|w| w.as_slice()),
                self.k,
                self.n_ff,
            )
        });
        let up_bank = up_int.map(|dot| {
            IntegerBankWeights::new(
                dot,
                self.fmt_up,
                &w_up,
                rows8_up.as_deref().map(|w| w.as_slice()),
                self.k,
                self.n_ff,
            )
        });
        // Writes one `mr x sub` gate/up tile from float32 or quantized `x` rows.
        let project_tile = |bank: Option<IntegerBankWeights<'_>>,
                            fmt: BlockFormat,
                            meta: PackedProjectionRows,
                            bias: Option<&[f32]>,
                            row_base: usize,
                            mr: usize,
                            c0: usize,
                            sub: usize,
                            tile: *mut f32,
                            scratch: &mut [f32]|
         -> Result<()> {
            match bank {
                Some(bank) => {
                    let (acts, stride) = x_quant.rows(bank.dot.arithmetic());
                    // SAFETY: `tile` holds `mr * sub` floats; row slice starts at `row_base`.
                    unsafe {
                        integer_col_strip(
                            bank,
                            &acts[row_base * stride..],
                            stride,
                            mr,
                            bias,
                            c0,
                            sub,
                            sub,
                            0,
                            tile,
                        )
                    }
                }
                None => {
                    let x_sub = &x[row_base * self.k..(row_base + mr) * self.k];
                    // SAFETY: `tile` holds `mr * sub` floats.
                    unsafe {
                        project_col_strip_serial(
                            fmt,
                            meta,
                            x_sub,
                            mr,
                            force_multirow,
                            scratch,
                            bias,
                            c0,
                            sub,
                            sub,
                            0,
                            tile,
                        )
                    }
                }
            }
        };

        let compute_swiglu_strip_m1 = |col_start: usize, col_len: usize| -> Result<()> {
            let ptr = stage1_send;
            if let (Some(gb), Some(ub)) = (gate_bank, up_bank)
                && let (Some(rg), Some(ru)) = (gb.rows8, ub.rows8)
                && gb.row_bytes == ub.row_bytes
            {
                let (acts, stride) = x_quant.rows(gb.dot.arithmetic());
                if gb.dot.try_swiglu_strip_m1_rows8(
                    ub.dot,
                    gb.packed,
                    rg,
                    ub.packed,
                    ru,
                    gb.row_bytes,
                    self.n_ff,
                    b_gate.as_deref(),
                    b_up.as_deref(),
                    acts,
                    stride,
                    col_start,
                    col_len,
                    ptr.0,
                )? {
                    return Ok(());
                }
            }
            let mut gate_tile = [0.0f32; SUB_COLS];
            let mut up_tile = [0.0f32; SUB_COLS];
            let mut silu_tile = [0.0f32; SUB_COLS];
            let mut c0 = col_start;
            let col_end = col_start + col_len;
            while c0 < col_end {
                let sub = (col_end - c0).min(SUB_COLS);
                project_tile(
                    gate_bank,
                    self.fmt_gate,
                    gate_meta,
                    b_gate.as_deref(),
                    0,
                    1,
                    c0,
                    sub,
                    gate_tile.as_mut_ptr(),
                    &mut [],
                )?;
                project_tile(
                    up_bank,
                    self.fmt_up,
                    up_meta,
                    b_up.as_deref(),
                    0,
                    1,
                    c0,
                    sub,
                    up_tile.as_mut_ptr(),
                    &mut [],
                )?;
                silu_f32_chunk(&gate_tile[..sub], &mut silu_tile[..sub]);
                // SAFETY: Each tile owns disjoint columns `c0..c0 + sub`.
                unsafe {
                    let dst = ptr.0.add(c0);
                    for c in 0..sub {
                        dst.add(c).write(silu_tile[c] * up_tile[c]);
                    }
                }
                c0 += sub;
            }
            Ok(())
        };

        let compute_swiglu_strip_multirow =
            |col_start: usize, col_len: usize, scratch: &mut [f32]| -> Result<()> {
                let mut gate_tile = [0.0f32; ROW_STEP * SUB_COLS];
                let mut up_tile = [0.0f32; ROW_STEP * SUB_COLS];
                let mut silu_tile = [0.0f32; ROW_STEP * SUB_COLS];
                let ptr = stage1_send;

                // Keep each `SUB_COLS`-wide weight strip of `w_gate` and `w_up` L2-resident
                // across all activation rows instead of re-streaming the full column chunk
                // from DRAM on every `ROW_STEP` tile during prefill.
                let mut c0 = col_start;
                let col_end = col_start + col_len;
                while c0 < col_end {
                    let sub = (col_end - c0).min(SUB_COLS);
                    for row_base in (0..rows).step_by(ROW_STEP) {
                        let mr = (rows - row_base).min(ROW_STEP);
                        let tile_elems = mr * sub;
                        // `gate_tile` and `up_tile` each hold `ROW_STEP * SUB_COLS >= mr * sub`.
                        project_tile(
                            gate_bank,
                            self.fmt_gate,
                            gate_meta,
                            b_gate.as_deref(),
                            row_base,
                            mr,
                            c0,
                            sub,
                            gate_tile.as_mut_ptr(),
                            scratch,
                        )?;
                        project_tile(
                            up_bank,
                            self.fmt_up,
                            up_meta,
                            b_up.as_deref(),
                            row_base,
                            mr,
                            c0,
                            sub,
                            up_tile.as_mut_ptr(),
                            scratch,
                        )?;
                        silu_f32_chunk(&gate_tile[..tile_elems], &mut silu_tile[..tile_elems]);
                        for r in 0..mr {
                            let s_row = &silu_tile[r * sub..(r + 1) * sub];
                            let u_row = &up_tile[r * sub..(r + 1) * sub];
                            let row_off = (row_base + r) * self.n_ff + c0;
                            // SAFETY: Each tile owns disjoint columns `c0..c0 + sub`
                            // in every row; raw pointer writes initialize every float
                            // without requiring pre-zeroing.
                            unsafe {
                                let dst = ptr.0.add(row_off);
                                for c in 0..sub {
                                    dst.add(c).write(s_row[c] * u_row[c]);
                                }
                            }
                        }
                    }
                    c0 += sub;
                }
                Ok(())
            };

        run_col_strips(
            self.n_ff,
            rows,
            self.k.saturating_mul(2),
            shard_limit,
            scratch,
            gate_width,
            |start, len, buf| {
                if rows == 1 {
                    compute_swiglu_strip_m1(start, len)
                } else {
                    compute_swiglu_strip_multirow(start, len, buf)
                }
            },
        )?;

        // Stage 2: Optional `down` projection directly from L2-hot `hidden_slice` into `out_ptr`.
        // SAFETY: Stage 1 above completed without error and initialized every
        // element of `0..hidden_elems` in `hidden_ptr`.
        let hidden_slice: &[f32] = if hidden_elems > 0 {
            unsafe { std::slice::from_raw_parts(hidden_ptr, hidden_elems) }
        } else {
            &[]
        };
        // An integer down bank quantizes the freshly produced hidden intermediate.
        if let (Some(fmt_down), Some(w_down_bytes), Some(Some(down_dot))) = (
            self.fmt_down,
            w_down.as_deref(),
            self.integer.get(2).copied(),
        ) {
            project_integer_bank(
                OP_SWIGLU,
                IntegerBankWeights::new(
                    down_dot,
                    fmt_down,
                    w_down_bytes,
                    rows8_down.as_deref().map(|w| w.as_slice()),
                    self.n_ff,
                    self.n,
                ),
                hidden_slice,
                rows,
                self.n_ff,
                b_down.as_deref(),
                quantized_storage,
                SendMutPtr(out_ptr),
                shard_limit,
            )?;
        } else if let (Some(fmt_down), Some(w_down_bytes)) = (self.fmt_down, w_down.as_deref()) {
            let down_meta = PackedProjectionRows::new(
                fmt_down,
                w_down_bytes,
                hidden_slice,
                rows,
                self.n_ff,
                self.n,
                b_down.as_deref(),
            )?;
            let out_send = SendMutPtr(out_ptr);
            run_col_strips(
                self.n,
                rows,
                self.n_ff,
                shard_limit,
                scratch,
                down_width,
                |start, len, buf| {
                    let ptr = out_send;
                    // SAFETY: the dispatch assigns disjoint columns in all rows.
                    unsafe {
                        project_col_strip_serial(
                            fmt_down,
                            down_meta,
                            hidden_slice,
                            rows,
                            false,
                            buf,
                            b_down.as_deref(),
                            start,
                            len,
                            self.n,
                            start,
                            ptr.0,
                        )
                    }
                },
            )?;
        }

        if let Some(staged_ptr) = out_staging_ptr {
            // SAFETY: Stage 1 (when `!has_down`) or Stage 2 (when `has_down`)
            // initialized every element of `0..out_elems` in `staged_ptr`.
            let staged = if out_elems > 0 {
                unsafe { std::slice::from_raw_parts(staged_ptr, out_elems) }
            } else {
                &[]
            };
            write_dense_f32_narrow(OP_SWIGLU, &mut outputs[0], staged)?;
        }
        Ok(())
    }
}

impl Kernel for BlockQuantizedSwiGluKernel {
    fn shareable_constant_state(&self) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        share_rows8(&self.rows8)
    }

    fn adopt_shareable_constant_state(
        &mut self,
        state: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        adopt_rows8(&mut self.rows8, state)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let Some(a) = inputs.first().filter(|m| m.present) else {
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
        };
        let rows = checked_prefix_rows(OP_SWIGLU, a.shape, self.k)?;
        let layout = self.workspace_for_rows(rows)?;
        Ok(WorkspacePreparation::Ready(requirement_from_layout(
            &layout,
        )?))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_impl(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        ctx: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.execute_impl(inputs, outputs, ctx.workspace())
    }

    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        self.constant_inputs = constant_inputs.to_vec();
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// 3. BlockQuantizedShortConv
// ═════════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, PartialEq, Eq)]
enum ShortConvActivation {
    None,
    Silu,
}

struct ShortConvConfig {
    k: usize,
    h: usize,
    n_out: usize,
    conv_kernel: usize,
    pad: usize,
    dilation: usize,
    piece_order: [usize; 3],
    has_out_proj: bool,
    conv_activation: ShortConvActivation,
    formats: Vec<BlockFormat>,
    integer: Vec<Option<IntegerRowDot>>,
}

fn parse_shortconv_config(node: &Node) -> Result<ShortConvConfig> {
    let k = required_positive_attr(node, "K").map_err(|e| op_err(OP_SHORTCONV, e))?;
    let h = required_positive_attr(node, "H").map_err(|e| op_err(OP_SHORTCONV, e))?;
    let n_out = required_positive_attr(node, "N_out").map_err(|e| op_err(OP_SHORTCONV, e))?;
    let conv_kernel =
        required_positive_attr(node, "conv_kernel").map_err(|e| op_err(OP_SHORTCONV, e))?;
    let _three_h = h
        .checked_mul(3)
        .ok_or_else(|| op_err(OP_SHORTCONV, "3 * H overflows usize"))?;

    let has_out_proj =
        match optional_int_attr(node, "has_out_proj").map_err(|e| op_err(OP_SHORTCONV, e))? {
            Some(0) => false,
            Some(1) | None => true,
            Some(other) => {
                return Err(op_err(
                    OP_SHORTCONV,
                    format!("attribute 'has_out_proj' must be 0 or 1, got {other}"),
                ));
            }
        };
    if !has_out_proj && n_out != h {
        return Err(op_err(
            OP_SHORTCONV,
            format!("when has_out_proj=0, N_out ({n_out}) must equal H ({h})"),
        ));
    }

    let order_raw = node
        .attr("piece_order")
        .and_then(Attribute::as_ints)
        .unwrap_or(&[0, 2, 1]);
    let [p0, p1, p2] = order_raw else {
        return Err(op_err(
            OP_SHORTCONV,
            format!(
                "attribute 'piece_order' must have length 3, got {}",
                order_raw.len()
            ),
        ));
    };
    let mut sorted = [*p0, *p1, *p2];
    sorted.sort_unstable();
    if sorted != [0, 1, 2] {
        return Err(op_err(
            OP_SHORTCONV,
            format!(
                "attribute 'piece_order' must be a permutation of [0, 1, 2], got {order_raw:?}"
            ),
        ));
    }
    let piece_order = [*p0 as usize, *p1 as usize, *p2 as usize];

    let raw_dil = optional_int_attr(node, "dilation")
        .map_err(|e| op_err(OP_SHORTCONV, e))?
        .unwrap_or(1);
    let dil = Dilation::from_value(raw_dil).map_err(|d| op_err(OP_SHORTCONV, d))?;
    let pad = dil
        .history_usize(conv_kernel)
        .map_err(|d| op_err(OP_SHORTCONV, d))?;
    let dilation = if conv_kernel == 1 {
        1
    } else {
        dil.value() as usize
    };

    let conv_activation = match node.attr("conv_activation").and_then(Attribute::as_str) {
        None | Some("none") => ShortConvActivation::None,
        Some("silu") | Some("swish") => ShortConvActivation::Silu,
        Some(other) => {
            return Err(op_err(
                OP_SHORTCONV,
                format!(
                    "attribute 'conv_activation' must be 'none', 'silu', or 'swish'; got {other:?}"
                ),
            ));
        }
    };

    let expected_banks = if has_out_proj { 2 } else { 1 };
    let formats = parse_formats_attr(OP_SHORTCONV, node, expected_banks)?;
    let (_, arithmetics) = parse_bank_arithmetics(OP_SHORTCONV, node, expected_banks)?;
    let integer = bank_integer_dots(OP_SHORTCONV, &arithmetics, &formats)?;

    Ok(ShortConvConfig {
        k,
        h,
        n_out,
        conv_kernel,
        pad,
        dilation,
        piece_order,
        has_out_proj,
        conv_activation,
        formats,
        integer,
    })
}

pub struct BlockQuantizedShortConvKernel {
    k: usize,
    h: usize,
    n_out: usize,
    conv_kernel: usize,
    pad: usize,
    dilation: usize,
    piece_order: [usize; 3],
    has_out_proj: bool,
    conv_activation: ShortConvActivation,
    fmt_in: BlockFormat,
    fmt_out: Option<BlockFormat>,
    /// Per-bank integer executors `[in, out?]`; `None` = float32 bank. The
    /// depthwise conv and recurrent state always stay float32.
    integer: Vec<Option<IntegerRowDot>>,
    /// Governed persistent rows8 repack per bank `[in, out?]`.
    rows8: Rows8Banks,
    constant_inputs: Vec<bool>,
}

#[derive(Default)]
pub struct BlockQuantizedShortConvFactory {
    memory: crate::DerivedWeightMemory,
}

impl BlockQuantizedShortConvFactory {
    pub(super) fn new(memory: crate::DerivedWeightMemory) -> Self {
        Self { memory }
    }
}

impl KernelFactory for BlockQuantizedShortConvFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _dtypes: &[DataType],
    ) -> Option<String> {
        parse_shortconv_config(node).err().map(|e| e.to_string())
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(self.build(node)?))
    }
}

impl BlockQuantizedShortConvFactory {
    fn build(&self, node: &Node) -> Result<BlockQuantizedShortConvKernel> {
        let cfg = parse_shortconv_config(node)?;
        let three_h = cfg
            .h
            .checked_mul(3)
            .ok_or_else(|| op_err(OP_SHORTCONV, "3 * H overflows usize"))?;
        let dims = [(cfg.k, three_h), (cfg.h, cfg.n_out)];
        let rows8 = rows8_banks(
            &self.memory,
            &cfg.integer,
            &cfg.formats,
            &dims[..cfg.formats.len()],
        );
        Ok(BlockQuantizedShortConvKernel {
            k: cfg.k,
            h: cfg.h,
            n_out: cfg.n_out,
            conv_kernel: cfg.conv_kernel,
            pad: cfg.pad,
            dilation: cfg.dilation,
            piece_order: cfg.piece_order,
            has_out_proj: cfg.has_out_proj,
            conv_activation: cfg.conv_activation,
            fmt_in: cfg.formats[0],
            fmt_out: if cfg.has_out_proj {
                Some(cfg.formats[1])
            } else {
                None
            },
            integer: cfg.integer,
            rows8,
            constant_inputs: Vec::new(),
        })
    }
}

impl BlockQuantizedShortConvKernel {
    /// One quantized region reused sequentially: `x` for the in projection,
    /// then the freshly produced gated intermediate for an integer out bank.
    fn quantized_bytes(&self, rows: usize) -> Result<usize> {
        let input = quantized_bytes(OP_SHORTCONV, &self.integer[..1], rows, self.k)?;
        let out = quantized_bytes(OP_SHORTCONV, &self.integer[1..], rows, self.h)?;
        Ok(input.max(out))
    }

    fn workspace_for_batch_seq(&self, batch: usize, seq_len: usize) -> Result<WorkspaceLayout<5>> {
        let rows = batch
            .checked_mul(seq_len)
            .ok_or_else(|| op_err(OP_SHORTCONV, "batch * seq_len overflow"))?;
        let three_h = self.h * 3;
        let bcx_elems = rows
            .checked_mul(three_h)
            .ok_or_else(|| op_err(OP_SHORTCONV, "bcx workspace overflow"))?;
        let gated_elems = if self.has_out_proj {
            rows.checked_mul(self.h)
                .ok_or_else(|| op_err(OP_SHORTCONV, "gated workspace overflow"))?
        } else {
            0
        };
        let out_elems = rows
            .checked_mul(self.n_out)
            .ok_or_else(|| op_err(OP_SHORTCONV, "output workspace overflow"))?;
        let state_elems = batch
            .checked_mul(self.h)
            .and_then(|bh| bh.checked_mul(self.pad))
            .ok_or_else(|| op_err(OP_SHORTCONV, "state workspace overflow"))?;

        WorkspaceLayout::new([
            layout_f32(OP_SHORTCONV, "bcx", bcx_elems)?,
            layout_f32(OP_SHORTCONV, "gated", gated_elems)?,
            layout_f32(OP_SHORTCONV, "y_staging", out_elems)?,
            layout_f32(OP_SHORTCONV, "present_staging", state_elems)?,
            layout_bytes(
                OP_SHORTCONV,
                "quantized_activations",
                self.quantized_bytes(rows)?,
            )?,
        ])
    }

    fn execute_impl(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let min_inputs = if self.has_out_proj { 5 } else { 3 };
        check_arity(OP_SHORTCONV, inputs, outputs, min_inputs, 8, 1)?;
        if outputs.len() > 2 {
            return Err(op_err(
                OP_SHORTCONV,
                format!("expected 1 or 2 outputs, got {}", outputs.len()),
            ));
        }

        let x_view = &inputs[0];
        require_compute_dtype(OP_SHORTCONV, "x", x_view.dtype)?;
        if x_view.shape.len() != 3 || x_view.shape[2] != self.k {
            return Err(op_err(
                OP_SHORTCONV,
                format!(
                    "x must have rank-3 shape [B, S, K={}], got {:?}",
                    self.k, x_view.shape
                ),
            ));
        }
        let (batch, seq_len) = (x_view.shape[0], x_view.shape[1]);
        if seq_len.checked_add(self.pad).is_none() {
            return Err(op_err(OP_SHORTCONV, "seq_len + pad overflows usize"));
        }

        require_compute_dtype(OP_SHORTCONV, "y", outputs[0].dtype)?;
        if outputs[0].dtype != x_view.dtype {
            return Err(op_err(
                OP_SHORTCONV,
                format!(
                    "y dtype {:?} must match x dtype {:?}",
                    outputs[0].dtype, x_view.dtype
                ),
            ));
        }
        if outputs[0].shape != [batch, seq_len, self.n_out] {
            return Err(op_err(
                OP_SHORTCONV,
                format!(
                    "y must have shape [{batch}, {seq_len}, {}], got {:?}",
                    self.n_out, outputs[0].shape
                ),
            ));
        }

        let present_shape = [batch, self.h, self.pad];
        let want_present = outputs.get(1).is_some_and(|o| !o.is_absent());
        if want_present {
            require_compute_dtype(OP_SHORTCONV, "present_state", outputs[1].dtype)?;
            if outputs[1].shape != present_shape {
                return Err(op_err(
                    OP_SHORTCONV,
                    format!(
                        "present_state must have shape {present_shape:?}, got {:?}",
                        outputs[1].shape
                    ),
                ));
            }
        }

        let three_h = 3 * self.h;
        let x = to_dense_f32_widen(OP_SHORTCONV, x_view)?;
        let w_in = require_packed_weight(
            OP_SHORTCONV,
            "w_in",
            &inputs[1],
            three_h,
            self.k,
            self.fmt_in,
        )?;

        let conv_w_view = &inputs[2];
        require_compute_dtype(OP_SHORTCONV, "conv_w", conv_w_view.dtype)?;
        let valid_conv_shape = conv_w_view.shape == [self.h, 1, self.conv_kernel]
            || conv_w_view.shape == [self.h, self.conv_kernel];
        if !valid_conv_shape {
            return Err(op_err(
                OP_SHORTCONV,
                format!(
                    "conv_w must have shape [{}, 1, {}] or [{}, {}], got {:?}",
                    self.h, self.conv_kernel, self.h, self.conv_kernel, conv_w_view.shape
                ),
            ));
        }
        let conv_w = to_dense_f32_widen(OP_SHORTCONV, conv_w_view)?;

        let past_state = if let Some(sv) = inputs.get(3).filter(|v| !v.is_absent()) {
            require_compute_dtype(OP_SHORTCONV, "past_state", sv.dtype)?;
            if sv.shape != present_shape {
                return Err(op_err(
                    OP_SHORTCONV,
                    format!(
                        "past_state must have shape {present_shape:?}, got {:?}",
                        sv.shape
                    ),
                ));
            }
            Some(to_dense_f32_widen(OP_SHORTCONV, sv)?)
        } else {
            None
        };

        let w_out = if let Some(fmt_out) = self.fmt_out {
            let view = inputs
                .get(4)
                .filter(|v| !v.is_absent())
                .ok_or_else(|| op_err(OP_SHORTCONV, "has_out_proj=1 requires w_out in slot 4"))?;
            Some(require_packed_weight(
                OP_SHORTCONV,
                "w_out",
                view,
                self.n_out,
                self.h,
                fmt_out,
            )?)
        } else {
            if inputs.get(4).is_some_and(|v| !v.is_absent()) {
                return Err(op_err(
                    OP_SHORTCONV,
                    "has_out_proj=0 forbids w_out in slot 4",
                ));
            }
            None
        };

        let b_in = read_optional_bias(OP_SHORTCONV, "b_in", inputs, 5, x_view.dtype, three_h)?;
        let b_conv = if let Some(bv) = inputs.get(6).filter(|v| !v.is_absent()) {
            require_compute_dtype(OP_SHORTCONV, "b_conv", bv.dtype)?;
            if bv.shape != [self.h] {
                return Err(op_err(
                    OP_SHORTCONV,
                    format!("b_conv must have shape [{}], got {:?}", self.h, bv.shape),
                ));
            }
            Some(to_dense_f32_widen(OP_SHORTCONV, bv)?)
        } else {
            None
        };
        let b_out = if self.has_out_proj {
            read_optional_bias(OP_SHORTCONV, "b_out", inputs, 7, x_view.dtype, self.n_out)?
        } else {
            if inputs.get(7).is_some_and(|v| !v.is_absent()) {
                return Err(op_err(
                    OP_SHORTCONV,
                    "has_out_proj=0 forbids b_out in slot 7",
                ));
            }
            None
        };

        let rows = batch * seq_len;
        let state_elems = batch * self.h * self.pad;
        if batch == 0 {
            write_dense_f32_narrow(OP_SHORTCONV, &mut outputs[0], &[])?;
            if want_present {
                write_dense_f32_narrow(OP_SHORTCONV, &mut outputs[1], &[])?;
            }
            return Ok(());
        }
        if seq_len == 0 {
            write_dense_f32_narrow(OP_SHORTCONV, &mut outputs[0], &[])?;
            if want_present {
                if let Some(ref st) = past_state {
                    write_dense_f32_narrow(OP_SHORTCONV, &mut outputs[1], st)?;
                } else {
                    let zeros = vec![0.0f32; state_elems];
                    write_dense_f32_narrow(OP_SHORTCONV, &mut outputs[1], &zeros)?;
                }
            }
            return Ok(());
        }

        let rows8_in = resolve_rows8(
            OP_SHORTCONV,
            self.rows8[0].as_ref(),
            constant_slot(&self.constant_inputs, 1),
            &inputs[1],
            &w_in,
        )?;
        let rows8_out = match w_out.as_deref() {
            Some(w_out) => resolve_rows8(
                OP_SHORTCONV,
                self.rows8.get(1).and_then(Option::as_ref),
                constant_slot(&self.constant_inputs, 4),
                &inputs[4],
                w_out,
            )?,
            None => None,
        };

        let mut read_ranges = Vec::with_capacity(8);
        read_ranges.push(slice_byte_range(&x));
        read_ranges.push(slice_byte_range(&w_in));
        read_ranges.push(slice_byte_range(&conv_w));
        if let Some(ref st) = past_state {
            read_ranges.push(slice_byte_range(st));
        }
        if let Some(ref wo) = w_out {
            read_ranges.push(slice_byte_range(wo));
        }
        if let Some(ref bi) = b_in {
            read_ranges.push(slice_byte_range(bi));
        }
        if let Some(ref bc) = b_conv {
            read_ranges.push(slice_byte_range(bc));
        }
        if let Some(ref bo) = b_out {
            read_ranges.push(slice_byte_range(bo));
        }

        let (primary_outs, present_outs) = outputs.split_at_mut(1);
        let out_elems = rows * self.n_out;
        let direct_y = output_direct_write_eligible(&primary_outs[0], out_elems, &read_ranges);
        let direct_present = want_present
            && state_elems != 0
            && output_direct_write_eligible(&present_outs[0], state_elems, &read_ranges);

        let ws_layout = self.workspace_for_batch_seq(batch, seq_len)?;
        let bcx_elems = rows * three_h;
        let gated_elems = if self.has_out_proj { rows * self.h } else { 0 };

        let mut fb_bcx = Vec::new();
        let mut fb_gated = Vec::new();
        let mut fb_y = Vec::new();
        let mut fb_present = Vec::new();
        let quantized_len = self.quantized_bytes(rows)?;
        let mut fb_quantized = Vec::new();

        // Step 1 initializes every element of `bcx_ptr` and Step 2 initializes
        // every element of `gated_ptr` via raw-pointer writes before forming
        // `&[f32]`, avoiding multi-megabyte single-threaded workspace zero-fills
        // on every prefill layer. One-row float32 projection paths still form
        // `&mut [f32]` on their destination, so pre-zero those tiny 1-row regions.
        let (bcx_ptr, gated_ptr, y_staging_ptr, present_staging_opt, quantized_storage): (
            *mut f32,
            *mut f32,
            Option<*mut f32>,
            Option<&mut [f32]>,
            &mut [u8],
        ) = if let Some(ws) = workspace {
            let [r_bcx, r_gated, r_y, r_pres, r_quant] = ws_layout.bind(Some(ws))?;
            // SAFETY: `WorkspaceLayout::bind` guarantees disjoint aligned regions.
            let bcx = if bcx_elems == 0 {
                std::ptr::NonNull::<f32>::dangling().as_ptr()
            } else if rows == 1 && self.integer[0].is_none() {
                unsafe { init_workspace_f32(r_bcx, bcx_elems) }.as_mut_ptr()
            } else {
                r_bcx.ptr().0.cast::<f32>()
            };
            let gated = if gated_elems == 0 {
                std::ptr::NonNull::<f32>::dangling().as_ptr()
            } else {
                r_gated.ptr().0.cast::<f32>()
            };
            let y_st = if direct_y {
                None
            } else if self.has_out_proj
                && rows == 1
                && self.integer.get(1).copied().flatten().is_none()
            {
                Some(unsafe { init_workspace_f32(r_y, out_elems) }.as_mut_ptr())
            } else {
                Some(r_y.ptr().0.cast::<f32>())
            };
            let p_st = if want_present && !direct_present && state_elems > 0 {
                Some(unsafe { init_workspace_f32(r_pres, state_elems) })
            } else {
                None
            };
            // SAFETY: `r_quant` is disjoint and holds `quantized_len` bytes.
            let quant = unsafe { init_workspace_bytes(r_quant, quantized_len) };
            (bcx, gated, y_st, p_st, quant)
        } else {
            fb_bcx.resize(bcx_elems, 0.0);
            if gated_elems > 0 {
                fb_gated.resize(gated_elems, 0.0);
            }
            if !direct_y {
                fb_y.resize(out_elems, 0.0);
            }
            if want_present && !direct_present && state_elems > 0 {
                fb_present.resize(state_elems, 0.0);
            }
            fb_quantized.resize(quantized_len, 0);
            (
                fb_bcx.as_mut_ptr(),
                fb_gated.as_mut_ptr(),
                (!direct_y).then_some(fb_y.as_mut_ptr()),
                (want_present && !direct_present && state_elems > 0)
                    .then_some(fb_present.as_mut_slice()),
                fb_quantized.as_mut_slice(),
            )
        };

        let y_ptr = if direct_y {
            primary_outs[0].data_ptr_mut::<f32>()
        } else {
            y_staging_ptr.unwrap()
        };
        let present_ptr: Option<SendMutPtr> = if !want_present || state_elems == 0 {
            None
        } else if direct_present {
            Some(SendMutPtr(present_outs[0].data_ptr_mut::<f32>()))
        } else {
            Some(SendMutPtr(
                present_staging_opt.as_ref().unwrap().as_ptr().cast_mut(),
            ))
        };

        let shard_limit = current_shard_limit();

        // Step 1: Project `x [rows, K] -> bcx_ptr [rows, 3*H]` via bounded tiles.
        let in_meta = PackedProjectionRows::new(
            self.fmt_in,
            &w_in,
            &x,
            rows,
            self.k,
            three_h,
            b_in.as_deref(),
        )?;
        let bcx_send = SendMutPtr(bcx_ptr);
        if let Some(in_dot) = self.integer[0] {
            project_integer_bank(
                OP_SHORTCONV,
                IntegerBankWeights::new(
                    in_dot,
                    self.fmt_in,
                    &w_in,
                    rows8_in.as_deref().map(|w| w.as_slice()),
                    self.k,
                    three_h,
                ),
                &x,
                rows,
                self.k,
                b_in.as_deref(),
                &mut *quantized_storage,
                bcx_send,
                shard_limit,
            )?;
        } else if let Some(chunk_cols) = choose_fused_col_chunk(three_h, rows, self.k, shard_limit)
        {
            let num_tiles = three_h.div_ceil(chunk_cols);
            let err_slot = std::sync::Mutex::new(None::<EpError>);
            run_bounded_fused_tiles(shard_limit, num_tiles, |idx| {
                let ptr = bcx_send;
                let col_start = idx * chunk_cols;
                let col_len = (three_h - col_start).min(chunk_cols);
                // SAFETY: Disjoint 16-col-aligned strips in `bcx_slice`.
                let res = unsafe {
                    project_col_strip_serial(
                        self.fmt_in,
                        in_meta,
                        &x,
                        rows,
                        false,
                        &mut [],
                        b_in.as_deref(),
                        col_start,
                        col_len,
                        three_h,
                        col_start,
                        ptr.0,
                    )
                };
                if let Err(e) = res {
                    let mut guard = err_slot.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(e);
                    }
                }
            });
            if let Some(e) = err_slot.into_inner().unwrap() {
                return Err(e);
            }
        } else {
            // SAFETY: `bcx_ptr` owns `rows * three_h` floats.
            unsafe {
                project_col_strip_serial(
                    self.fmt_in,
                    in_meta,
                    &x,
                    rows,
                    false,
                    &mut [],
                    b_in.as_deref(),
                    0,
                    three_h,
                    three_h,
                    0,
                    bcx_ptr,
                )?;
            }
        }

        // Step 2: Fused pre-gate (`pre_a * pre_b`), causal depthwise 1-D conv,
        // `present_state` update, and post-gate (`post * conv`) directly in `[B, S, H]`
        // row-major layout without materializing transposed `[B, H, S]` tensors.
        let pre_a_off = self.piece_order[0] * self.h;
        let pre_b_off = self.piece_order[1] * self.h;
        let post_off = self.piece_order[2] * self.h;
        let gated_dst_ptr = if self.has_out_proj { gated_ptr } else { y_ptr };
        let gated_send = SendMutPtr(gated_dst_ptr);
        // SAFETY: Step 1 completed without error and initialized all `bcx_elems`.
        let bcx_ref: &[f32] = if bcx_elems > 0 {
            unsafe { std::slice::from_raw_parts(bcx_ptr, bcx_elems) }
        } else {
            &[]
        };
        let past_ref = past_state.as_deref();
        let b_conv_ref = b_conv.as_deref();
        let pad = self.pad;
        let k_conv = self.conv_kernel;
        let dil = self.dilation;
        let conv_act = self.conv_activation;
        let h = self.h;

        let process_channel_strip = |b_idx: usize, c_start: usize, c_len: usize| {
            let gated_ptr = gated_send;
            let pres_ptr_opt = present_ptr;
            let mut stack_bx = [0.0f32; 256];
            let mut stack_conv = [0.0f32; 256];
            let mut heap_bx = Vec::new();
            let mut heap_conv = Vec::new();
            let (bx_buf, conv_buf): (&mut [f32], &mut [f32]) = if seq_len <= 256 {
                (&mut stack_bx[..seq_len], &mut stack_conv[..seq_len])
            } else {
                heap_bx.resize(seq_len, 0.0);
                heap_conv.resize(seq_len, 0.0);
                (heap_bx.as_mut_slice(), heap_conv.as_mut_slice())
            };

            for c in c_start..(c_start + c_len) {
                let w_row = &conv_w[c * k_conv..(c + 1) * k_conv];
                let bias_c = b_conv_ref.map_or(0.0, |bv| bv[c]);
                let state_row = past_ref.map(|sv| {
                    let st_off = (b_idx * h + c) * pad;
                    &sv[st_off..st_off + pad]
                });

                if seq_len == 1 {
                    let bcx_row = &bcx_ref[b_idx * three_h..(b_idx + 1) * three_h];
                    let bx_0 = bcx_row[pre_a_off + c] * bcx_row[pre_b_off + c];
                    let post_0 = bcx_row[post_off + c];

                    let mut acc = bias_c;
                    if dil == 1 {
                        for (k_i, &w_val) in w_row[..pad].iter().enumerate() {
                            acc += w_val * state_row.map_or(0.0, |s| s[k_i]);
                        }
                        acc += w_row[pad] * bx_0;
                    } else {
                        for (k_i, &w_val) in w_row.iter().enumerate() {
                            let pos = k_i * dil;
                            let val = if pos < pad {
                                state_row.map_or(0.0, |s| s[pos])
                            } else {
                                bx_0
                            };
                            acc += w_val * val;
                        }
                    }

                    let conv_val = if conv_act == ShortConvActivation::Silu {
                        let mut out_s = [0.0f32; 1];
                        silu_f32_chunk(&[acc], &mut out_s);
                        out_s[0]
                    } else {
                        acc
                    };

                    if let Some(pres_ptr) = pres_ptr_opt {
                        let st_off = (b_idx * h + c) * pad;
                        // SAFETY: Disjoint `(b_idx, c)` channel slice in `present_ptr`.
                        let pres_row =
                            unsafe { std::slice::from_raw_parts_mut(pres_ptr.0.add(st_off), pad) };
                        for (slot, src) in pres_row[..pad - 1].iter_mut().zip(1..pad) {
                            *slot = state_row.map_or(0.0, |s| s[src]);
                        }
                        pres_row[pad - 1] = bx_0;
                    }

                    // SAFETY: Disjoint `(b_idx, c)` element in `gated_ptr`.
                    unsafe {
                        gated_ptr.0.add(b_idx * h + c).write(post_0 * conv_val);
                    }
                } else {
                    for (t, bx_slot) in bx_buf.iter_mut().enumerate() {
                        let bcx_row = &bcx_ref
                            [(b_idx * seq_len + t) * three_h..(b_idx * seq_len + t + 1) * three_h];
                        *bx_slot = bcx_row[pre_a_off + c] * bcx_row[pre_b_off + c];
                    }

                    if dil == 1 {
                        for (t, out_t) in conv_buf.iter_mut().enumerate() {
                            let mut acc = bias_c;
                            for (k_i, &w_val) in w_row.iter().enumerate() {
                                let pos = t + k_i;
                                let val = if pos < pad {
                                    state_row.map_or(0.0, |s| s[pos])
                                } else {
                                    bx_buf[pos - pad]
                                };
                                acc += w_val * val;
                            }
                            *out_t = acc;
                        }
                    } else {
                        for (t, out_t) in conv_buf.iter_mut().enumerate() {
                            let mut acc = bias_c;
                            for (k_i, &w_val) in w_row.iter().enumerate() {
                                let pos = t + k_i * dil;
                                let val = if pos < pad {
                                    state_row.map_or(0.0, |s| s[pos])
                                } else {
                                    bx_buf[pos - pad]
                                };
                                acc += w_val * val;
                            }
                            *out_t = acc;
                        }
                    }

                    if conv_act == ShortConvActivation::Silu {
                        let mut act_tmp = [0.0f32; 256];
                        for sub in conv_buf.chunks_mut(256) {
                            let n = sub.len();
                            act_tmp[..n].copy_from_slice(sub);
                            silu_f32_chunk(&act_tmp[..n], sub);
                        }
                    }

                    if let Some(pres_ptr) = pres_ptr_opt {
                        let st_off = (b_idx * h + c) * pad;
                        // SAFETY: Disjoint `(b_idx, c)` channel slice in `present_ptr`.
                        let pres_row =
                            unsafe { std::slice::from_raw_parts_mut(pres_ptr.0.add(st_off), pad) };
                        for (p, slot) in pres_row.iter_mut().enumerate() {
                            let pos = seq_len + p;
                            *slot = if pos < pad {
                                state_row.map_or(0.0, |s| s[pos])
                            } else {
                                bx_buf[pos - pad]
                            };
                        }
                    }

                    for (t, &conv_val) in conv_buf.iter().enumerate() {
                        let post_t = bcx_ref[(b_idx * seq_len + t) * three_h + post_off + c];
                        // SAFETY: Each strip owns disjoint channels `c_start..c_start + c_len`
                        // aligned to 64 floats (256B = 4 cache lines) across every `(b_idx, t)`.
                        unsafe {
                            gated_ptr
                                .0
                                .add((b_idx * seq_len + t) * h + c)
                                .write(post_t * conv_val);
                        }
                    }
                }
            }
        };

        const CHAN_TILE: usize = 64; // 256B cache-line-aligned channel tile.
        let chan_tiles_per_batch = h.div_ceil(CHAN_TILE);
        let total_chan_tiles = batch * chan_tiles_per_batch;
        let conv_work = rows.saturating_mul(h).saturating_mul(k_conv + 4);
        if shard_limit > 1 && total_chan_tiles > 1 && conv_work >= 8_192 {
            run_bounded_fused_tiles(shard_limit, total_chan_tiles, |tile_idx| {
                let b_idx = tile_idx / chan_tiles_per_batch;
                let c_tile = tile_idx % chan_tiles_per_batch;
                let c_start = c_tile * CHAN_TILE;
                let c_len = (h - c_start).min(CHAN_TILE);
                process_channel_strip(b_idx, c_start, c_len);
            });
        } else {
            for b_idx in 0..batch {
                process_channel_strip(b_idx, 0, h);
            }
        }

        // Step 3: Optional packed `out_proj` from L2-hot `gated_slice [rows, H]` into `y_ptr`.
        // SAFETY: Step 2 completed and initialized all `gated_elems` in `gated_ptr`.
        let gated_slice: &[f32] = if gated_elems > 0 {
            unsafe { std::slice::from_raw_parts(gated_ptr, gated_elems) }
        } else {
            &[]
        };
        // An integer out bank quantizes the freshly gated intermediate after step 2.
        if let (Some(fmt_out), Some(w_out_bytes), Some(Some(out_dot))) =
            (self.fmt_out, w_out.as_deref(), self.integer.get(1).copied())
        {
            project_integer_bank(
                OP_SHORTCONV,
                IntegerBankWeights::new(
                    out_dot,
                    fmt_out,
                    w_out_bytes,
                    rows8_out.as_deref().map(|w| w.as_slice()),
                    self.h,
                    self.n_out,
                ),
                gated_slice,
                rows,
                self.h,
                b_out.as_deref(),
                quantized_storage,
                SendMutPtr(y_ptr),
                shard_limit,
            )?;
        } else if let (Some(fmt_out), Some(w_out_bytes)) = (self.fmt_out, w_out.as_deref()) {
            let out_meta = PackedProjectionRows::new(
                fmt_out,
                w_out_bytes,
                gated_slice,
                rows,
                self.h,
                self.n_out,
                b_out.as_deref(),
            )?;
            let y_send = SendMutPtr(y_ptr);
            if let Some(chunk_cols) = choose_fused_col_chunk(self.n_out, rows, self.h, shard_limit)
            {
                let num_tiles = self.n_out.div_ceil(chunk_cols);
                let err_slot = std::sync::Mutex::new(None::<EpError>);
                run_bounded_fused_tiles(shard_limit, num_tiles, |idx| {
                    let ptr = y_send;
                    let col_start = idx * chunk_cols;
                    let col_len = (self.n_out - col_start).min(chunk_cols);
                    // SAFETY: Disjoint 16-col-aligned strips in `y_ptr`.
                    let res = unsafe {
                        project_col_strip_serial(
                            fmt_out,
                            out_meta,
                            gated_slice,
                            rows,
                            false,
                            &mut [],
                            b_out.as_deref(),
                            col_start,
                            col_len,
                            self.n_out,
                            col_start,
                            ptr.0,
                        )
                    };
                    if let Err(e) = res {
                        let mut guard = err_slot.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                    }
                });
                if let Some(e) = err_slot.into_inner().unwrap() {
                    return Err(e);
                }
            } else {
                // SAFETY: `y_ptr` owns `rows * self.n_out` floats.
                unsafe {
                    project_col_strip_serial(
                        fmt_out,
                        out_meta,
                        gated_slice,
                        rows,
                        false,
                        &mut [],
                        b_out.as_deref(),
                        0,
                        self.n_out,
                        self.n_out,
                        0,
                        y_ptr,
                    )?;
                }
            }
        }

        if let Some(y_staged_ptr) = y_staging_ptr {
            // SAFETY: Step 2 (when `!has_out_proj`) or Step 3 (when `has_out_proj`)
            // initialized every element of `0..out_elems` in `y_staged_ptr`.
            let y_staged = if out_elems > 0 {
                unsafe { std::slice::from_raw_parts(y_staged_ptr, out_elems) }
            } else {
                &[]
            };
            write_dense_f32_narrow(OP_SHORTCONV, &mut primary_outs[0], y_staged)?;
        }
        if want_present {
            if state_elems == 0 {
                write_dense_f32_narrow(OP_SHORTCONV, &mut present_outs[0], &[])?;
            } else if let Some(p_staged) = present_staging_opt {
                write_dense_f32_narrow(OP_SHORTCONV, &mut present_outs[0], p_staged)?;
            }
        }
        Ok(())
    }
}

impl Kernel for BlockQuantizedShortConvKernel {
    fn shareable_constant_state(&self) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        share_rows8(&self.rows8)
    }

    fn adopt_shareable_constant_state(
        &mut self,
        state: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        adopt_rows8(&mut self.rows8, state)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let Some(a) = inputs.first().filter(|m| m.present) else {
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
        };
        if a.shape.len() != 3 || a.shape[2] != self.k {
            return Err(op_err(
                OP_SHORTCONV,
                format!(
                    "x workspace metadata shape {:?} must be [B, S, K={}]",
                    a.shape, self.k
                ),
            ));
        }
        let layout = self.workspace_for_batch_seq(a.shape[0], a.shape[1])?;
        Ok(WorkspacePreparation::Ready(requirement_from_layout(
            &layout,
        )?))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_impl(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        ctx: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.execute_impl(inputs, outputs, ctx.workspace())
    }

    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        self.constant_inputs = constant_inputs.to_vec();
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use nxrt_ep_api::KernelFactory;
    use nxrt_ir::dequantize_packed::Format;
    use nxrt_ir::{Attribute, DataType, Node, RUNTIME_DOMAIN};

    use super::*;
    use crate::kernels::activations::silu_f32_slice;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn rand_f32(len: usize, seed: u64) -> Vec<f32> {
        let mut st = seed;
        (0..len)
            .map(|_| {
                let bits = (splitmix64(&mut st) >> 40) as i32 - (1 << 23);
                (bits as f32) * (1.0 / (1 << 22) as f32)
            })
            .collect()
    }

    fn rand_packed(fmt: BlockFormat, k: usize, n: usize, seed: u64) -> Vec<u8> {
        let mut st = seed;
        let blocks = k.div_ceil(fmt.qk());
        let bbytes = fmt.block_bytes();
        let mut out = vec![0u8; n * blocks * bbytes];
        for b in 0..(n * blocks) {
            let chunk = &mut out[b * bbytes..(b + 1) * bbytes];
            for byte in chunk.iter_mut() {
                *byte = (splitmix64(&mut st) & 0xFF) as u8;
            }
            // Format-aware finite f16 scale headers around `0x2c00` (~0.03125) so all
            // F32/F16/BF16 numerical outputs stay strictly finite without f16 overflow.
            let h0 = 0x2C00u16.wrapping_add((splitmix64(&mut st) & 0x03FF) as u16);
            let h1 = 0x2800u16.wrapping_add((splitmix64(&mut st) & 0x03FF) as u16);
            match fmt {
                BlockFormat::Q6K | BlockFormat::Onnx(Format::Q6K) => {
                    chunk[208..210].copy_from_slice(&h0.to_le_bytes());
                }
                BlockFormat::Onnx(Format::Q4K)
                | BlockFormat::Q5K
                | BlockFormat::Onnx(Format::Q5K)
                | BlockFormat::Onnx(Format::Q4_1)
                | BlockFormat::Onnx(Format::Q5_1) => {
                    chunk[0..2].copy_from_slice(&h0.to_le_bytes());
                    chunk[2..4].copy_from_slice(&h1.to_le_bytes());
                }
                BlockFormat::Onnx(Format::Q2K) => {
                    chunk[80..82].copy_from_slice(&h0.to_le_bytes());
                    chunk[82..84].copy_from_slice(&h1.to_le_bytes());
                }
                BlockFormat::Onnx(Format::Q3K) => {
                    chunk[108..110].copy_from_slice(&h0.to_le_bytes());
                }
                _ => {
                    chunk[0..2].copy_from_slice(&h0.to_le_bytes());
                }
            }
        }
        out
    }

    fn ref_project(
        fmt: BlockFormat,
        packed: &[u8],
        x: &[f32],
        rows: usize,
        k: usize,
        n: usize,
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        let meta = PackedProjectionRows::new(fmt, packed, x, rows, k, n, bias).unwrap();
        let mut out = vec![0.0f32; rows * n];
        unsafe {
            project_col_strip_serial(
                fmt,
                meta,
                x,
                rows,
                false,
                &mut [],
                bias,
                0,
                n,
                n,
                0,
                out.as_mut_ptr(),
            )
            .unwrap();
        }
        out
    }

    fn make_node(op_type: &str, attrs: BTreeMap<String, Attribute>) -> Node {
        let mut node = Node::new(nxrt_ir::NodeId(0), op_type, Vec::new(), Vec::new());
        node.name = op_type.to_string();
        node.set_domain(RUNTIME_DOMAIN);
        node.version = Some(1);
        node.attributes.extend(attrs);
        node
    }

    fn view_f32<'a>(data: &'a [f32], shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
        TensorView::new(
            nxrt_ep_api::DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            shape,
            strides,
            nxrt_ep_api::DeviceId::cpu(),
        )
    }

    fn view_u8<'a>(data: &'a [u8], shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
        TensorView::new(
            nxrt_ep_api::DevicePtr(data.as_ptr().cast()),
            DataType::Uint8,
            shape,
            strides,
            nxrt_ep_api::DeviceId::cpu(),
        )
    }

    fn mut_f32<'a>(data: &'a mut [f32], shape: &'a [usize], strides: &'a [i64]) -> TensorMut<'a> {
        TensorMut::new(
            nxrt_ep_api::DevicePtrMut(data.as_mut_ptr().cast()),
            DataType::Float32,
            shape,
            strides,
            nxrt_ep_api::DeviceId::cpu(),
        )
    }

    trait TestElem {
        const DTYPE: DataType;
    }
    impl TestElem for f32 {
        const DTYPE: DataType = DataType::Float32;
    }
    impl TestElem for u8 {
        const DTYPE: DataType = DataType::Uint8;
    }

    fn test_view<'a, T: TestElem>(
        data: &'a [T],
        shape: &'a [usize],
        strides: &'a [i64],
    ) -> TensorView<'a> {
        TensorView::new(
            nxrt_ep_api::DevicePtr(data.as_ptr().cast()),
            T::DTYPE,
            shape,
            strides,
            nxrt_ep_api::DeviceId::cpu(),
        )
    }

    /// Dense f32 output view; the contiguous strides are leaked (test-only).
    fn test_mut<'a>(data: &'a mut [f32], shape: &'a [usize]) -> TensorMut<'a> {
        let strides: &'static [i64] = Box::leak(
            nxrt_ir::compute_contiguous_strides(shape)
                .expect("test output shape has contiguous strides")
                .into_boxed_slice(),
        );
        mut_f32(data, shape, strides)
    }

    #[test]
    fn canonical_arithmetic_admission_rejects_integer_modes_fail_closed() {
        let mut attrs = BTreeMap::new();
        attrs.insert("K".into(), Attribute::Int(256));
        attrs.insert("ns".into(), Attribute::Ints(vec![64, 64]));
        attrs.insert(
            "formats".into(),
            Attribute::Strings(vec![b"gguf:q4_k".to_vec(), b"gguf:q8_0".to_vec()]),
        );
        attrs.insert(
            "activation_arithmetic".into(),
            Attribute::String(b"q8_0".to_vec()),
        );
        attrs.insert("block_layout_version".into(), Attribute::Int(2));
        let q8_node = make_node(OP_MULTI, attrs);
        let reason = BlockQuantizedMultiMatMulFactory::default()
            .unsupported_reason(&q8_node, 21, &[], &[])
            .expect("q8_0 activations do not implement the Q4_K bank");
        assert!(
            reason.contains("bank 0") && reason.contains("q8_0"),
            "unexpected reason: {reason}"
        );
        assert!(
            BlockQuantizedMultiMatMulFactory::default()
                .create(&q8_node, &[])
                .is_err()
        );

        // Composite per-bank `bank_arithmetics` pairing `q8_0` with K-quant weights fails closed.
        let mut comp_attrs = BTreeMap::new();
        comp_attrs.insert("K".into(), Attribute::Int(256));
        comp_attrs.insert("N_ff".into(), Attribute::Int(128));
        comp_attrs.insert("N".into(), Attribute::Int(64));
        comp_attrs.insert("has_down".into(), Attribute::Int(1));
        comp_attrs.insert(
            "formats".into(),
            Attribute::Strings(vec![
                b"gguf:q4_k".to_vec(),
                b"gguf:q4_k".to_vec(),
                b"gguf:q6_k".to_vec(),
            ]),
        );
        comp_attrs.insert(
            "activation_arithmetic".into(),
            Attribute::String(b"float32".to_vec()),
        );
        comp_attrs.insert("block_layout_version".into(), Attribute::Int(1));
        comp_attrs.insert(
            BANK_ARITHMETICS_ATTR.into(),
            Attribute::Strings(vec![b"q8_k".to_vec(), b"q8_0".to_vec(), b"q8_k".to_vec()]),
        );
        let comp_node = make_node(OP_SWIGLU, comp_attrs);
        let comp_reason = BlockQuantizedSwiGluFactory::default()
            .unsupported_reason(&comp_node, 21, &[], &[])
            .expect("q8_0 on a Q4_K up bank must fail closed");
        assert!(
            comp_reason.contains("bank 1") && comp_reason.contains("q8_0"),
            "unexpected reason: {comp_reason}"
        );
    }

    /// Streamed standalone Float32 bank reference matching non-constant
    /// `BlockQuantizedMatMul` dispatch (including aarch64 `project_q8_0_f32_neon`
    /// for Q8_0).
    fn ref_standalone_float32_bank(
        fmt: BlockFormat,
        packed: &[u8],
        x: &[f32],
        rows: usize,
        k: usize,
        n: usize,
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        #[cfg(target_arch = "aarch64")]
        if crate::kernels::block_quantized_matmul::uses_q8_0_f32_neon(fmt, k) {
            let mut out = vec![0.0f32; rows * n];
            unsafe {
                crate::kernels::block_quantized_matmul::project_q8_0_f32_neon(
                    packed, x, rows, k, n, bias, &mut out,
                );
            }
            return out;
        }
        ref_project(fmt, packed, x, rows, k, n, bias)
    }

    #[test]
    fn multi_matmul_matches_standalone_banks_to_zero_ulp() {
        let k = 256usize;
        let ns = [96usize, 32usize, 32usize, 96usize];
        let fmts = [
            BlockFormat::Onnx(Format::Q4K),
            BlockFormat::Q6K,
            BlockFormat::Q8_0,
            BlockFormat::Onnx(Format::Q4K),
        ];
        let mut attrs = BTreeMap::new();
        attrs.insert("K".into(), Attribute::Int(k as i64));
        attrs.insert(
            "ns".into(),
            Attribute::Ints(ns.iter().map(|&n| n as i64).collect()),
        );
        attrs.insert(
            "formats".into(),
            Attribute::Strings(vec![
                b"gguf:q4_k".to_vec(),
                b"gguf:q6_k".to_vec(),
                b"gguf:q8_0".to_vec(),
                b"gguf:q4_k".to_vec(),
            ]),
        );
        attrs.insert(
            "activation_arithmetic".into(),
            Attribute::String(b"float32".to_vec()),
        );
        attrs.insert("block_layout_version".into(), Attribute::Int(1));
        let kernel = BlockQuantizedMultiMatMulFactory::default()
            .create(&make_node(OP_MULTI, attrs), &[])
            .unwrap();

        let w0 = rand_packed(fmts[0], k, ns[0], 11);
        let w1 = rand_packed(fmts[1], k, ns[1], 22);
        let w2 = rand_packed(fmts[2], k, ns[2], 33);
        let w3 = rand_packed(fmts[3], k, ns[3], 44);
        let b0 = rand_f32(ns[0], 55);
        let b2 = rand_f32(ns[2], 66);

        for &rows in &[1usize, 2usize, 17usize] {
            let x = rand_f32(rows * k, 100 + rows as u64);
            let exp0 = ref_standalone_float32_bank(fmts[0], &w0, &x, rows, k, ns[0], Some(&b0));
            let exp1 = ref_standalone_float32_bank(fmts[1], &w1, &x, rows, k, ns[1], None);
            let exp2 = ref_standalone_float32_bank(fmts[2], &w2, &x, rows, k, ns[2], Some(&b2));
            let exp3 = ref_standalone_float32_bank(fmts[3], &w3, &x, rows, k, ns[3], None);

            let x_shape = [rows, k];
            let s_w0 = [ns[0], k.div_ceil(fmts[0].qk()), fmts[0].block_bytes()];
            let s_w1 = [ns[1], k.div_ceil(fmts[1].qk()), fmts[1].block_bytes()];
            let s_w2 = [ns[2], k.div_ceil(fmts[2].qk()), fmts[2].block_bytes()];
            let s_w3 = [ns[3], k.div_ceil(fmts[3].qk()), fmts[3].block_bytes()];
            let s_b0 = [ns[0]];
            let s_b2 = [ns[2]];
            let strides_x = [k as i64, 1];
            let strides_b = [1i64];
            let st_w = |s: &[usize; 3]| [(s[1] * s[2]) as i64, s[2] as i64, 1i64];
            let sw0 = st_w(&s_w0);
            let sw1 = st_w(&s_w1);
            let sw2 = st_w(&s_w2);
            let sw3 = st_w(&s_w3);

            let inputs = [
                view_f32(&x, &x_shape, &strides_x),
                view_u8(&w0, &s_w0, &sw0),
                view_f32(&b0, &s_b0, &strides_b),
                view_u8(&w1, &s_w1, &sw1),
                TensorView::absent(DataType::Float32),
                view_u8(&w2, &s_w2, &sw2),
                view_f32(&b2, &s_b2, &strides_b),
                view_u8(&w3, &s_w3, &sw3),
            ];

            let mut out0 = vec![0.0f32; rows * ns[0]];
            let mut out1 = vec![0.0f32; rows * ns[1]];
            let mut out2 = vec![0.0f32; rows * ns[2]];
            let mut out3 = vec![0.0f32; rows * ns[3]];
            let y0_s = [rows, ns[0]];
            let y1_s = [rows, ns[1]];
            let y2_s = [rows, ns[2]];
            let y3_s = [rows, ns[3]];
            let st_y0 = [ns[0] as i64, 1];
            let st_y1 = [ns[1] as i64, 1];
            let st_y2 = [ns[2] as i64, 1];
            let st_y3 = [ns[3] as i64, 1];
            let mut outputs = [
                mut_f32(&mut out0, &y0_s, &st_y0),
                mut_f32(&mut out1, &y1_s, &st_y1),
                mut_f32(&mut out2, &y2_s, &st_y2),
                mut_f32(&mut out3, &y3_s, &st_y3),
            ];
            use crate::kernels::testutil::PreparedTestKernel;
            (*kernel).execute_prepared(&inputs, &mut outputs).unwrap();

            for (exp, got) in [
                (&exp0, &out0),
                (&exp1, &out1),
                (&exp2, &out2),
                (&exp3, &out3),
            ] {
                for (&e, &g) in exp.iter().zip(got.iter()) {
                    assert!(e.is_finite(), "rows={rows}: nonfinite reference value {e}");
                    assert_eq!(e.to_bits(), g.to_bits(), "rows={rows}: 0-ULP mismatch");
                }
            }
        }
    }

    /// Standalone BlockQuantizedMatMul projection under explicit `arithmetic`.
    fn ref_project_arithmetic(
        arithmetic: ActivationArithmetic,
        fmt: BlockFormat,
        packed: &[u8],
        x: &[f32],
        rows: usize,
        k: usize,
        n: usize,
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        use crate::kernels::packed_projection::PackedProjectionPlan;
        let plan = PackedProjectionPlan::for_current_pool(arithmetic);
        let mut backing = vec![0f32; plan.layout(rows, k, n).unwrap().bytes().div_ceil(4)];
        let mut scratch =
            crate::kernels::decoded_projection::ProjectionScratch::test_binding(&mut backing);
        let mut out = vec![f32::NAN; rows * n];
        plan.project(fmt, packed, x, rows, k, n, bias, &mut scratch, &mut out)
            .unwrap();
        out
    }

    #[test]
    fn multi_matmul_integer_banks_match_standalone_projections_and_fail_closed() {
        let k = 512usize;
        let ns = [48usize, 32, 40, 24];
        let fmts = [
            BlockFormat::Onnx(Format::Q4K),
            BlockFormat::Q6K,
            BlockFormat::Q8_0,
            BlockFormat::Onnx(Format::Q4K),
        ];
        let arithmetics = [
            ActivationArithmetic::Q8K,
            ActivationArithmetic::Q8K,
            ActivationArithmetic::Q8_0,
            ActivationArithmetic::Float32,
        ];
        let attrs = |bank: &[&str]| {
            let mut attrs = BTreeMap::new();
            attrs.insert("K".into(), Attribute::Int(k as i64));
            attrs.insert(
                "ns".into(),
                Attribute::Ints(ns.iter().map(|&n| n as i64).collect()),
            );
            attrs.insert(
                "formats".into(),
                Attribute::Strings(vec![
                    b"gguf:q4_k".to_vec(),
                    b"gguf:q6_k".to_vec(),
                    b"gguf:q8_0".to_vec(),
                    b"gguf:q4_k".to_vec(),
                ]),
            );
            attrs.insert(
                "activation_arithmetic".into(),
                Attribute::String(b"float32".to_vec()),
            );
            attrs.insert("block_layout_version".into(), Attribute::Int(1));
            attrs.insert(
                BANK_ARITHMETICS_ATTR.into(),
                Attribute::Strings(bank.iter().map(|m| m.as_bytes().to_vec()).collect()),
            );
            make_node(OP_MULTI, attrs)
        };
        // A q8_k bank on Q8_0 weights is not an implemented pairing.
        let refused = attrs(&["q8_k", "q8_k", "q8_k", "float32"]);
        let reason = BlockQuantizedMultiMatMulFactory::default()
            .unsupported_reason(&refused, 21, &[], &[])
            .expect("q8_k on Q8_0 weights must fail closed");
        assert!(
            reason.contains("bank 2") && reason.contains("q8_k"),
            "{reason}"
        );
        assert!(
            BlockQuantizedMultiMatMulFactory::default()
                .create(&refused, &[])
                .is_err()
        );

        let node = attrs(&["q8_k", "q8_k", "q8_0", "float32"]);
        assert_eq!(
            BlockQuantizedMultiMatMulFactory::default().unsupported_reason(&node, 21, &[], &[]),
            None
        );
        let kernel = BlockQuantizedMultiMatMulFactory::default()
            .create(&node, &[])
            .unwrap();
        let weights: Vec<Vec<u8>> = fmts
            .iter()
            .zip(&ns)
            .enumerate()
            .map(|(b, (&fmt, &n))| {
                let mut packed = rand_packed(fmt, k, n, 900 + b as u64);
                if fmt == BlockFormat::Q6K {
                    // Q6_K keeps its f16 super-block scale in the last two bytes.
                    for block in packed.chunks_exact_mut(fmt.block_bytes()) {
                        let tail = block.len() - 2;
                        block[tail..].copy_from_slice(&0x2c00u16.to_le_bytes());
                    }
                }
                packed
            })
            .collect();
        let bias0 = rand_f32(ns[0], 77);
        let bias2 = rand_f32(ns[2], 78);
        let biases = [Some(&bias0[..]), None, Some(&bias2[..]), None];

        for &rows in &[1usize, 3, 17] {
            let x = rand_f32(rows * k, 1000 + rows as u64);
            let shapes: Vec<[usize; 3]> = fmts
                .iter()
                .zip(&ns)
                .map(|(&fmt, &n)| [n, k.div_ceil(fmt.qk()), fmt.block_bytes()])
                .collect();
            let strides: Vec<[i64; 3]> = shapes
                .iter()
                .map(|s| [(s[1] * s[2]) as i64, s[2] as i64, 1])
                .collect();
            let x_shape = [rows, k];
            let x_strides = [k as i64, 1];
            let bias_shapes = [[ns[0]], [ns[2]]];
            let bias_strides = [1i64];
            let mut inputs = vec![test_view(&x, &x_shape, &x_strides)];
            for b in 0..ns.len() {
                inputs.push(test_view(&weights[b], &shapes[b], &strides[b]));
                inputs.push(match b {
                    0 => test_view(&bias0, &bias_shapes[0], &bias_strides),
                    2 => test_view(&bias2, &bias_shapes[1], &bias_strides),
                    _ => TensorView::absent(DataType::Float32),
                });
            }
            inputs.pop();
            let mut outs: Vec<Vec<f32>> = ns.iter().map(|&n| vec![f32::NAN; rows * n]).collect();
            let out_shapes: Vec<[usize; 2]> = ns.iter().map(|&n| [rows, n]).collect();
            {
                let mut outputs: Vec<TensorMut> = outs
                    .iter_mut()
                    .zip(&out_shapes)
                    .map(|(out, shape)| test_mut(out, shape))
                    .collect();
                kernel.execute(&inputs, &mut outputs).unwrap();
            }
            for b in 0..ns.len() {
                let expected = ref_project_arithmetic(
                    arithmetics[b],
                    fmts[b],
                    &weights[b],
                    &x,
                    rows,
                    k,
                    ns[b],
                    biases[b],
                );
                for (idx, (e, g)) in expected.iter().zip(&outs[b]).enumerate() {
                    assert_eq!(
                        e.to_bits(),
                        g.to_bits(),
                        "rows={rows} bank={b} ({}) idx={idx}: expected {e} got {g}",
                        arithmetics[b].name()
                    );
                }
            }
        }
    }
    #[test]
    fn swiglu_matches_unfused_five_op_chain_to_zero_ulp() {
        let k = 256usize;
        let n_ff = 144usize;
        let n = 80usize;
        let fmt_g = BlockFormat::Onnx(Format::Q4K);
        let fmt_u = BlockFormat::Onnx(Format::Q4K);
        let fmt_d = BlockFormat::Q6K;

        let mut attrs = BTreeMap::new();
        attrs.insert("K".into(), Attribute::Int(k as i64));
        attrs.insert("N_ff".into(), Attribute::Int(n_ff as i64));
        attrs.insert("N".into(), Attribute::Int(n as i64));
        attrs.insert("has_down".into(), Attribute::Int(1));
        attrs.insert(
            "formats".into(),
            Attribute::Strings(vec![
                b"gguf:q4_k".to_vec(),
                b"gguf:q4_k".to_vec(),
                b"gguf:q6_k".to_vec(),
            ]),
        );
        attrs.insert(
            "activation_arithmetic".into(),
            Attribute::String(b"float32".to_vec()),
        );
        attrs.insert("block_layout_version".into(), Attribute::Int(1));
        let kernel = BlockQuantizedSwiGluFactory::default()
            .create(&make_node(OP_SWIGLU, attrs), &[])
            .unwrap();

        let wg = rand_packed(fmt_g, k, n_ff, 701);
        let wu = rand_packed(fmt_u, k, n_ff, 702);
        let wd = rand_packed(fmt_d, n_ff, n, 703);

        for &rows in &[1usize, 2usize, 17usize, 18usize] {
            let x = rand_f32(rows * k, 800 + rows as u64);
            let gate = ref_project(fmt_g, &wg, &x, rows, k, n_ff, None);
            let up = ref_project(fmt_u, &wu, &x, rows, k, n_ff, None);
            let mut silu = vec![0.0f32; gate.len()];
            silu_f32_slice(&gate, &mut silu);
            let hidden: Vec<f32> = silu.iter().zip(&up).map(|(&s, &u)| s * u).collect();
            let expected = ref_project(fmt_d, &wd, &hidden, rows, n_ff, n, None);

            let x_shape = [rows, k];
            let s_wg = [n_ff, k.div_ceil(fmt_g.qk()), fmt_g.block_bytes()];
            let s_wu = [n_ff, k.div_ceil(fmt_u.qk()), fmt_u.block_bytes()];
            let s_wd = [n, n_ff.div_ceil(fmt_d.qk()), fmt_d.block_bytes()];
            let st_x = [k as i64, 1];
            let st_wg = [(s_wg[1] * s_wg[2]) as i64, s_wg[2] as i64, 1];
            let st_wu = [(s_wu[1] * s_wu[2]) as i64, s_wu[2] as i64, 1];
            let st_wd = [(s_wd[1] * s_wd[2]) as i64, s_wd[2] as i64, 1];

            let inputs = [
                view_f32(&x, &x_shape, &st_x),
                view_u8(&wg, &s_wg, &st_wg),
                view_u8(&wu, &s_wu, &st_wu),
                view_u8(&wd, &s_wd, &st_wd),
            ];
            let mut actual = vec![0.0f32; rows * n];
            let y_shape = [rows, n];
            let st_y = [n as i64, 1];
            let mut outputs = [mut_f32(&mut actual, &y_shape, &st_y)];
            use crate::kernels::testutil::PreparedTestKernel;
            (*kernel).execute_prepared(&inputs, &mut outputs).unwrap();

            for (idx, (&e, &g)) in expected.iter().zip(&actual).enumerate() {
                assert!(
                    e.is_finite(),
                    "SwiGLU rows={rows} idx={idx}: nonfinite expected {e}"
                );
                assert_eq!(
                    e.to_bits(),
                    g.to_bits(),
                    "SwiGLU rows={rows} idx={idx}: expected {e} got {g}"
                );
            }
        }
    }

    /// Random packed weights whose Q6_K f16 super-block scales are finite.
    /// Test-only owned quantization of `rows` activation rows.
    fn quantize_rows(
        op: &str,
        dot: IntegerRowDot,
        x: &[f32],
        rows: usize,
        k: usize,
    ) -> Result<(Vec<u8>, usize)> {
        let (stride, bytes) = quantized_geometry(op, dot, rows, k)?;
        let mut out = vec![0; bytes];
        quantize_rows_into(dot, x, rows, k, stride, &mut out)?;
        Ok((out, stride))
    }

    fn rand_packed_finite(fmt: BlockFormat, k: usize, n: usize, seed: u64) -> Vec<u8> {
        let mut packed = rand_packed(fmt, k, n, seed);
        if fmt == BlockFormat::Q6K {
            for block in packed.chunks_exact_mut(fmt.block_bytes()) {
                let tail = block.len() - 2;
                block[tail..].copy_from_slice(&0x2c00u16.to_le_bytes());
            }
        }
        packed
    }

    fn integer_node_attrs(
        base: ActivationArithmetic,
        banks: &[&str],
    ) -> BTreeMap<String, Attribute> {
        let mut attrs = BTreeMap::new();
        attrs.insert(
            "activation_arithmetic".into(),
            Attribute::String(base.name().as_bytes().to_vec()),
        );
        attrs.insert(
            "block_layout_version".into(),
            Attribute::Int(base.layout_version()),
        );
        attrs.insert(
            BANK_ARITHMETICS_ATTR.into(),
            Attribute::Strings(banks.iter().map(|m| m.as_bytes().to_vec()).collect()),
        );
        attrs
    }

    #[test]
    fn integer_strip_tiles_match_row_dots_on_unaligned_features_and_row_tails() {
        let k = 512usize;
        // features 1..14: three q8_k 4-feature tiles plus a one-feature tail.
        let n = 14usize;
        let rows = 7usize;
        for (arithmetic, fmt) in [
            (ActivationArithmetic::Q8K, BlockFormat::Onnx(Format::Q4K)),
            (ActivationArithmetic::Q8K, BlockFormat::Q6K),
            (ActivationArithmetic::Q8_0, BlockFormat::Q8_0),
        ] {
            let dot = IntegerRowDot::new(arithmetic, fmt).unwrap().unwrap();
            let packed = rand_packed_finite(fmt, k, n, 2100);
            let row_bytes = k.div_ceil(fmt.qk()) * fmt.block_bytes();
            let x = rand_f32(rows * k, 2101);
            let (acts, stride) = quantize_rows("test", dot, &x, rows, k).unwrap();
            let mut seen = vec![None; rows * n];
            dot.strip(
                &packed,
                row_bytes,
                &acts,
                stride,
                rows,
                1..n,
                |row, feature, v| {
                    assert!(seen[row * n + feature].replace(v).is_none());
                },
            )
            .unwrap();
            for row in 0..rows {
                assert!(seen[row * n].is_none());
                for feature in 1..n {
                    let expected = dot
                        .dot(
                            feature,
                            &packed[feature * row_bytes..][..row_bytes],
                            &acts[row * stride..][..stride],
                        )
                        .unwrap();
                    assert_eq!(
                        seen[row * n + feature].map(f32::to_bits),
                        Some(expected.to_bits()),
                        "{arithmetic:?} {fmt:?} row={row} feature={feature}"
                    );
                }
            }
        }
    }

    #[test]
    fn integer_strip_rows8_matches_original_layout_strip_on_unaligned_groups() {
        use crate::kernels::packed_projection::q8_k_rows8;
        let k = 512usize;
        // Two full rows8 groups plus a five-feature original-layout tail.
        let n = 21usize;
        let rows = 7usize;
        let fmt = BlockFormat::Onnx(Format::Q4K);
        let dot = IntegerRowDot::new(ActivationArithmetic::Q8K, fmt)
            .unwrap()
            .unwrap();
        let packed = rand_packed_finite(fmt, k, n, 2200);
        let row_bytes = k.div_ceil(fmt.qk()) * fmt.block_bytes();
        let mut rows8 = vec![0u8; q8_k_rows8::bytes(fmt, k, n).unwrap()];
        q8_k_rows8::repack(&packed, k, n, &mut rows8).unwrap();
        let x = rand_f32(rows * k, 2201);
        let (acts, stride) = quantize_rows("test", dot, &x, rows, k).unwrap();
        for features in [0..n, 3..n, 9..16, 5..6, 8..16, 16..n, 13..19] {
            let mut expected = vec![None; rows * n];
            dot.strip(
                &packed,
                row_bytes,
                &acts,
                stride,
                rows,
                features.clone(),
                |row, feature, v| {
                    assert!(expected[row * n + feature].replace(v.to_bits()).is_none());
                },
            )
            .unwrap();
            let mut got = vec![None; rows * n];
            dot.strip_rows8(
                &packed,
                &rows8,
                row_bytes,
                n,
                &acts,
                stride,
                rows,
                features.clone(),
                |row, feature, v| {
                    assert!(
                        got[row * n + feature].replace(v.to_bits()).is_none(),
                        "{features:?}: row={row} feature={feature} emitted twice"
                    );
                },
            )
            .unwrap();
            assert_eq!(got, expected, "{features:?}");
            for row in 0..rows {
                for feature in 0..n {
                    assert_eq!(
                        got[row * n + feature].is_some(),
                        features.contains(&feature),
                        "{features:?}: row={row} feature={feature}"
                    );
                }
            }
        }
    }

    /// Constant q8_k Q4_K MultiMatMul banks retain one governed persistent
    /// rows8 repack each and stay bit-identical to original-layout tiles;
    /// a governed budget one byte short declines with identical bits.
    #[test]
    fn multi_q8k_constant_q4k_banks_use_governed_rows8_repack_with_identical_bits() {
        use crate::kernels::packed_projection::q8_k_rows8;
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
        let k = 512usize;
        let ns = [24usize, 13, 40];
        let q4k = BlockFormat::Onnx(Format::Q4K);
        let formats = [q4k, BlockFormat::Q6K, q4k];
        let mut attrs = integer_node_attrs(ActivationArithmetic::Q8K, &["q8_k", "q8_k", "q8_k"]);
        attrs.insert("K".into(), Attribute::Int(k as i64));
        attrs.insert(
            "ns".into(),
            Attribute::Ints(ns.iter().map(|&n| n as i64).collect()),
        );
        attrs.insert(
            "formats".into(),
            Attribute::Strings(vec![
                b"gguf:q4_k".to_vec(),
                b"gguf:q6_k".to_vec(),
                b"gguf:q4_k".to_vec(),
            ]),
        );
        let node = make_node(OP_MULTI, attrs);
        let weights: Vec<Vec<u8>> = formats
            .iter()
            .zip(ns)
            .enumerate()
            .map(|(b, (&fmt, n))| rand_packed_finite(fmt, k, n, 2300 + b as u64))
            .collect();
        let shapes: Vec<[usize; 3]> = formats
            .iter()
            .zip(ns)
            .map(|(&fmt, n)| [n, k.div_ceil(fmt.qk()), fmt.block_bytes()])
            .collect();
        let strides: Vec<[i64; 3]> = shapes
            .iter()
            .map(|s| [(s[1] * s[2]) as i64, s[2] as i64, 1])
            .collect();
        let rows8_total: usize = (0..ns.len())
            .map(|b| q8_k_rows8::bytes(formats[b], k, ns[b]).unwrap())
            .sum();
        assert!(q8_k_rows8::bytes(BlockFormat::Q6K, k, 7).is_none());

        for rows in [1usize, 6] {
            let x = rand_f32(rows * k, 2310 + rows as u64);
            let x_shape = [rows, k];
            let x_strides = [k as i64, 1];
            let mut inputs = vec![test_view(&x, &x_shape, &x_strides)];
            for b in 0..ns.len() {
                inputs.push(test_view(&weights[b], &shapes[b], &strides[b]));
                inputs.push(TensorView::absent(DataType::Float32));
            }
            inputs.pop();
            let constant = vec![true; inputs.len()];
            let run = |kernel: &BlockQuantizedMultiMatMulKernel| -> Vec<Vec<u32>> {
                let mut outs: Vec<Vec<f32>> =
                    ns.iter().map(|&n| vec![f32::NAN; rows * n]).collect();
                let out_shapes: Vec<[usize; 2]> = ns.iter().map(|&n| [rows, n]).collect();
                {
                    let mut outputs: Vec<TensorMut> = outs
                        .iter_mut()
                        .zip(&out_shapes)
                        .map(|(out, shape)| test_mut(out, shape))
                        .collect();
                    kernel.execute_impl(&inputs, &mut outputs, None).unwrap();
                }
                outs.iter()
                    .map(|o| o.iter().map(|v| v.to_bits()).collect())
                    .collect()
            };

            // Non-constant weights never build a repack.
            let streamed_kernel = BlockQuantizedMultiMatMulFactory::default()
                .build(&node)
                .unwrap();
            let streamed = run(&streamed_kernel);
            for (b, bits) in streamed.iter().enumerate() {
                let reference = ref_project_arithmetic(
                    ActivationArithmetic::Q8K,
                    formats[b],
                    &weights[b],
                    &x,
                    rows,
                    k,
                    ns[b],
                    None,
                );
                let reference: Vec<u32> = reference.iter().map(|v| v.to_bits()).collect();
                assert_eq!(bits, &reference, "bank {b} rows={rows}");
            }
            for b in 0..ns.len() {
                assert_eq!(streamed_kernel.rows8[b].as_ref().unwrap().stats(), (0, 0));
            }

            // Exact governed budget: build once per eligible bank, then reuse.
            let exact = LedgerGovernor::new(LeaseLedger::new(0, rows8_total as u64, 0));
            {
                let memory =
                    crate::DerivedWeightMemory::governed(&exact, HolderId::new(21)).unwrap();
                let mut kernel = BlockQuantizedMultiMatMulFactory::new(memory)
                    .build(&node)
                    .unwrap();
                kernel.set_constant_inputs(&constant);
                assert_eq!(run(&kernel), streamed, "rows={rows}");
                assert_eq!(run(&kernel), streamed, "rows={rows}");
                for b in 0..ns.len() {
                    let bank = kernel.rows8[b].as_ref().unwrap();
                    assert_eq!(
                        bank.stats(),
                        (1, q8_k_rows8::bytes(formats[b], k, ns[b]).unwrap())
                    );
                    assert_eq!(bank.activity(), (1, 1));
                }
                assert_eq!(exact.used(Tier::Host), rows8_total as u64);
            }
            assert_eq!(exact.used(Tier::Host), 0);

            // One byte short: the final eligible bank declines before
            // building; it falls back to original-layout tiles, same bits.
            let short = LedgerGovernor::new(LeaseLedger::new(0, rows8_total as u64 - 1, 0));
            let memory = crate::DerivedWeightMemory::governed(&short, HolderId::new(22)).unwrap();
            let mut kernel = BlockQuantizedMultiMatMulFactory::new(memory)
                .build(&node)
                .unwrap();
            kernel.set_constant_inputs(&constant);
            assert_eq!(run(&kernel), streamed, "rows={rows}");
            assert!(short.used(Tier::Host) < rows8_total as u64);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn swiglu_lends_only_direct_output_staging_to_wide_banks() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let format = BlockFormat::Onnx(Format::Q4_0);
        let bytes = format.block_bytes();
        // Isolate gate/up and down. Include a partial column and row tile.
        for (k, ff) in [(1056usize, 64usize), (64, 1056)] {
            let n = 257;
            let mut attrs = integer_node_attrs(ActivationArithmetic::Float32, &["float32"; 3]);
            attrs.insert("K".into(), Attribute::Int(k as i64));
            attrs.insert("N_ff".into(), Attribute::Int(ff as i64));
            attrs.insert("N".into(), Attribute::Int(n as i64));
            attrs.insert(
                "formats".into(),
                Attribute::Strings(vec![b"gguf:q4_0".to_vec(); 3]),
            );
            let kernel = BlockQuantizedSwiGluFactory::default()
                .build(&make_node(OP_SWIGLU, attrs))
                .unwrap();
            let gate = rand_packed(format, k, ff, 72);
            let up = rand_packed(format, k, ff, 73);
            let down = rand_packed(format, ff, n, 74);
            let shape = |k: usize, n| [n, k.div_ceil(format.qk()), bytes];
            let stride = |s: [usize; 3]| [(s[1] * bytes) as i64, bytes as i64, 1];
            let gs = shape(k, ff);
            let ds = shape(ff, n);
            let gstr = stride(gs);
            let dstr = stride(ds);
            pool.install(|| {
                for rows in [16, 17, 33] {
                    let x = rand_f32(rows * k, 75);
                    let xs = [rows, k];
                    let xstr = [k as i64, 1];
                    let inputs = [
                        test_view(&x, &xs, &xstr),
                        test_view(&gate, &gs, &gstr),
                        test_view(&up, &gs, &gstr),
                        test_view(&down, &ds, &dstr),
                    ];
                    let run = |workspace, pad: usize| {
                        let mut y = vec![42.; rows * (n + pad)];
                        kernel
                            .execute_impl(
                                &inputs,
                                &mut [mut_f32(&mut y, &[rows, n], &[(n + pad) as i64, 1])],
                                workspace,
                            )
                            .unwrap();
                        y.chunks_exact(n + pad)
                            .flat_map(|row| {
                                assert!(row[n..].iter().all(|&v| v == 42.));
                                row[..n].iter().map(|v| v.to_bits())
                            })
                            .collect::<Vec<_>>()
                    };
                    let len = kernel.workspace_for_rows(rows).unwrap().bytes();
                    let mut backing = vec![f32::NAN; len.div_ceil(4) + 1];
                    let ws = WorkspaceView::new(
                        nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
                        len,
                    );
                    let expected = run(None, 0);
                    assert_eq!(expected, run(Some(ws), 0));
                    let staging = &backing[rows * ff..];
                    let width = 4 * k.max(ff);
                    let borrowed = (rows * n / width).min(2) * width;
                    assert!(staging[..borrowed].iter().all(|v| v.is_finite()));
                    assert!(staging[borrowed..].iter().all(|v| v.is_nan()));
                    if borrowed == 2 * width {
                        assert!(staging[..borrowed].iter().any(|&v| v != 0.));
                    }
                    assert_eq!(expected, run(Some(ws), 1));
                    assert!(backing.last().unwrap().is_nan());
                }
            });
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn wide_projection_borrows_only_unused_staging() {
        // Two shards need 8*K floats. The second output has a padded stride
        // and keeps its staging even when the direct bank lends its space.
        let k = 1025usize;
        let mut attrs = integer_node_attrs(ActivationArithmetic::Float32, &["float32"; 2]);
        attrs.insert("K".into(), Attribute::Int(k as i64));
        attrs.insert("ns".into(), Attribute::Ints(vec![128, 7]));
        attrs.insert(
            "formats".into(),
            Attribute::Strings(vec![b"gguf:q4_0".to_vec(); 2]),
        );
        let kernel = BlockQuantizedMultiMatMulFactory::default()
            .build(&make_node(OP_MULTI, attrs))
            .unwrap();
        let format = BlockFormat::Onnx(Format::Q4_0);
        let a = rand_packed(format, k, 128, 97);
        let b = rand_packed(format, k, 7, 98);
        let bias = rand_f32(128, 99);
        let blocks = k.div_ceil(format.qk());
        let bytes = format.block_bytes();
        let strides = [(blocks * bytes) as i64, bytes as i64, 1];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            for rows in [32, 64, 65] {
                let x = rand_f32(rows * k, 123);
                let shape = [rows, k];
                let x_strides = [k as i64, 1];
                let a_shape = [128, blocks, bytes];
                let b_shape = [7, blocks, bytes];
                let inputs = [
                    test_view(&x, &shape, &x_strides),
                    test_view(&a, &a_shape, &strides),
                    test_view(&bias, &[128], &[1]),
                    test_view(&b, &b_shape, &strides),
                ];
                let run = |workspace| {
                    let mut direct = vec![f32::NAN; rows * 128];
                    let mut padded = vec![42.0; rows * 8];
                    kernel
                        .execute_impl(
                            &inputs,
                            &mut [
                                mut_f32(&mut direct, &[rows, 128], &[128, 1]),
                                mut_f32(&mut padded, &[rows, 7], &[8, 1]),
                            ],
                            workspace,
                        )
                        .unwrap();
                    assert!(padded.chunks_exact(8).all(|r| r[7] == 42.));
                    direct
                        .into_iter()
                        .chain(padded)
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                };
                let bytes = kernel.workspace_for_rows(rows).unwrap().bytes();
                let mut backing = vec![f32::NAN; bytes.div_ceil(4)];
                let ws = WorkspaceView::new(
                    nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
                    bytes,
                );
                assert_eq!(run(None), run(Some(ws)));
                let spare = &backing[rows * 7..];
                let borrowed = (rows * 128 / (4 * k)).min(2) * 4 * k;
                assert!(spare[..borrowed].iter().all(|v| v.is_finite()));
                assert!(spare[borrowed..].iter().all(|v| v.is_nan()));
                if borrowed == 8 * k {
                    // A decoded tile must have replaced the zero initialization.
                    assert!(spare[..borrowed].iter().any(|&v| v != 0.0));
                }
            }
        });
    }

    /// Quantized activations live in the declared workspace region: a bound
    /// exact-size workspace gives the same bits as the owned fallback, and a
    /// present one-byte-short workspace is refused.
    #[test]
    fn multi_integer_quantized_activations_use_declared_workspace() {
        let k = 512usize;
        let ns = [32usize, 32];
        let rows = 5usize;
        let mut attrs = integer_node_attrs(ActivationArithmetic::Q8K, &["q8_k", "q8_0"]);
        attrs.insert("K".into(), Attribute::Int(k as i64));
        attrs.insert(
            "ns".into(),
            Attribute::Ints(ns.iter().map(|&n| n as i64).collect()),
        );
        attrs.insert(
            "formats".into(),
            Attribute::Strings(vec![b"gguf:q4_k".to_vec(), b"gguf:q8_0".to_vec()]),
        );
        let node = make_node(OP_MULTI, attrs);
        let kernel = BlockQuantizedMultiMatMulFactory::default()
            .build(&node)
            .unwrap();
        let declared = quantized_bytes(OP_MULTI, &kernel.integer, rows, k).unwrap();
        let q8k = kernel.integer[0].unwrap();
        let q80 = kernel.integer[1].unwrap();
        assert_eq!(
            declared,
            quantized_geometry("test", q8k, rows, k).unwrap().1
                + quantized_geometry("test", q80, rows, k).unwrap().1
        );
        let layout = kernel.workspace_for_rows(rows).unwrap();
        assert!(layout.bytes() >= rows * (ns[0] + ns[1]) * 4 + declared);

        let formats = [BlockFormat::Onnx(Format::Q4K), BlockFormat::Q8_0];
        let weights: Vec<Vec<u8>> = (0..2)
            .map(|b| rand_packed_finite(formats[b], k, ns[b], 2400 + b as u64))
            .collect();
        let shapes: Vec<[usize; 3]> = (0..2)
            .map(|b| [ns[b], k.div_ceil(formats[b].qk()), formats[b].block_bytes()])
            .collect();
        let strides: Vec<[i64; 3]> = shapes
            .iter()
            .map(|s| [(s[1] * s[2]) as i64, s[2] as i64, 1])
            .collect();
        let x = rand_f32(rows * k, 2410);
        let x_shape = [rows, k];
        let x_strides = [k as i64, 1];
        let inputs = [
            test_view(&x, &x_shape, &x_strides),
            test_view(&weights[0], &shapes[0], &strides[0]),
            TensorView::absent(DataType::Float32),
            test_view(&weights[1], &shapes[1], &strides[1]),
        ];
        let out_shape = [rows, 32usize];
        let run = |workspace: Option<WorkspaceView>| -> Result<Vec<u32>> {
            let mut a = vec![f32::NAN; rows * ns[0]];
            let mut b = vec![f32::NAN; rows * ns[1]];
            {
                let mut outputs = [test_mut(&mut a, &out_shape), test_mut(&mut b, &out_shape)];
                kernel.execute_impl(&inputs, &mut outputs, workspace)?;
            }
            Ok(a.iter().chain(&b).map(|v| v.to_bits()).collect())
        };
        let owned = run(None).unwrap();
        assert_exact_workspace_and_short_refusal("multi", layout.bytes(), &owned, |view| {
            run(Some(view))
        });
        assert!(owned.iter().all(|&v| f32::from_bits(v).is_finite()));
    }

    /// Binds `run` to a poisoned exact-size workspace and to one that is one
    /// byte short: the exact binding must reproduce the owned-scratch bits,
    /// and a present undersized binding must be refused rather than silently
    /// replaced by owned scratch.
    fn assert_exact_workspace_and_short_refusal(
        label: &str,
        bytes: usize,
        owned: &[u32],
        mut run: impl FnMut(WorkspaceView) -> Result<Vec<u32>>,
    ) {
        assert!(bytes > 0, "{label}: the layout must declare workspace");
        let mut backing = vec![f32::from_bits(0x7fc0_dead); bytes.div_ceil(4)];
        let exact = WorkspaceView::new(
            nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
            bytes,
        );
        assert_eq!(
            run(exact).unwrap(),
            owned,
            "{label}: exact-size workspace must match owned scratch bits"
        );
        let short = WorkspaceView::new(
            nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
            bytes - 1,
        );
        let err = run(short)
            .expect_err("a present undersized workspace must be refused")
            .to_string();
        assert!(err.contains("workspace needs"), "{label}: {err}");
    }

    /// Real import route: `DequantizePacked -> Transpose -> MatMul` with
    /// per-projection source arithmetic declarations, lowered by the CPU
    /// compute pipeline. The selected MultiMatMul must keep each source
    /// projection's arithmetic as its bank arithmetic and execute the integer
    /// arms bit-identically to standalone projections; an unimplemented
    /// declaration stays a standalone projection.
    #[test]
    fn cpu_pipeline_fuses_declared_integer_projections_with_per_bank_arithmetic() {
        use nxrt_ir::graph_rewrite::PassContext;
        use nxrt_ir::{Graph, NodeId, TensorData, WeightRef, static_shape};

        let k = 512usize;
        let rows = 3usize;
        let banks = [
            (
                "gguf:q4_k",
                BlockFormat::Onnx(Format::Q4K),
                48usize,
                ActivationArithmetic::Q8K,
            ),
            ("gguf:q6_k", BlockFormat::Q6K, 32, ActivationArithmetic::Q8K),
            (
                "gguf:q8_0",
                BlockFormat::Q8_0,
                40,
                ActivationArithmetic::Q8_0,
            ),
            (
                "gguf:q4_k",
                BlockFormat::Onnx(Format::Q4K),
                24,
                ActivationArithmetic::Float32,
            ),
        ];
        // q8_0 does not implement Q4_K: never fused, left for the factory to refuse.
        let refused = (
            "gguf:q4_k",
            BlockFormat::Onnx(Format::Q4K),
            16usize,
            ActivationArithmetic::Q8_0,
        );

        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([rows, k]));
        graph.add_input(x);
        let mut projections = Vec::new();
        for (idx, &(format, fmt, n, arithmetic)) in banks.iter().chain([&refused]).enumerate() {
            let packed = rand_packed_finite(fmt, k, n, 4100 + idx as u64);
            let weight = graph.create_named_value(
                format!("w{idx}"),
                DataType::Uint8,
                static_shape([packed.len()]),
            );
            graph.set_initializer(
                weight,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Uint8, vec![packed.len()], packed.clone())
                        .into(),
                ),
            );
            let decoded = graph.create_value(DataType::Float32, static_shape([n, k]));
            let rhs = graph.create_value(DataType::Float32, static_shape([k, n]));
            let y = graph.create_named_value(
                format!("y{idx}"),
                DataType::Float32,
                static_shape([rows, n]),
            );
            graph.add_output(y);
            let mut dq = Node::new(
                NodeId(0),
                "DequantizePacked",
                vec![Some(weight)],
                vec![decoded],
            );
            dq.attributes.insert(
                "format".into(),
                Attribute::String(format.as_bytes().to_vec()),
            );
            dq.attributes
                .insert("shape".into(), Attribute::Ints(vec![n as i64, k as i64]));
            dq.attributes.insert(
                "activation_arithmetic".into(),
                Attribute::String(arithmetic.name().as_bytes().to_vec()),
            );
            if arithmetic != ActivationArithmetic::Float32 {
                dq.attributes.insert(
                    "block_layout_version".into(),
                    Attribute::Int(arithmetic.layout_version()),
                );
            }
            graph.insert_node(dq);
            let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(decoded)], vec![rhs]);
            transpose
                .attributes
                .insert("perm".into(), Attribute::Ints(vec![1, 0]));
            graph.insert_node(transpose);
            graph.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(x), Some(rhs)],
                vec![y],
            ));
            projections.push((y, fmt, n, arithmetic, packed));
        }

        let ctx = PassContext::new();
        for pass in crate::optimizer::cpu_compute_optimization_passes() {
            pass.run(&mut graph, &ctx)
                .unwrap_or_else(|e| panic!("{} failed: {e}", pass.name()));
        }

        let multi: Vec<&Node> = graph
            .nodes()
            .values()
            .filter(|n| n.op_type == OP_MULTI)
            .collect();
        assert_eq!(multi.len(), 1, "expected one fused MultiMatMul");
        let multi = multi[0];
        let standalone: Vec<&Node> = graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "BlockQuantizedMatMul")
            .collect();
        assert_eq!(standalone.len(), 1);
        assert_eq!(standalone[0].outputs(), vec![Some(projections[4].0)]);
        assert_eq!(
            ActivationArithmetic::from_node(standalone[0]).unwrap(),
            ActivationArithmetic::Q8_0
        );

        let bank_of: Vec<usize> = multi
            .outputs()
            .iter()
            .map(|y| projections.iter().position(|p| Some(p.0) == *y).unwrap())
            .collect();
        let mut sorted = bank_of.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, [0, 1, 2, 3]);
        let Some(Attribute::Strings(declared)) = multi.attr(BANK_ARITHMETICS_ATTR) else {
            panic!("mixed banks must carry explicit {BANK_ARITHMETICS_ATTR}");
        };
        let declared: Vec<&str> = declared
            .iter()
            .map(|b| std::str::from_utf8(b).unwrap())
            .collect();
        let expected: Vec<&str> = bank_of.iter().map(|&p| projections[p].3.name()).collect();
        assert_eq!(declared, expected);
        assert_eq!(
            ActivationArithmetic::from_node(multi).unwrap(),
            ActivationArithmetic::Float32
        );
        assert!(multi.attr("_nxrt_stream_decoded_rows").is_none());

        let factory = BlockQuantizedMultiMatMulFactory::default();
        assert_eq!(factory.unsupported_reason(multi, 21, &[], &[]), None);
        let kernel = factory.create(multi, &[]).unwrap();
        let x_values = rand_f32(rows * k, 4200);
        let x_shape = [rows, k];
        let x_strides = [k as i64, 1];
        let shapes: Vec<[usize; 3]> = bank_of
            .iter()
            .map(|&p| {
                let fmt = projections[p].1;
                [projections[p].2, k.div_ceil(fmt.qk()), fmt.block_bytes()]
            })
            .collect();
        let strides: Vec<[i64; 3]> = shapes
            .iter()
            .map(|s| [(s[1] * s[2]) as i64, s[2] as i64, 1])
            .collect();
        let mut inputs = vec![test_view(&x_values, &x_shape, &x_strides)];
        for (b, &p) in bank_of.iter().enumerate() {
            inputs.push(test_view(&projections[p].4, &shapes[b], &strides[b]));
            inputs.push(TensorView::absent(DataType::Float32));
        }
        inputs.pop();
        let mut outs: Vec<Vec<f32>> = bank_of
            .iter()
            .map(|&p| vec![f32::NAN; rows * projections[p].2])
            .collect();
        let out_shapes: Vec<[usize; 2]> =
            bank_of.iter().map(|&p| [rows, projections[p].2]).collect();
        {
            let mut outputs: Vec<TensorMut> = outs
                .iter_mut()
                .zip(&out_shapes)
                .map(|(out, shape)| test_mut(out, shape))
                .collect();
            kernel.execute(&inputs, &mut outputs).unwrap();
        }
        for (b, &p) in bank_of.iter().enumerate() {
            let (_, fmt, n, arithmetic, ref packed) = projections[p];
            let reference =
                ref_project_arithmetic(arithmetic, fmt, packed, &x_values, rows, k, n, None);
            for (idx, (e, g)) in reference.iter().zip(&outs[b]).enumerate() {
                assert_eq!(
                    e.to_bits(),
                    g.to_bits(),
                    "bank {b} ({}) idx={idx}: expected {e} got {g}",
                    arithmetic.name()
                );
            }
        }
    }

    #[test]
    fn swiglu_integer_banks_match_standalone_chain_with_float32_precedence() {
        use crate::kernels::packed_projection::q8_k_rows8;
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

        let k = 512usize;
        let n_ff = 256usize;
        let n = 48usize;
        let fmt_g = BlockFormat::Onnx(Format::Q4K);
        let fmt_u = BlockFormat::Onnx(Format::Q4K);
        let fmt_d = BlockFormat::Q6K;
        // Node default q8_k with an explicit float32 `up` bank override.
        let mut attrs = integer_node_attrs(ActivationArithmetic::Q8K, &["q8_k", "float32", "q8_k"]);
        attrs.insert("K".into(), Attribute::Int(k as i64));
        attrs.insert("N_ff".into(), Attribute::Int(n_ff as i64));
        attrs.insert("N".into(), Attribute::Int(n as i64));
        attrs.insert("has_down".into(), Attribute::Int(1));
        attrs.insert(
            "formats".into(),
            Attribute::Strings(vec![
                b"gguf:q4_k".to_vec(),
                b"gguf:q4_k".to_vec(),
                b"gguf:q6_k".to_vec(),
            ]),
        );
        let node = make_node(OP_SWIGLU, attrs);
        assert_eq!(
            BlockQuantizedSwiGluFactory::default().unsupported_reason(&node, 21, &[], &[]),
            None
        );
        let kernel = BlockQuantizedSwiGluFactory::default().build(&node).unwrap();
        // Constant weights: the q8_k Q4_K gate bank uses its persistent rows8
        // repack (float32 up and Q6_K down stay on their own paths).
        let repack_bytes = q8_k_rows8::bytes(fmt_g, k, n_ff).unwrap() as u64;
        let books = LedgerGovernor::new(LeaseLedger::new(0, repack_bytes, 0));
        let memory = crate::DerivedWeightMemory::governed(&books, HolderId::new(43)).unwrap();
        let factory = BlockQuantizedSwiGluFactory { memory };
        let mut state = None;

        let wg = rand_packed_finite(fmt_g, k, n_ff, 1701);
        let wu = rand_packed_finite(fmt_u, k, n_ff, 1702);
        let wd = rand_packed_finite(fmt_d, n_ff, n, 1703);
        let b_gate = rand_f32(n_ff, 1704);
        let b_down = rand_f32(n, 1705);

        for &rows in &[1usize, 3, 17] {
            let mut rows8_kernel = factory.create(&node, &[vec![rows, k]]).unwrap();
            if let Some(previous) = state.take() {
                assert!(
                    rows8_kernel
                        .adopt_shareable_constant_state(previous)
                        .unwrap()
                );
            }
            rows8_kernel.set_constant_inputs(&[false, true, true, true, true, false, true]);
            let x = rand_f32(rows * k, 1800 + rows as u64);
            let gate = ref_project_arithmetic(
                ActivationArithmetic::Q8K,
                fmt_g,
                &wg,
                &x,
                rows,
                k,
                n_ff,
                Some(&b_gate),
            );
            let up = ref_project(fmt_u, &wu, &x, rows, k, n_ff, None);
            let mut silu = vec![0.0f32; gate.len()];
            silu_f32_slice(&gate, &mut silu);
            let hidden: Vec<f32> = silu.iter().zip(&up).map(|(&s, &u)| s * u).collect();
            // The down bank quantizes the freshly produced hidden intermediate.
            let expected = ref_project_arithmetic(
                ActivationArithmetic::Q8K,
                fmt_d,
                &wd,
                &hidden,
                rows,
                n_ff,
                n,
                Some(&b_down),
            );

            let x_shape = [rows, k];
            let s_wg = [n_ff, k.div_ceil(fmt_g.qk()), fmt_g.block_bytes()];
            let s_wu = [n_ff, k.div_ceil(fmt_u.qk()), fmt_u.block_bytes()];
            let s_wd = [n, n_ff.div_ceil(fmt_d.qk()), fmt_d.block_bytes()];
            let st_x = [k as i64, 1];
            let st_w = |s: &[usize; 3]| [(s[1] * s[2]) as i64, s[2] as i64, 1i64];
            let (st_wg, st_wu, st_wd) = (st_w(&s_wg), st_w(&s_wu), st_w(&s_wd));
            let s_bg = [n_ff];
            let s_bd = [n];
            let st_b = [1i64];
            let inputs = [
                test_view(&x, &x_shape, &st_x),
                test_view(&wg, &s_wg, &st_wg),
                test_view(&wu, &s_wu, &st_wu),
                test_view(&wd, &s_wd, &st_wd),
                test_view(&b_gate, &s_bg, &st_b),
                TensorView::absent(DataType::Float32),
                test_view(&b_down, &s_bd, &st_b),
            ];
            let mut actual = vec![0.0f32; rows * n];
            let y_shape = [rows, n];
            let mut outputs = [test_mut(&mut actual, &y_shape)];
            kernel.execute(&inputs, &mut outputs).unwrap();
            for (idx, (&e, &g)) in expected.iter().zip(&actual).enumerate() {
                assert_eq!(
                    e.to_bits(),
                    g.to_bits(),
                    "integer SwiGLU rows={rows} idx={idx}: expected {e} got {g}"
                );
            }
            let mut repacked = vec![f32::NAN; rows * n];
            let mut outputs = [test_mut(&mut repacked, &y_shape)];
            rows8_kernel.execute(&inputs, &mut outputs).unwrap();
            assert_eq!(
                repacked.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "rows8 SwiGLU rows={rows}"
            );
            state = Some(
                rows8_kernel
                    .shareable_constant_state()
                    .expect("integer repacks must survive retirement of a shape variant"),
            );
            let banks = state
                .as_ref()
                .unwrap()
                .downcast_ref::<Vec<Option<Rows8Bank>>>()
                .unwrap();
            assert_eq!(banks[0].as_ref().unwrap().activity().1, 1);
            assert_eq!(books.used(Tier::Host), repack_bytes);
            // Exact bound workspace: hidden + sequentially reused quantized region.
            let owned: Vec<u32> = actual.iter().map(|v| v.to_bits()).collect();
            let layout = kernel.workspace_for_rows(rows).unwrap();
            assert_exact_workspace_and_short_refusal(
                &format!("SwiGLU rows={rows}"),
                layout.bytes(),
                &owned,
                |view| {
                    let mut y = vec![f32::NAN; rows * n];
                    {
                        let mut outputs = [test_mut(&mut y, &y_shape)];
                        kernel.execute_impl(&inputs, &mut outputs, Some(view))?;
                    }
                    Ok(y.iter().map(|v| v.to_bits()).collect())
                },
            );
        }
        let foreign_memory =
            crate::DerivedWeightMemory::governed(&books, HolderId::new(44)).unwrap();
        let mut foreign = BlockQuantizedSwiGluFactory {
            memory: foreign_memory,
        }
        .create(&node, &[])
        .unwrap();
        let state = state.unwrap();
        let mut different_geometry = node.clone();
        different_geometry
            .attributes
            .insert("K".into(), Attribute::Int((k * 2) as i64));
        let mut different = factory.create(&different_geometry, &[]).unwrap();
        assert!(
            !different
                .adopt_shareable_constant_state(state.clone())
                .unwrap()
        );
        assert!(
            foreign
                .adopt_shareable_constant_state(state.clone())
                .unwrap_err()
                .to_string()
                .contains("different derived-weight grant source")
        );
        drop(state);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn shortconv_integer_banks_keep_float32_conv_and_quantize_gated_intermediate() {
        let k = 512usize;
        let h = 64usize;
        let three_h = 3 * h;
        let n_out = 40usize;
        let k_conv = 3usize;
        let pad = k_conv - 1;
        let fmt_in = BlockFormat::Onnx(Format::Q4K);
        let fmt_out = BlockFormat::Q8_0;
        let node = |banks: &[&str], has_out: bool| {
            let mut attrs = integer_node_attrs(ActivationArithmetic::Q8K, banks);
            attrs.insert("K".into(), Attribute::Int(k as i64));
            attrs.insert("H".into(), Attribute::Int(h as i64));
            attrs.insert(
                "N_out".into(),
                Attribute::Int(if has_out { n_out } else { h } as i64),
            );
            attrs.insert("conv_kernel".into(), Attribute::Int(k_conv as i64));
            attrs.insert("has_out_proj".into(), Attribute::Int(i64::from(has_out)));
            let formats = if has_out {
                vec![b"gguf:q4_k".to_vec(), b"gguf:q8_0".to_vec()]
            } else {
                vec![b"gguf:q4_k".to_vec()]
            };
            attrs.insert("formats".into(), Attribute::Strings(formats));
            make_node(OP_SHORTCONV, attrs)
        };
        // q8_k cannot drive the Q8_0 out bank.
        let refused = node(&["q8_k", "q8_k"], true);
        let reason = BlockQuantizedShortConvFactory::default()
            .unsupported_reason(&refused, 21, &[], &[])
            .expect("q8_k on a Q8_0 out bank must fail closed");
        assert!(
            reason.contains("bank 1") && reason.contains("q8_k"),
            "{reason}"
        );

        let full_node = node(&["q8_k", "q8_0"], true);
        assert_eq!(
            BlockQuantizedShortConvFactory::default().unsupported_reason(&full_node, 21, &[], &[]),
            None
        );
        let full = BlockQuantizedShortConvFactory::default()
            .build(&full_node)
            .unwrap();
        let gated_only = BlockQuantizedShortConvFactory::default()
            .create(&node(&["q8_k"], false), &[])
            .unwrap();
        // Constant weights: the q8_k Q4_K in bank uses its persistent rows8 repack.
        let mut gated_rows8 = BlockQuantizedShortConvFactory::default()
            .create(&node(&["q8_k"], false), &[])
            .unwrap();
        gated_rows8.set_constant_inputs(&[false, true, true]);

        let w_in = rand_packed_finite(fmt_in, k, three_h, 1901);
        let w_out = rand_packed_finite(fmt_out, h, n_out, 1902);
        let conv_w = rand_f32(h * k_conv, 1903);
        let s_win = [three_h, k.div_ceil(fmt_in.qk()), fmt_in.block_bytes()];
        let s_wout = [n_out, h.div_ceil(fmt_out.qk()), fmt_out.block_bytes()];
        let s_cw = [h, 1, k_conv];
        let st_w = |s: &[usize; 3]| [(s[1] * s[2]) as i64, s[2] as i64, 1i64];
        let (st_win, st_wout) = (st_w(&s_win), st_w(&s_wout));
        let st_cw = [k_conv as i64, k_conv as i64, 1];

        // The gated intermediate is cubic in x (C * conv(B * x) of three K=512
        // Q4_K projections), so unscaled rand_f32 inputs (|x| < 2) push its q8_0
        // block scale past f16::MAX. The out bank must fail closed on that.
        {
            let seq = 1usize;
            let x = rand_f32(seq * k, 2000 + seq as u64);
            let (x_shape, st_x) = ([1, seq, k], [(seq * k) as i64, k as i64, 1]);
            let (y_s, p_s) = ([1, seq, n_out], [1, h, pad]);
            let mut y = vec![0.0f32; seq * n_out];
            let mut state = vec![0.0f32; h * pad];
            let inputs = [
                test_view(&x, &x_shape, &st_x),
                test_view(&w_in, &s_win, &st_win),
                test_view(&conv_w, &s_cw, &st_cw),
                TensorView::absent(DataType::Float32),
                test_view(&w_out, &s_wout, &st_wout),
            ];
            let mut outputs = [test_mut(&mut y, &y_s), test_mut(&mut state, &p_s)];
            let err = full
                .execute(&inputs, &mut outputs)
                .expect_err("an unrepresentable q8_0 activation scale must fail closed");
            assert!(
                format!("{err:?}").contains("cannot be stored as finite nonzero f16"),
                "{err:?}"
            );
        }

        // Representability bound for the parity runs below. rand_packed Q4_K
        // weights satisfy |w| <= d*63*15 + dmin*63 < 123 (d < 0.125,
        // dmin < 0.0625), so with |x| < 2a every in-projection output is
        // bounded by B = 512 * 123 * 2a, and |gated| <= B * (3 * 2) * B^2 = 6B^3
        // (|conv_w| < 2, k_conv = 3). An f16-finite q8_0 scale needs
        // 6B^3 / 127 <= 65504, i.e. a <= 8.8e-4; a = 2^-11 leaves ~6x margin
        // and, being a power of two, rescales the inputs exactly.
        const X_SCALE: f32 = 1.0 / 2048.0;
        for &seq in &[1usize, 5] {
            let x: Vec<f32> = rand_f32(seq * k, 2000 + seq as u64)
                .into_iter()
                .map(|v| v * X_SCALE)
                .collect();
            let x_shape = [1, seq, k];
            let st_x = [(seq * k) as i64, k as i64, 1];
            let p_s = [1, h, pad];

            // Reference: integer in-projection, then the float32 conv in kernel order.
            let bcx = ref_project_arithmetic(
                ActivationArithmetic::Q8K,
                fmt_in,
                &w_in,
                &x,
                seq,
                k,
                three_h,
                None,
            );
            let mut gated_ref = vec![0.0f32; seq * h];
            for c in 0..h {
                let bx: Vec<f32> = (0..seq)
                    .map(|t| bcx[t * three_h + c] * bcx[t * three_h + 2 * h + c])
                    .collect();
                for t in 0..seq {
                    let mut acc = 0.0f32;
                    for k_i in 0..k_conv {
                        let pos = t + k_i;
                        let val = if pos < pad { 0.0 } else { bx[pos - pad] };
                        acc += conv_w[c * k_conv + k_i] * val;
                    }
                    gated_ref[t * h + c] = bcx[t * three_h + h + c] * acc;
                }
            }

            let mut gated = vec![0.0f32; seq * h];
            let mut state_a = vec![0.0f32; h * pad];
            {
                let inputs = [
                    test_view(&x, &x_shape, &st_x),
                    test_view(&w_in, &s_win, &st_win),
                    test_view(&conv_w, &s_cw, &st_cw),
                ];
                let y_s = [1, seq, h];
                let mut outputs = [test_mut(&mut gated, &y_s), test_mut(&mut state_a, &p_s)];
                gated_only.execute(&inputs, &mut outputs).unwrap();
            }
            for (idx, (&e, &g)) in gated_ref.iter().zip(&gated).enumerate() {
                assert_eq!(e.to_bits(), g.to_bits(), "gated seq={seq} idx={idx}");
            }
            // Every q8_0 block the out bank quantizes meets the production scale
            // contract (finite, nonzero once stored as f16).
            for (block, values) in gated.chunks(32).enumerate() {
                let scale = values.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                let stored = half::f16::from_f32(scale);
                assert!(
                    stored.is_finite() && stored != half::f16::ZERO,
                    "seq={seq} gated block {block} q8_0 scale {scale} is not a finite nonzero f16; \
                     re-derive X_SCALE"
                );
            }
            assert!(
                state_a.iter().any(|&v| v != 0.0),
                "seq={seq} retained conv state must be nonzero"
            );
            {
                let mut repacked = vec![f32::NAN; seq * h];
                let mut state_r = vec![f32::NAN; h * pad];
                let inputs = [
                    test_view(&x, &x_shape, &st_x),
                    test_view(&w_in, &s_win, &st_win),
                    test_view(&conv_w, &s_cw, &st_cw),
                ];
                let y_s = [1, seq, h];
                let mut outputs = [test_mut(&mut repacked, &y_s), test_mut(&mut state_r, &p_s)];
                gated_rows8.execute(&inputs, &mut outputs).unwrap();
                assert_eq!(
                    repacked.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    gated.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "rows8 gated seq={seq}"
                );
                assert_eq!(
                    state_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    state_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "rows8 state seq={seq}"
                );
            }

            // The out bank quantizes the freshly gated intermediate.
            let expected = ref_project_arithmetic(
                ActivationArithmetic::Q8_0,
                fmt_out,
                &w_out,
                &gated,
                seq,
                h,
                n_out,
                None,
            );
            let mut actual = vec![0.0f32; seq * n_out];
            let mut state_b = vec![0.0f32; h * pad];
            {
                let inputs = [
                    test_view(&x, &x_shape, &st_x),
                    test_view(&w_in, &s_win, &st_win),
                    test_view(&conv_w, &s_cw, &st_cw),
                    TensorView::absent(DataType::Float32),
                    test_view(&w_out, &s_wout, &st_wout),
                ];
                let y_s = [1, seq, n_out];
                let mut outputs = [test_mut(&mut actual, &y_s), test_mut(&mut state_b, &p_s)];
                full.execute(&inputs, &mut outputs).unwrap();
            }
            for (idx, (&e, &g)) in expected.iter().zip(&actual).enumerate() {
                assert_eq!(e.to_bits(), g.to_bits(), "out seq={seq} idx={idx}");
            }
            // Exact bound workspace: bcx/gated regions plus the quantized region
            // reused for x and then the gated intermediate; outputs and state
            // must match the owned-scratch run bit for bit.
            let owned: Vec<u32> = actual.iter().chain(&state_b).map(|v| v.to_bits()).collect();
            let layout = full.workspace_for_batch_seq(1, seq).unwrap();
            assert_exact_workspace_and_short_refusal(
                &format!("ShortConv seq={seq}"),
                layout.bytes(),
                &owned,
                |view| {
                    let mut y = vec![f32::NAN; seq * n_out];
                    let mut state = vec![f32::NAN; h * pad];
                    {
                        let inputs = [
                            test_view(&x, &x_shape, &st_x),
                            test_view(&w_in, &s_win, &st_win),
                            test_view(&conv_w, &s_cw, &st_cw),
                            TensorView::absent(DataType::Float32),
                            test_view(&w_out, &s_wout, &st_wout),
                        ];
                        let y_s = [1, seq, n_out];
                        let mut outputs = [test_mut(&mut y, &y_s), test_mut(&mut state, &p_s)];
                        full.execute_impl(&inputs, &mut outputs, Some(view))?;
                    }
                    Ok(y.iter().chain(&state).map(|v| v.to_bits()).collect())
                },
            );
            // Recurrent state stays float32 and independent of the out bank.
            assert_eq!(state_a, state_b);
        }
    }

    #[test]
    fn shortconv_chunked_equals_autoregressive_step_by_step_and_handles_aliased_state() {
        let b = 2usize;
        let k = 256usize;
        let h = 64usize;
        let n_out = 64usize;
        let k_conv = 7usize;
        let pad = k_conv - 1;
        let fmt_in = BlockFormat::Onnx(Format::Q4K);
        let fmt_out = BlockFormat::Q8_0;

        let mut attrs = BTreeMap::new();
        attrs.insert("K".into(), Attribute::Int(k as i64));
        attrs.insert("H".into(), Attribute::Int(h as i64));
        attrs.insert("N_out".into(), Attribute::Int(n_out as i64));
        attrs.insert("conv_kernel".into(), Attribute::Int(k_conv as i64));
        attrs.insert("dilation".into(), Attribute::Int(1));
        attrs.insert("has_out_proj".into(), Attribute::Int(1));
        attrs.insert("piece_order".into(), Attribute::Ints(vec![0, 2, 1]));
        attrs.insert(
            "formats".into(),
            Attribute::Strings(vec![b"gguf:q4_k".to_vec(), b"gguf:q8_0".to_vec()]),
        );
        attrs.insert(
            "activation_arithmetic".into(),
            Attribute::String(b"float32".to_vec()),
        );
        attrs.insert("block_layout_version".into(), Attribute::Int(1));
        let kernel = BlockQuantizedShortConvFactory::default()
            .create(&make_node(OP_SHORTCONV, attrs), &[])
            .unwrap();

        let w_in = rand_packed(fmt_in, k, 3 * h, 901);
        let w_out = rand_packed(fmt_out, h, n_out, 902);
        let conv_w = rand_f32(h * k_conv, 903);
        let seq_total = 9usize;
        let x_all = rand_f32(b * seq_total * k, 904);

        // Run full 9-token prefill in one chunk.
        let s_win = [3 * h, k.div_ceil(fmt_in.qk()), fmt_in.block_bytes()];
        let s_wout = [n_out, h.div_ceil(fmt_out.qk()), fmt_out.block_bytes()];
        let s_cw = [h, 1, k_conv];
        let st_win = [(s_win[1] * s_win[2]) as i64, s_win[2] as i64, 1];
        let st_wout = [(s_wout[1] * s_wout[2]) as i64, s_wout[2] as i64, 1];
        let st_cw = [k_conv as i64, k_conv as i64, 1];

        let x_chunk_shape = [b, seq_total, k];
        let st_x_chunk = [(seq_total * k) as i64, k as i64, 1];
        let mut y_chunk = vec![0.0f32; b * seq_total * n_out];
        let mut state_chunk = vec![0.0f32; b * h * pad];
        {
            let inputs = [
                view_f32(&x_all, &x_chunk_shape, &st_x_chunk),
                view_u8(&w_in, &s_win, &st_win),
                view_f32(&conv_w, &s_cw, &st_cw),
                TensorView::absent(DataType::Float32),
                view_u8(&w_out, &s_wout, &st_wout),
            ];
            let y_s = [b, seq_total, n_out];
            let st_yc = [(seq_total * n_out) as i64, n_out as i64, 1];
            let p_s = [b, h, pad];
            let st_pc = [(h * pad) as i64, pad as i64, 1];
            let mut outputs = [
                mut_f32(&mut y_chunk, &y_s, &st_yc),
                mut_f32(&mut state_chunk, &p_s, &st_pc),
            ];
            use crate::kernels::testutil::PreparedTestKernel;
            (*kernel).execute_prepared(&inputs, &mut outputs).unwrap();
        }

        // Run step-by-step (`S = 1`) WITH in-place aliased `past_state` == `present_state` buffer!
        let mut rolling_state = vec![0.0f32; b * h * pad];
        let mut y_steps = vec![0.0f32; b * seq_total * n_out];
        let state_shape = [b, h, pad];
        let st_state = [(h * pad) as i64, pad as i64, 1];
        for step in 0..seq_total {
            let mut x_step = vec![0.0f32; b * k];
            for bi in 0..b {
                x_step[bi * k..(bi + 1) * k].copy_from_slice(
                    &x_all[(bi * seq_total + step) * k..(bi * seq_total + step + 1) * k],
                );
            }
            let x_s = [b, 1, k];
            let st_x = [k as i64, k as i64, 1];
            let mut y_one = vec![0.0f32; b * n_out];
            let y_s = [b, 1, n_out];
            let st_y = [n_out as i64, n_out as i64, 1];

            // Intentionally alias `past_view` and `present_mut` onto `rolling_state`
            // just like persistent `DeviceIoBinding` does during decode!
            let state_ptr = rolling_state.as_mut_ptr();
            let past_view = TensorView::new(
                nxrt_ep_api::DevicePtr(state_ptr.cast()),
                DataType::Float32,
                &state_shape,
                &st_state,
                nxrt_ep_api::DeviceId::cpu(),
            );
            let present_mut = TensorMut::new(
                nxrt_ep_api::DevicePtrMut(state_ptr.cast()),
                DataType::Float32,
                &state_shape,
                &st_state,
                nxrt_ep_api::DeviceId::cpu(),
            );
            let inputs = [
                view_f32(&x_step, &x_s, &st_x),
                view_u8(&w_in, &s_win, &st_win),
                view_f32(&conv_w, &s_cw, &st_cw),
                past_view,
                view_u8(&w_out, &s_wout, &st_wout),
            ];
            let mut outputs = [mut_f32(&mut y_one, &y_s, &st_y), present_mut];
            use crate::kernels::testutil::PreparedTestKernel;
            (*kernel).execute_prepared(&inputs, &mut outputs).unwrap();

            for bi in 0..b {
                y_steps[(bi * seq_total + step) * n_out..(bi * seq_total + step + 1) * n_out]
                    .copy_from_slice(&y_one[bi * n_out..(bi + 1) * n_out]);
            }
        }

        // For `rows == 1` vs `rows == 18` (`B=2, S=9`), `Q4_K`/`Q8_0` accumulation order is
        // identical to within <= 1e-6 (in fact 0 ULP because both use `4x8` 32-wide K reduction!).
        for (idx, (&yc, &ys)) in y_chunk.iter().zip(&y_steps).enumerate() {
            assert!(yc.is_finite(), "ShortConv nonfinite output at {idx}: {yc}");
            assert_eq!(
                yc.to_bits(),
                ys.to_bits(),
                "ShortConv output bit mismatch at {idx}: chunk={yc} step={ys}"
            );
        }
        for (idx, (&sc, &ss)) in state_chunk.iter().zip(&rolling_state).enumerate() {
            assert_eq!(
                sc.to_bits(),
                ss.to_bits(),
                "ShortConv rolling state bit mismatch at {idx}: chunk={sc} step={ss}"
            );
        }
    }

    #[test]
    fn multi_matmul_f16_and_bf16_match_unfused_block_quantized_matmul_bits() {
        use crate::kernels::testutil::{Owned, PreparedTestKernel};

        let k = 256usize;
        let ns = [96usize, 32usize, 32usize];
        let fmt_names: [&[u8]; 3] = [b"gguf:q4_k", b"gguf:q6_k", b"gguf:q8_0"];
        let fmts = [
            BlockFormat::Onnx(Format::Q4K),
            BlockFormat::Q6K,
            BlockFormat::Q8_0,
        ];

        let mut multi_attrs = BTreeMap::new();
        multi_attrs.insert("K".into(), Attribute::Int(k as i64));
        multi_attrs.insert(
            "ns".into(),
            Attribute::Ints(ns.iter().map(|&n| n as i64).collect()),
        );
        multi_attrs.insert(
            "formats".into(),
            Attribute::Strings(fmt_names.iter().map(|f| f.to_vec()).collect()),
        );
        multi_attrs.insert(
            "activation_arithmetic".into(),
            Attribute::String(b"float32".to_vec()),
        );
        multi_attrs.insert("block_layout_version".into(), Attribute::Int(1));
        multi_attrs.insert(
            nxrt_optimizer::quantized_matmul::STREAM_DECODED_ROWS.into(),
            Attribute::Int(1),
        );
        let multi_kernel = BlockQuantizedMultiMatMulFactory::default()
            .create(&make_node(OP_MULTI, multi_attrs), &[])
            .unwrap();

        let reg = crate::kernels::build_cpu_registry().unwrap();
        let bqmm_factory = reg
            .lookup("BlockQuantizedMatMul", RUNTIME_DOMAIN, 1)
            .expect("BlockQuantizedMatMul factory registered");
        let standalone_kernels: Vec<_> = (0..3)
            .map(|bi| {
                let mut attrs = BTreeMap::new();
                attrs.insert("K".into(), Attribute::Int(k as i64));
                attrs.insert("N".into(), Attribute::Int(ns[bi] as i64));
                attrs.insert("format".into(), Attribute::String(fmt_names[bi].to_vec()));
                attrs.insert(
                    "activation_arithmetic".into(),
                    Attribute::String(b"float32".to_vec()),
                );
                attrs.insert("block_layout_version".into(), Attribute::Int(1));
                attrs.insert(
                    nxrt_optimizer::quantized_matmul::STREAM_DECODED_ROWS.into(),
                    Attribute::Int(1),
                );
                bqmm_factory
                    .create(&make_node("BlockQuantizedMatMul", attrs), &[])
                    .unwrap()
            })
            .collect();

        let w0 = rand_packed(fmts[0], k, ns[0], 1101);
        let w1 = rand_packed(fmts[1], k, ns[1], 1102);
        let w2 = rand_packed(fmts[2], k, ns[2], 1103);
        let b0_f32 = rand_f32(ns[0], 1104);
        let b2_f32 = rand_f32(ns[2], 1105);

        let s_w0 = [ns[0], k.div_ceil(fmts[0].qk()), fmts[0].block_bytes()];
        let s_w1 = [ns[1], k.div_ceil(fmts[1].qk()), fmts[1].block_bytes()];
        let s_w2 = [ns[2], k.div_ceil(fmts[2].qk()), fmts[2].block_bytes()];
        let st_w = |s: &[usize; 3]| [(s[1] * s[2]) as i64, s[2] as i64, 1i64];
        let sw0 = st_w(&s_w0);
        let sw1 = st_w(&s_w1);
        let sw2 = st_w(&s_w2);

        for dtype in [DataType::Float16, DataType::BFloat16] {
            let b0 = match dtype {
                DataType::Float16 => Owned::f16(&[ns[0]], &b0_f32),
                DataType::BFloat16 => Owned::bf16(&[ns[0]], &b0_f32),
                _ => unreachable!(),
            };
            let b2 = match dtype {
                DataType::Float16 => Owned::f16(&[ns[2]], &b2_f32),
                DataType::BFloat16 => Owned::bf16(&[ns[2]], &b2_f32),
                _ => unreachable!(),
            };
            for &rows in &[1usize, 2usize, 17usize] {
                let x_f32 = rand_f32(rows * k, 1200 + rows as u64);
                let x = match dtype {
                    DataType::Float16 => Owned::f16(&[rows, k], &x_f32),
                    DataType::BFloat16 => Owned::bf16(&[rows, k], &x_f32),
                    _ => unreachable!(),
                };

                let mut want0 = Owned::zeros(dtype, &[rows, ns[0]]);
                let mut want1 = Owned::zeros(dtype, &[rows, ns[1]]);
                let mut want2 = Owned::zeros(dtype, &[rows, ns[2]]);
                (*standalone_kernels[0])
                    .execute_prepared(
                        &[x.view(), view_u8(&w0, &s_w0, &sw0), b0.view()],
                        &mut [want0.view_mut()],
                    )
                    .unwrap();
                (*standalone_kernels[1])
                    .execute_prepared(
                        &[x.view(), view_u8(&w1, &s_w1, &sw1)],
                        &mut [want1.view_mut()],
                    )
                    .unwrap();
                (*standalone_kernels[2])
                    .execute_prepared(
                        &[x.view(), view_u8(&w2, &s_w2, &sw2), b2.view()],
                        &mut [want2.view_mut()],
                    )
                    .unwrap();

                let mut got0 = Owned::zeros(dtype, &[rows, ns[0]]);
                let mut got1 = Owned::zeros(dtype, &[rows, ns[1]]);
                let mut got2 = Owned::zeros(dtype, &[rows, ns[2]]);
                let inputs = [
                    x.view(),
                    view_u8(&w0, &s_w0, &sw0),
                    b0.view(),
                    view_u8(&w1, &s_w1, &sw1),
                    TensorView::absent(dtype),
                    view_u8(&w2, &s_w2, &sw2),
                    b2.view(),
                ];
                let mut outputs = [got0.view_mut(), got1.view_mut(), got2.view_mut()];
                (*multi_kernel)
                    .execute_prepared(&inputs, &mut outputs)
                    .unwrap();

                for (bi, want) in [&want0, &want1, &want2].into_iter().enumerate() {
                    for pair in want.bytes.chunks_exact(2) {
                        let bits = u16::from_le_bytes([pair[0], pair[1]]);
                        let finite = match dtype {
                            DataType::Float16 => (bits & 0x7C00) != 0x7C00,
                            DataType::BFloat16 => (bits & 0x7F80) != 0x7F80,
                            _ => unreachable!(),
                        };
                        assert!(
                            finite,
                            "{dtype:?} rows={rows} bank{bi} produced nonfinite reference bits 0x{bits:04x}"
                        );
                    }
                }
                assert_eq!(
                    got0.bytes, want0.bytes,
                    "{dtype:?} rows={rows} bank0 bit mismatch"
                );
                assert_eq!(
                    got1.bytes, want1.bytes,
                    "{dtype:?} rows={rows} bank1 bit mismatch"
                );
                assert_eq!(
                    got2.bytes, want2.bytes,
                    "{dtype:?} rows={rows} bank2 bit mismatch"
                );
            }
        }
    }
}
