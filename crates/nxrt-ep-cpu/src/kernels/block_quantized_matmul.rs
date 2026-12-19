//! Correctness-first `BlockQuantizedMatMul` for native GGUF block formats.
//!
//! The packed weight tensor keeps llama.cpp's serialized block layout. MXFP4
//! decoding follows OCP MX E2M1/E8M0 and llama.cpp's `block_mxfp4`; IQ
//! decoding follows llama.cpp's native super-block layouts and audited grids.
//! Default float32 arithmetic retains dense-cache and bounded decoded-row
//! execution. Explicit q8_0 activation arithmetic uses shared compressed integer
//! block dots and caller-owned activation scratch; it never selects dense-f32
//! compute based on cache admission.

use super::weight_cache::{
    WeightCache, WeightCacheStatus, WeightLoad, WeightPreparation, WeightSpec,
};

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorBacking, TensorMetadata, TensorMut, TensorView,
    WorkspaceLayout, WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{DataType, Node};
use nxrt_quantization::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XS_SIGNS, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    IQ4_NL_CODEBOOK,
};
use rayon::prelude::*;

use super::check_arity;
use super::decoded_projection::ProjectionScratch;
use super::matmul::dense_workspace;
#[cfg(test)]
use super::matmul::gemm_with_backend;
use super::packed_bytes::{PackedByteDigest, PackedByteSource};
use super::packed_projection::{self, PackedProjectionPlan, validate_format};
use super::projection_input::ProjectionInput;
use crate::dtype::write_dense_f32_narrow;
use nxrt_ep_ops::block_dequant::{decode_e2m1, decode_e8m0_scale};
use nxrt_ir::packed_arithmetic::ActivationArithmetic;

const OP: &str = "BlockQuantizedMatMul";
const DOMAIN: &str = nxrt_ir::RUNTIME_DOMAIN;

const MXFP4_QK: usize = 32;
const MXFP4_BLOCK_BYTES: usize = 17;
const IQ4_NL_QK: usize = 32;
const IQ4_NL_BLOCK_BYTES: usize = 18;
const IQ_SUPER_QK: usize = 256;
const IQ4_XS_BLOCK_BYTES: usize = 136;
const IQ3_S_BLOCK_BYTES: usize = 110;
const IQ3_XXS_BLOCK_BYTES: usize = 98;
const IQ2_S_BLOCK_BYTES: usize = 82;
const IQ2_XS_BLOCK_BYTES: usize = 74;
const IQ2_XXS_BLOCK_BYTES: usize = 66;
const IQ1_S_BLOCK_BYTES: usize = 50;
const IQ1_M_BLOCK_BYTES: usize = 56;
const Q2_K_BLOCK_BYTES: usize = 84;
const Q3_K_BLOCK_BYTES: usize = 110;
const Q5_K_BLOCK_BYTES: usize = 176;
const Q6_K_BLOCK_BYTES: usize = 210;
const Q8_0_QK: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;
const IQ1_S_DELTA: f32 = 0.125;
const IQ1_M_DELTA: f32 = 0.125;

pub static BLOCK_QUANT_MATMUL_CACHED_DENSE_TEST_HITS: AtomicUsize = AtomicUsize::new(0);
pub static BLOCK_QUANT_MATMUL_DENSE_EXPANSIONS: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
static BLOCK_QUANTIZED_MATMUL_DENSE_F32_TEST_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

// SIMD decoder uses doubled E2M1 integers with half the shared E8M0 scale.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const E2M1_DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

// Vendored byte-for-byte from llama.cpp commit b15ca938, ggml-common.h.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BlockFormat {
    Onnx(nxrt_ir::dequantize_packed::Format),
    Mxfp4,
    Iq4Nl,
    Iq4Xs,
    Iq3S,
    Iq3Xxs,
    Iq2S,
    Iq2Xs,
    Iq2Xxs,
    Iq1S,
    Iq1M,
    Q2K,
    Q3K,
    Q5K,
    Q6K,
    Q8_0,
}

impl BlockFormat {
    pub(crate) fn parse_projection(value: &str) -> Result<Self> {
        if let Some(format) = nxrt_ir::dequantize_packed::Format::parse(value) {
            return Ok(
                super::dequantize_packed::legacy_block_format(format).unwrap_or(Self::Onnx(format))
            );
        }
        Self::parse(value)
    }

    pub(super) fn parse(value: &str) -> Result<Self> {
        match value {
            "mxfp4" => Ok(Self::Mxfp4),
            "iq4_nl" => Ok(Self::Iq4Nl),
            "iq4_xs" => Ok(Self::Iq4Xs),
            "iq3_s" => Ok(Self::Iq3S),
            "iq3_xxs" => Ok(Self::Iq3Xxs),
            "iq2_s" => Ok(Self::Iq2S),
            "iq2_xs" => Ok(Self::Iq2Xs),
            "iq2_xxs" => Ok(Self::Iq2Xxs),
            "iq1_s" => Ok(Self::Iq1S),
            "iq1_m" => Ok(Self::Iq1M),
            "q2_k" => Ok(Self::Q2K),
            "q3_k" => Ok(Self::Q3K),
            "q5_k" => Ok(Self::Q5K),
            "q6_k" => Ok(Self::Q6K),
            "q8_0" => Ok(Self::Q8_0),
            _ => Err(error(format!(
                "unsupported format '{value}'; supported formats are mxfp4, iq4_nl, iq4_xs, iq3_s, iq3_xxs, iq2_s, iq2_xs, iq2_xxs, iq1_s, iq1_m, q2_k, q3_k, q5_k, q6_k, and q8_0"
            ))),
        }
    }

    pub(crate) fn qk(self) -> usize {
        match self {
            Self::Onnx(format) => format.block().0,
            Self::Mxfp4 => MXFP4_QK,
            Self::Iq4Nl => IQ4_NL_QK,
            Self::Iq4Xs
            | Self::Iq3S
            | Self::Iq3Xxs
            | Self::Iq2S
            | Self::Iq2Xs
            | Self::Iq2Xxs
            | Self::Iq1S
            | Self::Iq1M
            | Self::Q2K
            | Self::Q3K
            | Self::Q5K
            | Self::Q6K => IQ_SUPER_QK,
            Self::Q8_0 => Q8_0_QK,
        }
    }

    pub(crate) fn block_bytes(self) -> usize {
        match self {
            Self::Onnx(format) => format.block().1,
            Self::Mxfp4 => MXFP4_BLOCK_BYTES,
            Self::Iq4Nl => IQ4_NL_BLOCK_BYTES,
            Self::Iq4Xs => IQ4_XS_BLOCK_BYTES,
            Self::Iq3S => IQ3_S_BLOCK_BYTES,
            Self::Iq3Xxs => IQ3_XXS_BLOCK_BYTES,
            Self::Iq2S => IQ2_S_BLOCK_BYTES,
            Self::Iq2Xs => IQ2_XS_BLOCK_BYTES,
            Self::Iq2Xxs => IQ2_XXS_BLOCK_BYTES,
            Self::Iq1S => IQ1_S_BLOCK_BYTES,
            Self::Iq1M => IQ1_M_BLOCK_BYTES,
            Self::Q2K => Q2_K_BLOCK_BYTES,
            Self::Q3K => Q3_K_BLOCK_BYTES,
            Self::Q5K => Q5_K_BLOCK_BYTES,
            Self::Q6K => Q6_K_BLOCK_BYTES,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
        }
    }

    pub(super) fn scalar_decoder(self) -> fn(&[u8], &mut [f32]) {
        match self {
            Self::Onnx(format) => super::dequantize_packed::decoder(format),
            Self::Mxfp4 => decode_mxfp4_block,
            Self::Iq4Nl => decode_iq4_nl_block,
            Self::Iq4Xs => decode_iq4_xs_block,
            Self::Iq3S => decode_iq3_s_block,
            Self::Iq3Xxs => decode_iq3_xxs_block,
            Self::Iq2S => decode_iq2_s_block,
            Self::Iq2Xs => decode_iq2_xs_block,
            Self::Iq2Xxs => decode_iq2_xxs_block,
            Self::Iq1S => decode_iq1_s_block,
            Self::Iq1M => decode_iq1_m_block,
            Self::Q2K => decode_q2_k_block,
            Self::Q3K => decode_q3_k_block,
            Self::Q5K => decode_q5_k_block,
            Self::Q6K => decode_q6_k_block,
            Self::Q8_0 => decode_q8_0_block,
        }
    }

    fn decoder(self) -> fn(&[u8], &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return match self {
                Self::Mxfp4 => decode_mxfp4_block_avx2_dispatch,
                Self::Iq4Nl => decode_iq4_nl_block_avx2_dispatch,
                Self::Iq4Xs => decode_iq4_xs_block_avx2_dispatch,
                _ => self.scalar_decoder(),
            };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return match self {
                Self::Mxfp4 => decode_mxfp4_block_neon_dispatch,
                Self::Iq4Nl => decode_iq4_nl_block_neon_dispatch,
                Self::Iq4Xs => decode_iq4_xs_block_neon_dispatch,
                _ => self.scalar_decoder(),
            };
        }
        self.scalar_decoder()
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct InputStaging {
    activation: usize,
    bias: usize,
}

impl InputStaging {
    fn for_sources(
        rows: usize,
        activation: &ProjectionInput<'_>,
        bias: Option<&ProjectionInput<'_>>,
    ) -> Self {
        if rows == 0 {
            return Self::default();
        }
        Self {
            activation: activation.staging_elements(),
            bias: bias.map_or(0, ProjectionInput::staging_elements),
        }
    }
}

enum DenseAdmission {
    Streamed,
    Required {
        bytes: usize,
        ticket: Option<WeightPreparation<DenseWeightCacheKey, Vec<f32>>>,
    },
}
struct PreparedProjection {
    rows: usize,
    packed_bytes: usize,
    staging: InputStaging,
    minimum: WorkspaceLayout<5>,
    preferred: WorkspaceLayout<5>,
    matrix: Option<dense_workspace::Plan>,
    result_elements: usize,
    projection: PackedProjectionPlan,
    dense: DenseAdmission,
}
impl PreparedProjection {
    fn requirement(&self) -> WorkspaceRequirement {
        WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::exact(self.minimum.bytes() as u64),
            alignment: self.minimum.alignment(),
            ..WorkspaceRequirement::NONE
        }
    }

    fn layout(&self, workspace: Option<WorkspaceView>) -> WorkspaceLayout<5> {
        if self.preferred.bind(workspace).is_ok() {
            self.preferred
        } else {
            self.minimum
        }
    }

    fn preparation(&self) -> Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        Ok(match self.dense {
            DenseAdmission::Streamed => {
                nxrt_ep_api::WorkspaceExecutionPreparation::Ready(self.requirement())
            }
            DenseAdmission::Required { .. } => {
                nxrt_ep_api::WorkspaceExecutionPreparation::HostAdmission(
                    nxrt_ep_api::HostAdmissionRequirement::new(self.requirement())?,
                )
            }
        })
    }
}

/// Optional fused unary activation epilogue applied on L1/L2-hot output strips
/// of `BlockQuantizedMatMul`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum PackedEpilogue {
    #[default]
    None,
    GeluErf,
    GeluTanh,
    Silu,
}

impl PackedEpilogue {
    pub(crate) fn parse_optional(node: &Node) -> Result<Self> {
        match node.attr("epilogue") {
            None => Ok(Self::None),
            Some(attr) => match attr.as_str() {
                Some("none") => Ok(Self::None),
                Some("gelu_erf") => Ok(Self::GeluErf),
                Some("gelu_tanh") => Ok(Self::GeluTanh),
                Some("silu") => Ok(Self::Silu),
                Some(other) => Err(error(format!(
                    "unsupported BlockQuantizedMatMul epilogue '{other}'; expected 'none', 'gelu_erf', 'gelu_tanh', or 'silu'"
                ))),
                None => Err(error("attribute 'epilogue' must be a UTF-8 string")),
            },
        }
    }

    #[inline]
    pub(crate) fn apply_in_place(self, buf: &mut [f32]) {
        if buf.is_empty() || matches!(self, Self::None) {
            return;
        }
        const PAR_CHUNK: usize = 4096;
        let eval_chunk = |slice: &mut [f32]| {
            let mut tmp = [0.0f32; 512];
            for sub in slice.chunks_mut(512) {
                let n = sub.len();
                tmp[..n].copy_from_slice(sub);
                match self {
                    Self::None => {}
                    Self::GeluErf => {
                        super::simd_activations::erf_gelu_f32_slice(&tmp[..n], sub);
                    }
                    Self::GeluTanh => {
                        super::simd_activations::tanh_gelu_f32_slice(&tmp[..n], sub);
                    }
                    Self::Silu => {
                        super::activations::silu_f32_chunk(&tmp[..n], sub);
                    }
                }
            }
        };
        let pool_width = super::decoded_projection::active_projection_pool_width();
        if buf.len() >= PAR_CHUNK * 2 && pool_width > 1 {
            #[derive(Clone, Copy)]
            struct SendF32Ptr(*mut f32);
            // SAFETY: Each tile `idx` accesses the disjoint slice
            // `[idx * PAR_CHUNK .. ((idx + 1) * PAR_CHUNK).min(len)]`, and
            // `run_bounded_fused_tiles` blocks synchronously before returning.
            unsafe impl Send for SendF32Ptr {}
            unsafe impl Sync for SendF32Ptr {}

            let len = buf.len();
            let num_tiles = len.div_ceil(PAR_CHUNK);
            let base = SendF32Ptr(buf.as_mut_ptr());
            run_bounded_fused_tiles(pool_width, num_tiles, |idx| {
                let ptr = base;
                let start = idx * PAR_CHUNK;
                let count = (len - start).min(PAR_CHUNK);
                // SAFETY: `start + count <= len`, and every `idx` in `0..num_tiles`
                // is claimed at most once by `run_bounded_fused_tiles`.
                let slice = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(start), count) };
                eval_chunk(slice);
            });
        } else {
            eval_chunk(buf);
        }
    }
}

struct BlockNodeState {
    cache: WeightCache<DenseWeightCacheKey>,
    /// Persistent explicit-q8_k Q4_K rows8 repack, governed like derived
    /// weights; pressure reclaim or a declined grant falls back to the
    /// original-layout tiled dots.
    rows8: WeightCache<Rows8Key, Vec<u8>>,
    identity: DenseWeightIdentity,
    epilogue: PackedEpilogue,
}
impl BlockNodeState {
    #[cfg(test)]
    fn new(cache: WeightCache<DenseWeightCacheKey>) -> Arc<Self> {
        Self::with_epilogue(cache, PackedEpilogue::None)
    }

    fn with_epilogue(
        cache: WeightCache<DenseWeightCacheKey>,
        epilogue: PackedEpilogue,
    ) -> Arc<Self> {
        let rows8 = WeightCache::new(cache.memory().clone(), usize::MAX);
        Arc::new(Self {
            cache,
            rows8,
            identity: Default::default(),
            epilogue,
        })
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct Rows8Key {
    source: Arc<DenseWeightCacheKey>,
    bytes: usize,
}
impl super::weight_cache::WeightCacheKey for Rows8Key {
    fn weight_bytes(&self) -> Result<usize> {
        Ok(self.bytes)
    }
}

/// The cached rows8 repack for `key`, else one governed load that repacks
/// `packed`; a declined grant returns `None` (callers use original-layout
/// dots) and retains nothing.
fn load_rows8(
    cache: &WeightCache<Rows8Key, Vec<u8>>,
    key: &Rows8Key,
    arithmetic: ActivationArithmetic,
    format: BlockFormat,
    packed: &[u8],
    k: usize,
    n: usize,
) -> Result<Option<Arc<super::weight_cache::GrantedWeight<Vec<u8>>>>> {
    if let Some(weight) = cache.get(key) {
        return Ok(Some(weight));
    }
    match cache.load_group(&[WeightSpec::cached(key)?], |_, target| {
        packed_projection::q8_k_rows8::repack_for(arithmetic, format, packed, k, n, target)
    })? {
        WeightLoad::Ready(mut loaded) => Ok(Some(loaded.weights.remove(0))),
        WeightLoad::Declined(reason) => {
            let bytes = key.bytes;
            nxrt_ep_api::record_kernel_variant!(
                "packed_projection.q8_k.rows8_declined",
                "persistent rows8 repack grant of {bytes} bytes declined: {reason}; using original-layout tiled dots"
            );
            Ok(None)
        }
    }
}

/// Governed persistent rows8 repack for one explicit integer (`q8_k` / `q8_0`)
/// weight slot of a fused operator bank: the same identity, [`Rows8Key`] and
/// derived-weight admission as standalone BlockQuantizedMatMul, owned per bank
/// so each constant bank weight is repacked at most once.
pub(super) struct Rows8Bank {
    identity: DenseWeightIdentity,
    cache: WeightCache<Rows8Key, Vec<u8>>,
    arithmetic: ActivationArithmetic,
    format: BlockFormat,
    k: usize,
    n: usize,
    bytes: usize,
}
impl Rows8Bank {
    pub(super) fn can_share_with(&self, other: &Self) -> Result<bool> {
        if (self.arithmetic, self.format, self.k, self.n)
            != (other.arithmetic, other.format, other.k, other.n)
        {
            return Ok(false);
        }
        if !self.cache.shares_source_with(&other.cache) {
            return Err(error(
                "cannot adopt packed weight repacks from a different derived-weight grant source; create shape variants from clones of the same CpuMemoryResources",
            ));
        }
        Ok(true)
    }

    /// `None` unless `arithmetic`/`format`/`k`/`n` admit the rows8 repack.
    pub(super) fn new(
        memory: crate::DerivedWeightMemory,
        arithmetic: ActivationArithmetic,
        format: BlockFormat,
        k: usize,
        n: usize,
    ) -> Option<Self> {
        let bytes = packed_projection::q8_k_rows8::bytes_for(arithmetic, format, k, n)?;
        Some(Self {
            identity: Default::default(),
            cache: WeightCache::new(memory, usize::MAX),
            arithmetic,
            format,
            k,
            n,
            bytes,
        })
    }

    /// The repack of the constant weight `view` (whose host bytes are
    /// `packed`), built once per weight identity; `None` when the governed
    /// grant declines.
    pub(super) fn weight(
        &self,
        op: &'static str,
        view: &TensorView,
        packed: &[u8],
    ) -> Result<Option<Arc<super::weight_cache::GrantedWeight<Vec<u8>>>>> {
        let key = Rows8Key {
            source: self
                .identity
                .resolve(view, self.format, self.k, self.n, 0, None, || {
                    PackedByteSource::full(op, view)?.digest()
                })?,
            bytes: self.bytes,
        };
        load_rows8(
            &self.cache,
            &key,
            self.arithmetic,
            self.format,
            packed,
            self.k,
            self.n,
        )
    }

    #[cfg(test)]
    pub(super) fn stats(&self) -> (usize, usize) {
        self.cache.stats()
    }

    #[cfg(test)]
    pub(super) fn activity(&self) -> (usize, usize) {
        self.cache.activity()
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlockStateParameters {
    k: usize,
    n: usize,
    format: BlockFormat,
    arithmetic: ActivationArithmetic,
    epilogue: PackedEpilogue,
    cache_bytes: usize,
}
struct SharedBlockWeightState {
    parameters: BlockStateParameters,
    state: Arc<BlockNodeState>,
}

pub struct BlockQuantizedMatMulKernel {
    backend: crate::backend::CpuBackend,
    k: usize,
    n: usize,
    format: BlockFormat,
    arithmetic: ActivationArithmetic,
    packed_b_constant: bool,
    prepared_projection: std::cell::RefCell<Option<PreparedProjection>>,
    node_state: Arc<BlockNodeState>,
}

pub struct BlockQuantizedMatMulFactory {
    backend: crate::backend::CpuBackend,
    memory: crate::DerivedWeightMemory,
    cache_bytes: usize,
}

pub(crate) fn packed_matmul_layout(name: &str) -> Option<(usize, usize)> {
    let format = BlockFormat::parse_projection(name).ok()?;
    Some((format.qk(), format.block_bytes()))
}

/// Whether this CPU kernel implements explicit `arithmetic` for a projection
/// weight format string.
pub(crate) fn implements_packed_arithmetic(arithmetic: ActivationArithmetic, name: &str) -> bool {
    BlockFormat::parse_projection(name)
        .is_ok_and(|format| validate_format(arithmetic, format).is_ok())
}

impl BlockQuantizedMatMulFactory {
    pub(super) fn new(
        memory: crate::DerivedWeightMemory,
        cache_bytes: usize,
        backend: crate::backend::CpuBackend,
    ) -> Self {
        Self {
            backend,
            memory,
            cache_bytes,
        }
    }
}

impl KernelFactory for BlockQuantizedMatMulFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _dtypes: &[DataType],
    ) -> Option<String> {
        packed_configuration(node).err().map(|e| e.to_string())
    }
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let k = required_positive_attr(node, "K")?;
        let n = required_positive_attr(node, "N")?;

        let (format, arithmetic, epilogue) = packed_configuration(node)?;

        Ok(Box::new(BlockQuantizedMatMulKernel {
            backend: self.backend,
            k,
            n,
            format,
            arithmetic,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::with_epilogue(
                WeightCache::new(
                    self.memory.clone(),
                    if node
                        .attr(nxrt_optimizer::quantized_matmul::STREAM_DECODED_ROWS)
                        .and_then(|a| a.as_int())
                        == Some(1)
                    {
                        0
                    } else {
                        self.cache_bytes
                    },
                ),
                epilogue,
            ),
        }))
    }
}

fn packed_configuration(
    node: &Node,
) -> Result<(BlockFormat, ActivationArithmetic, PackedEpilogue)> {
    let arithmetic = ActivationArithmetic::from_node(node).map_err(error)?;
    let format = node
        .attr("format")
        .ok_or_else(|| error("missing required string attribute 'format'"))?
        .as_str()
        .ok_or_else(|| error("attribute 'format' must be a UTF-8 string"))
        .and_then(BlockFormat::parse_projection)?;
    validate_format(arithmetic, format)?;
    let epilogue = PackedEpilogue::parse_optional(node)?;
    if epilogue != PackedEpilogue::None && arithmetic != ActivationArithmetic::Float32 {
        return Err(error(format!(
            "BlockQuantizedMatMul epilogue {:?} currently requires activation_arithmetic='float32', got '{}'; integer epilogue executor is not wired",
            epilogue,
            arithmetic.name()
        )));
    }
    Ok((format, arithmetic, epilogue))
}

impl Kernel for BlockQuantizedMatMulKernel {
    fn shareable_constant_state(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        if !self.retains_derived_weights() {
            return None;
        }
        Some(Arc::new(SharedBlockWeightState {
            parameters: BlockStateParameters {
                k: self.k,
                n: self.n,
                format: self.format,
                arithmetic: self.arithmetic,
                epilogue: self.node_state.epilogue,
                cache_bytes: self.node_state.cache.byte_limit(),
            },
            state: Arc::clone(&self.node_state),
        }))
    }

    fn adopt_shareable_constant_state(
        &mut self,
        state: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        let Ok(shared) = Arc::downcast::<SharedBlockWeightState>(state) else {
            return Ok(false);
        };
        let parameters = BlockStateParameters {
            k: self.k,
            n: self.n,
            format: self.format,
            arithmetic: self.arithmetic,
            epilogue: self.node_state.epilogue,
            cache_bytes: self.node_state.cache.byte_limit(),
        };
        if !self.retains_derived_weights() || parameters != shared.parameters {
            return Ok(false);
        }
        if self.prepared_projection.get_mut().is_some() {
            return Err(error(
                "cannot adopt derived weight state while a projection plan or weight ticket is live; finish or discard that execution before rebinding",
            ));
        }
        if !self
            .node_state
            .cache
            .shares_source_with(&shared.state.cache)
        {
            return Err(error(
                "cannot adopt derived weights from a different derived-weight grant source; create shape variants from clones of the same CpuMemoryResources",
            ));
        }
        self.node_state = Arc::clone(&shared.state);
        Ok(true)
    }

    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        self.packed_b_constant = constant_inputs.get(1).copied().unwrap_or(false);
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        #[cfg(test)]
        WORKSPACE_METADATA_QUERIES.with(|queries| queries.set(queries.get() + 1));
        let rows = self.metadata_rows(inputs)?;
        if rows != 0 {
            return Ok(nxrt_ep_api::WorkspacePreparation::Deferred);
        }
        let requirement = self
            .plan_workspace(rows, 0, InputStaging::default())?
            .requirement();
        Ok(nxrt_ep_api::WorkspacePreparation::Ready(requirement))
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        _outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        _output_metadata: &[nxrt_ep_api::OutputMetadata<'_>],
        _cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        let previous = self.prepared_projection.borrow_mut().take();
        drop(previous);
        let rows = self.metadata_rows(metadata)?;
        let packed_bytes = self.packed_lane_bytes(rows, inputs)?;
        let activation = inputs.first().filter(|v| !v.is_absent()).ok_or_else(|| error("live workspace planning needs activation A; bind its Host tensor view before admission"))?;
        let activation = ProjectionInput::new(OP, "A", activation)?;
        let bias = inputs
            .get(2)
            .filter(|v| !v.is_absent())
            .map(|v| ProjectionInput::new(OP, "bias", v))
            .transpose()?;
        let staging = InputStaging::for_sources(rows, &activation, bias.as_ref());
        let mut prepared = self.plan_workspace(rows, packed_bytes, staging)?;
        let requirement = prepared.requirement();
        // Stream Q8_0 directly with NEON (and L1-tiled multi-row sdot for
        // prefill) instead of expanding into 3.76x larger dense f32 buffers
        // that thrash the weight cache and bloat RSS.
        let direct_neon_q8 = {
            #[cfg(target_arch = "aarch64")]
            {
                rows > 0
                    && self.arithmetic == ActivationArithmetic::Float32
                    && matches!(
                        self.format,
                        BlockFormat::Q8_0
                            | BlockFormat::Onnx(nxrt_ir::dequantize_packed::Format::Q8_0)
                    )
                    && self.k.is_multiple_of(Q8_0_QK)
                    && self.k.saturating_mul(self.n) >= 16 * 1024
                    && std::arch::is_aarch64_feature_detected!("neon")
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                false
            }
        };
        let dense = if rows > 0
            && !direct_neon_q8
            && self.arithmetic == ActivationArithmetic::Float32
            && requirement.capacity.minimum() > 0
        {
            // Full expansion is optional: a valid compressed minimum must not
            // become invalid merely because its f32 cache cannot be represented.
            self.k
                .checked_mul(self.n)
                .and_then(|elements| std::alloc::Layout::array::<f32>(elements).ok())
                .map(|layout| layout.size())
                .filter(|&bytes| bytes > 0 && bytes <= self.node_state.cache.byte_limit())
                .map_or(DenseAdmission::Streamed, |bytes| DenseAdmission::Required {
                    bytes,
                    ticket: None,
                })
        } else {
            DenseAdmission::Streamed
        };
        prepared.matrix = if matches!(dense, DenseAdmission::Required { .. }) {
            Some(dense_workspace::Plan::tiered(
                self.backend,
                rows,
                self.k,
                self.n,
                dense_workspace::Scheduling::Parallel,
            )?)
        } else {
            None
        };
        prepared.preferred = prepared
            .matrix
            .as_ref()
            .and_then(|matrix| {
                let mut regions = prepared.minimum.regions();
                let phase = matrix.region();
                regions[0] = std::alloc::Layout::from_size_align(
                    regions[0].size().max(phase.size()),
                    regions[0].align().max(phase.align()),
                )
                .ok()?;
                WorkspaceLayout::new(regions).ok()
            })
            .unwrap_or(prepared.minimum);
        prepared.dense = dense;
        let preparation = prepared.preparation()?;
        *self.prepared_projection.borrow_mut() = Some(prepared);
        Ok(preparation)
    }

    fn prepare_host_workspace_admission(
        &self,
        inputs: &[TensorView],
        offer: nxrt_ep_api::HostWorkspaceOffer,
        attempt: nxrt_ep_api::HostAdmissionAttempt,
    ) -> Result<nxrt_ep_api::HostAdmissionDecision> {
        use nxrt_ep_api::{HostAdmissionAttempt, HostAdmissionDecision};
        let (bytes, previous_ticket) = {
            let mut prepared = self.prepared_projection.borrow_mut();
            let prepared = prepared.as_mut().ok_or_else(|| error("Host admission has no live projection plan; prepare current inputs before admitting weights"))?;
            let DenseAdmission::Required { bytes, ticket } = &mut prepared.dense else {
                return Err(error(
                    "Host admission was requested for a streamed-only plan; use its Ready workspace preparation",
                ));
            };
            // Return the previous grant/fill permit before asking this cache
            // again. Cold tickets are owned and deliberately non-reentrant.
            (*bytes, ticket.take())
        };
        drop(previous_ticket);
        let packed = inputs.get(1).filter(|v| !v.is_absent()).ok_or_else(|| {
            error(
                "Host dense admission needs present packed_B storage; bind the packed weight view",
            )
        })?;
        let source = PackedByteSource::full(OP, packed)?;
        let key = if self.packed_b_constant {
            Some(self.node_state.identity.resolve(
                packed,
                self.format,
                self.k,
                self.n,
                0,
                None,
                || source.digest(),
            )?)
        } else {
            None
        };
        let preparation = self
            .node_state
            .cache
            .prepare_group(&[match key.as_deref() {
                Some(key) => WeightSpec::cached(key)?,
                None => WeightSpec::transient(bytes),
            }])?;
        if matches!(
            &preparation,
            WeightPreparation::Declined(
                nxrt_memory_api::MemoryError::TierExhausted { .. }
                    | nxrt_memory_api::MemoryError::CapacityUnavailable { .. }
            )
        ) && attempt == HostAdmissionAttempt::CurrentOwner
            && offer.tight_target().is_some()
        {
            return Ok(HostAdmissionDecision::RetryTightMinimum);
        }
        let mut prepared = self.prepared_projection.borrow_mut();
        let Some(PreparedProjection {
            dense: DenseAdmission::Required { ticket, .. },
            ..
        }) = prepared.as_mut()
        else {
            return Err(error(
                "projection plan changed during Host admission; keep preparation and execution exclusive for one kernel",
            ));
        };
        let funded = !matches!(preparation, WeightPreparation::Declined(_));
        *ticket = Some(preparation);
        let preferred = prepared.as_ref().expect("plan was checked above");
        if funded
            && (preferred.preferred.bytes() > preferred.minimum.bytes()
                || preferred.preferred.alignment() > preferred.minimum.alignment())
        {
            return Ok(HostAdmissionDecision::ReadyWithPreference(
                nxrt_ep_api::HostAdmissionRequirement::new(WorkspaceRequirement {
                    capacity: nxrt_ep_api::CapacityRange::exact(preferred.preferred.bytes() as u64),
                    alignment: preferred.preferred.alignment(),
                    ..preferred.requirement()
                })?,
            ));
        }
        Ok(HostAdmissionDecision::Ready)
    }

    fn discard_host_workspace_admission(&self) {
        let previous = self.prepared_projection.borrow_mut().take();
        drop(previous);
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_prepared_projection(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.execute_prepared_projection(inputs, outputs, workspace)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn require_compute_dtype(name: &str, got: DataType) -> Result<()> {
    if matches!(
        got,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        Ok(())
    } else {
        Err(error(format!(
            "{name} has unsupported dtype {got:?}; BlockQuantizedMatMul requires Float32, Float16, or BFloat16 activation storage; \
             internal arithmetic is selected explicitly. Cast \
             {name} to one of those dtypes before this operator"
        )))
    }
}

impl BlockQuantizedMatMulKernel {
    fn retains_derived_weights(&self) -> bool {
        match self.arithmetic {
            ActivationArithmetic::Float32 => self.node_state.cache.byte_limit() > 0,
            ActivationArithmetic::Q8K | ActivationArithmetic::Q8_0 => {
                packed_projection::q8_k_rows8::bytes_for(
                    self.arithmetic,
                    self.format,
                    self.k,
                    self.n,
                )
                .is_some()
            }
        }
    }

    #[cfg(test)]
    fn execute_admitted_with_workspace(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        use nxrt_ep_api::ExecutionProvider;
        let preparation = self
            .prepared_projection
            .borrow()
            .as_ref()
            .map(PreparedProjection::preparation)
            .transpose()?;
        let Some(preparation) = preparation else {
            return self.execute_in_context(
                inputs,
                outputs,
                nxrt_ep_api::resources::KernelExecutionContext::new(workspace, None),
            );
        };
        let provider = matches!(
            preparation,
            nxrt_ep_api::WorkspaceExecutionPreparation::HostAdmission(_)
        )
        .then(|| crate::CpuExecutionProvider::new().unwrap());
        let host = provider
            .as_ref()
            .and_then(|p| p.synchronous_host_workspace())
            .map(|service| service.execution_proof());
        let resolved = preparation.resolve_execution(self, inputs, host,
            nxrt_ep_api::WorkspaceTightFloor::Unresolved, |request| -> Result<_> {
                let (nxrt_ep_api::WorkspaceAdmissionRequest::Fit(_) | nxrt_ep_api::WorkspaceAdmissionRequest::Upgrade { .. }) = request else {
                    return Err(error("manual test workspace cannot retire governed backing; use a real pool fixture for tight replacement"));
                };
                Ok(workspace)
            })?;
        self.execute_in_context(
            inputs,
            outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(resolved.view(), None),
        )
    }

    fn metadata_rows(&self, inputs: &[TensorMetadata<'_>]) -> Result<usize> {
        let Some(a) = inputs.first().filter(|a| a.present) else {
            return Err(error(
                "workspace planning needs present activation A metadata; provide the activation shape",
            ));
        };
        self.projection_rows(a.shape)
    }

    fn packed_lane_bytes(&self, rows: usize, inputs: &[TensorView]) -> Result<usize> {
        let packed = inputs.get(1).filter(|v| !v.is_absent()).ok_or_else(|| error(
            "live workspace planning needs present packed_B storage; bind the packed weight view before admission"
        ))?;
        require_shape(
            "packed_B",
            packed.shape,
            &[
                self.n,
                self.k.div_ceil(self.format.qk()),
                self.format.block_bytes(),
            ],
        )?;
        let source = PackedByteSource::full(OP, packed)?;
        Ok(if rows == 0 { 0 } else { source.copy_bytes() })
    }

    fn plan_workspace(
        &self,
        rows: usize,
        packed_bytes: usize,
        staging: InputStaging,
    ) -> Result<PreparedProjection> {
        let projection = PackedProjectionPlan::for_matrix(self.arithmetic, rows, self.k, self.n);
        let (minimum, result_elements) =
            self.execution_workspace_layout(rows, projection, packed_bytes, staging)?;
        Ok(PreparedProjection {
            rows,
            packed_bytes,
            staging,
            minimum,
            preferred: minimum,
            matrix: None,
            result_elements,
            projection,
            dense: DenseAdmission::Streamed,
        })
    }

    fn execution_workspace_layout(
        &self,
        rows: usize,
        plan: PackedProjectionPlan,
        packed_bytes: usize,
        staging: InputStaging,
    ) -> Result<(WorkspaceLayout<5>, usize)> {
        let result_elements = rows.checked_mul(self.n).ok_or_else(|| error(format!(
            "final output staging element count overflows for rows={rows}, N={}; reduce batch or projection dimensions", self.n
        )))?;
        let result = std::alloc::Layout::array::<f32>(result_elements).map_err(|_| error(format!(
            "final f32 output staging for rows={rows}, N={} exceeds addressable capacity; reduce batch or projection dimensions", self.n
        )))?;
        // All regions coexist. Dense hits skip decode and packed staging,
        // but still consume current activations and bias. Complete admission
        // covers a streamed fallback without another workspace request.
        let projection = plan.maximum_layout(rows, [(self.k, self.n)])?;
        let packed = std::alloc::Layout::array::<f32>(packed_bytes.div_ceil(4)).map_err(|_| error(format!(
            "packed_B workspace of {packed_bytes} bytes exceeds addressable capacity; reduce projection dimensions"
        )))?;
        let input_layout = |elements, name| {
            std::alloc::Layout::array::<f32>(elements).map_err(|_| error(format!(
            "{name} conversion workspace for {elements} f32 values exceeds addressable capacity; reduce projection dimensions"
        )))
        };
        Ok((
            WorkspaceLayout::new([
                projection,
                result,
                packed,
                input_layout(staging.activation, "A")?,
                input_layout(staging.bias, "bias")?,
            ])?,
            result_elements,
        ))
    }

    fn projection_rows(&self, shape: &[usize]) -> Result<usize> {
        if shape.last() != Some(&self.k) {
            return Err(error(format!(
                "A workspace shape {shape:?} must end with K={}; provide matching activation dimensions",
                self.k
            )));
        }
        let axes = &shape[..shape.len() - 1];
        if axes.contains(&0) {
            return Ok(0);
        }
        axes.iter()
            .try_fold(1usize, |rows, &extent| rows.checked_mul(extent))
            .ok_or_else(|| {
                error(format!(
                    "A workspace shape {shape:?} overflows token count; reduce batch dimensions"
                ))
            })
    }
    fn execute_prepared_projection(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let projection_plan = self.prepared_projection.borrow_mut().take();
        check_arity(OP, inputs, outputs, 2, 3, 1)?;
        require_compute_dtype("A", inputs[0].dtype)?;
        require_dtype("packed_B", inputs[1].dtype, DataType::Uint8)?;
        require_compute_dtype("Y", outputs[0].dtype)?;
        if outputs[0].dtype != inputs[0].dtype {
            return Err(error(format!(
                "Y dtype {:?} must match A dtype {:?}",
                outputs[0].dtype, inputs[0].dtype
            )));
        }

        let a_shape = inputs[0].shape;
        if a_shape.is_empty() || a_shape[a_shape.len() - 1] != self.k {
            return Err(error(format!(
                "A must have rank >= 1 and last dimension K={}, got {:?}",
                self.k, a_shape
            )));
        }
        let y_shape = outputs[0].shape;
        if y_shape.len() != a_shape.len()
            || y_shape.last() != Some(&self.n)
            || y_shape[..y_shape.len() - 1] != a_shape[..a_shape.len() - 1]
        {
            return Err(error(format!(
                "Y must have shape with leading dimensions {:?} followed by N={}, got {y_shape:?}; match A's leading dimensions and the configured output width",
                &a_shape[..a_shape.len() - 1],
                self.n
            )));
        }

        let blocks = self.k.div_ceil(self.format.qk());
        require_shape(
            "packed_B",
            inputs[1].shape,
            &[self.n, blocks, self.format.block_bytes()],
        )?;

        let m = self.projection_rows(a_shape)?;
        nxrt_ep_api::record_kernel_variant_stage!(
            "projection",
            "block_matmul.projection",
            "format={:?}, arithmetic={}, rows={m}, K={}, N={}",
            self.format,
            self.arithmetic.name(),
            self.k,
            self.n
        );
        let prepared = projection_plan.ok_or_else(|| error(
            "execution plan is absent or consumed; call workspace_requirement_for_execution in the selected execution context before workspace admission and launch"
        ))?;
        let plan = prepared.projection;
        let bias_view = inputs.get(2).filter(|input| !input.is_absent());
        if let Some(bias) = bias_view {
            require_compute_dtype("bias", bias.dtype)?;
            if bias.dtype != inputs[0].dtype {
                return Err(error(format!(
                    "bias dtype {:?} must match A dtype {:?}",
                    bias.dtype, inputs[0].dtype
                )));
            }
            require_shape("bias", bias.shape, &[self.n])?;
        }
        let source = PackedByteSource::full(OP, &inputs[1])?;
        let packed_bytes = if m == 0 { 0 } else { source.copy_bytes() };
        let activation_source = ProjectionInput::new(OP, "A", &inputs[0])?;
        let bias_source = bias_view
            .map(|v| ProjectionInput::new(OP, "bias", v))
            .transpose()?;
        let staging = InputStaging::for_sources(m, &activation_source, bias_source.as_ref());
        if prepared.rows != m
            || prepared.packed_bytes != packed_bytes
            || prepared.staging != staging
        {
            return Err(error(
                "prepared rows or input staging changed; prepare and admit the current A/packed_B/bias geometry before execution",
            ));
        }
        let layout = prepared.layout(workspace);
        let result_elements = prepared.result_elements;
        // SAFETY: the executor exclusively lends live Host storage for this
        // dispatch. Complete binding proves capacity, alignment and disjoint
        // regions before materializing any activation, bias or packed payload.
        let [
            mut scratch,
            mut output_staging,
            mut packed_lane,
            mut activation_lane,
            mut bias_lane,
        ] = unsafe {
            ProjectionScratch::bind_layout(
                "BlockQuantizedMatMul execution workspace binding",
                layout,
                workspace,
            )
        }?;
        if m == 0 {
            return write_dense_f32_narrow(OP, &mut outputs[0], &[]);
        }
        let bias = bias_source
            .as_ref()
            .map(|source| source.read(&mut bias_lane))
            .transpose()?;
        let activations = activation_source.read(&mut activation_lane)?;
        let dense = match prepared.dense {
            DenseAdmission::Streamed => None,
            DenseAdmission::Required { bytes, ticket } => {
                let preparation = ticket.ok_or_else(|| error(
                    "dense Host weight ticket is absent; resolve workspace preparation with synchronous Host support and hold its cleanup guard through execution"))?;
                match preparation.build_slices(|_, output| {
                    BLOCK_QUANT_MATMUL_DENSE_EXPANSIONS.fetch_add(1, Ordering::Relaxed);
                    let packed = source.read(&mut packed_lane)?;
                    decode_dense_weight_into(
                        self.format,
                        self.k,
                        self.n,
                        packed,
                        output,
                        DenseWeightLayout::Kn,
                    )
                })? {
                    WeightLoad::Ready(mut loaded) => {
                        if loaded.statuses[0] == WeightCacheStatus::Hit {
                            BLOCK_QUANT_MATMUL_CACHED_DENSE_TEST_HITS
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        Some((
                            loaded.weights.remove(0),
                            bytes,
                            self.node_state.cache.byte_limit(),
                        ))
                    }
                    WeightLoad::Declined(reason) => {
                        nxrt_ep_api::record_kernel_variant!(
                            "block_matmul.streamed_rows",
                            "Host derived-weight grant declined: {reason}"
                        );
                        None
                    }
                }
            }
        };
        let Some((dense, dense_bytes, cache_budget)) = dense else {
            let packed = source.read(&mut packed_lane)?;
            #[cfg(target_arch = "aarch64")]
            if self.arithmetic == ActivationArithmetic::Float32
                && uses_q8_0_f32_neon(self.format, self.k)
            {
                let mut input_ranges = [0..0, 0..0, 0..0];
                let mut range_count = 0usize;
                let mut push_range = |ptr: *const u8, bytes: usize| {
                    let start = ptr as usize;
                    input_ranges[range_count] = start..start.saturating_add(bytes);
                    range_count += 1;
                };
                push_range(packed.as_ptr(), packed.len());
                push_range(
                    activations.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(activations),
                );
                if let Some(b) = bias {
                    push_range(b.as_ptr().cast::<u8>(), std::mem::size_of_val(b));
                }
                if result_elements > 0
                    && crate::dtype::output_direct_write_eligible(
                        &outputs[0],
                        result_elements,
                        &input_ranges[..range_count],
                    )
                {
                    // SAFETY: `output_direct_write_eligible` proved `outputs[0]` is a
                    // live contiguous Host f32 buffer of `result_elements` disjoint
                    // from `packed`, `activations`, and `bias`.
                    let direct = unsafe {
                        std::slice::from_raw_parts_mut(
                            outputs[0].data_ptr_mut::<f32>(),
                            result_elements,
                        )
                    };
                    unsafe {
                        project_q8_0_f32_neon(packed, activations, m, self.k, self.n, bias, direct);
                    }
                    #[cfg(test)]
                    output_workspace_tests::record_q8_0_neon_return();
                    self.node_state.epilogue.apply_in_place(direct);
                    return Ok(());
                }
                let result = output_staging.initialized_prefix(result_elements)?;
                // SAFETY: runtime NEON feature check passed; dimensions and
                // packed/activation/output slice lengths were validated above.
                unsafe {
                    project_q8_0_f32_neon(packed, activations, m, self.k, self.n, bias, result);
                }
                #[cfg(test)]
                output_workspace_tests::record_q8_0_neon_return();
                self.node_state.epilogue.apply_in_place(result);
                return write_dense_f32_narrow(OP, &mut outputs[0], result);
            }
            let read_ranges = [
                crate::dtype::slice_byte_range(activations),
                crate::dtype::slice_byte_range(packed),
                bias.map_or(0..0, crate::dtype::slice_byte_range),
            ];
            let can_direct_write = matches!(
                self.arithmetic,
                ActivationArithmetic::Float32 | ActivationArithmetic::Q8K
            ) && result_elements > 0
                && crate::dtype::output_direct_write_eligible(
                    &outputs[0],
                    result_elements,
                    &read_ranges,
                );
            if let Some(rows8) = self.rows8_weight(&inputs[1], &source, packed)? {
                if can_direct_write {
                    // SAFETY: `output_direct_write_eligible` proved `outputs[0]` is a
                    // host-accessible, aligned, contiguous Float32 buffer of `result_elements`
                    // elements disjoint from `activations`, `packed`, and `bias`.
                    let direct_out = unsafe {
                        std::slice::from_raw_parts_mut(
                            outputs[0].data_ptr_mut::<f32>(),
                            result_elements,
                        )
                    };
                    packed_projection::q8_k_rows8::project_for(
                        self.arithmetic,
                        self.format,
                        packed,
                        rows8.as_slice(),
                        activations,
                        m,
                        self.k,
                        self.n,
                        bias,
                        &mut scratch,
                        direct_out,
                    )?;
                    self.node_state.epilogue.apply_in_place(direct_out);
                    return Ok(());
                }
                let result = output_staging.initialized_prefix(result_elements)?;
                packed_projection::q8_k_rows8::project_for(
                    self.arithmetic,
                    self.format,
                    packed,
                    rows8.as_slice(),
                    activations,
                    m,
                    self.k,
                    self.n,
                    bias,
                    &mut scratch,
                    result,
                )?;
                self.node_state.epilogue.apply_in_place(result);
                return write_dense_f32_narrow(OP, &mut outputs[0], result);
            }
            if can_direct_write {
                // SAFETY: `output_direct_write_eligible` proved `outputs[0]` is a
                // host-accessible, aligned, contiguous Float32 buffer of `result_elements`
                // elements disjoint from `activations`, `packed`, and `bias`.
                let direct_out = unsafe {
                    std::slice::from_raw_parts_mut(
                        outputs[0].data_ptr_mut::<f32>(),
                        result_elements,
                    )
                };
                plan.project(
                    self.format,
                    packed,
                    activations,
                    m,
                    self.k,
                    self.n,
                    bias,
                    &mut scratch,
                    direct_out,
                )?;
                self.node_state.epilogue.apply_in_place(direct_out);
                return Ok(());
            }
            let result = output_staging.initialized_prefix(result_elements)?;
            plan.project(
                self.format,
                packed,
                activations,
                m,
                self.k,
                self.n,
                bias,
                &mut scratch,
                result,
            )?;
            self.node_state.epilogue.apply_in_place(result);
            return write_dense_f32_narrow(OP, &mut outputs[0], result);
        };
        nxrt_ep_api::record_kernel_variant!(
            "block_matmul.dense_resident_set",
            "dense projection uses {dense_bytes} derived bytes; cache budget is {cache_budget} bytes"
        );
        let weight_kn = dense.as_slice();

        let result = output_staging.initialized_prefix(result_elements)?;
        #[cfg(test)]
        BLOCK_QUANTIZED_MATMUL_DENSE_F32_TEST_HITS
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        prepared.matrix.as_ref().ok_or_else(||error("admitted dense weights have no prepared matrix operation; prepare the complete projection before execution"))?
            .run_available(activations,weight_kn,result,&mut scratch)?;
        if let Some(bias) = bias {
            for row in result.chunks_exact_mut(self.n) {
                for (value, bias) in row.iter_mut().zip(bias) {
                    *value += bias;
                }
            }
        }
        self.node_state.epilogue.apply_in_place(result);
        write_dense_f32_narrow(OP, &mut outputs[0], result)
    }

    /// The governed persistent rows8 repack for an explicit integer
    /// (`q8_k` / `q8_0`) projection with a constant weight, built once per
    /// weight identity.
    fn rows8_weight(
        &self,
        view: &TensorView,
        source: &PackedByteSource,
        packed: &[u8],
    ) -> Result<Option<Arc<super::weight_cache::GrantedWeight<Vec<u8>>>>> {
        if !self.packed_b_constant {
            return Ok(None);
        }
        let Some(bytes) =
            packed_projection::q8_k_rows8::bytes_for(self.arithmetic, self.format, self.k, self.n)
        else {
            return Ok(None);
        };
        let key = Rows8Key {
            source: self.node_state.identity.resolve(
                view,
                self.format,
                self.k,
                self.n,
                0,
                None,
                || source.digest(),
            )?,
            bytes,
        };
        load_rows8(
            &self.node_state.rows8,
            &key,
            self.arithmetic,
            self.format,
            packed,
            self.k,
            self.n,
        )
    }

    #[cfg(test)]
    fn dequantize_weight_kn(&self, packed: &TensorView) -> Result<Vec<f32>> {
        let packed = PackedByteSource::full(OP, packed)?.owned()?;
        BLOCK_QUANT_MATMUL_DENSE_EXPANSIONS.fetch_add(1, Ordering::Relaxed);
        dequantize_weight_kn(self.format, self.k, self.n, &packed)
    }
}

/// Stable identity for one immutable packed initializer slot in one kernel.
///
/// The session owns kernels per `(session, node, resolved shapes)` and keeps
/// initializer storage alive for the session. `Kernel::set_constant_inputs`
/// promises that a marked slot never changes. Therefore an opaque pointer is
/// only an identity-change prefilter: a same-pointer hit is accepted because of
/// the constant-slot ownership contract, not because an address alone proves
/// identity. External mmap inputs additionally carry a process-unique mapping
/// id. On any observable source/layout change, the generation advances and all
/// memoized content keys are discarded before the new payload is hashed.
#[derive(Default)]
pub(super) struct DenseWeightIdentity {
    inner: Mutex<DenseWeightIdentityState>,
}

#[derive(Default)]
struct DenseWeightIdentityState {
    generation: u64,
    metadata: Option<DenseWeightTensorMetadata>,
    keys: HashMap<DenseWeightSubKey, Arc<DenseWeightCacheKey>>,
    #[cfg(test)]
    hashed_bytes: usize,
}

#[derive(Clone, Debug)]
struct DenseWeightTensorMetadata {
    dtype: DataType,
    format: BlockFormat,
    shape: Arc<[usize]>,
    strides: Arc<[i64]>,
    byte_len: usize,
    source: DenseWeightSource,
}

impl DenseWeightTensorMetadata {
    fn matches(&self, view: &TensorView, format: BlockFormat, source: DenseWeightSource) -> bool {
        self.dtype == view.dtype
            && self.format == format
            && self.shape.as_ref() == view.shape
            && self.strides.as_ref() == view.strides
            && self.byte_len == view.byte_size()
            && self.source == source
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DenseWeightSubKey {
    role: u8,
    expert: Option<usize>,
    in_features: usize,
    out_features: usize,
}

impl DenseWeightIdentity {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve(
        &self,
        view: &TensorView<'_>,
        format: BlockFormat,
        in_features: usize,
        out_features: usize,
        role: u8,
        expert: Option<usize>,
        digest: impl FnOnce() -> Result<PackedByteDigest>,
    ) -> Result<Arc<DenseWeightCacheKey>> {
        crate::strided::validate_host_storage::<u8>(OP, "constant packed weight", view)?;
        let source = DenseWeightSource::from_tensor(view)?;
        let mut inner = self
            .inner
            .lock()
            .expect("BlockQuantized weight identity lock poisoned");
        let identity_changed = inner
            .metadata
            .as_ref()
            .is_none_or(|metadata| !metadata.matches(view, format, source));
        if identity_changed {
            inner.generation = inner
                .generation
                .checked_add(1)
                .ok_or_else(|| error("constant packed weight identity generation overflow"))?;
            inner.metadata = Some(DenseWeightTensorMetadata {
                dtype: view.dtype,
                format,
                shape: Arc::from(view.shape),
                strides: Arc::from(view.strides),
                byte_len: view.byte_size(),
                source,
            });
            inner.keys.clear();
        }

        let sub_key = DenseWeightSubKey {
            role,
            expert,
            in_features,
            out_features,
        };
        if let Some(key) = inner.keys.get(&sub_key) {
            return Ok(Arc::clone(key));
        }

        let digest = digest()?;
        // The hash is computed once for diagnostics/collision hardening, but it
        // is never the sole identity: the immutable kernel slot generation,
        // source provenance, role/expert, dtype, format, dimensions, and layout
        // all participate in equality.
        let content_hash = digest.hash;
        #[cfg(test)]
        {
            inner.hashed_bytes = inner.hashed_bytes.saturating_add(digest.bytes);
        }
        let metadata = inner
            .metadata
            .as_ref()
            .expect("constant packed weight metadata was just initialized");
        let key = Arc::new(DenseWeightCacheKey {
            identity_generation: inner.generation,
            dtype: metadata.dtype,
            format,
            in_features,
            out_features,
            role,
            expert,
            tensor_shape: Arc::clone(&metadata.shape),
            tensor_strides: Arc::clone(&metadata.strides),
            byte_len: digest.bytes,
            content_hash,
            source,
        });
        inner.keys.insert(sub_key, Arc::clone(&key));
        Ok(key)
    }

    #[cfg(test)]
    pub(super) fn stats(&self) -> (usize, usize) {
        let inner = self.inner.lock().unwrap();
        (inner.keys.len(), inner.hashed_bytes)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct DenseWeightCacheKey {
    identity_generation: u64,
    dtype: DataType,
    format: BlockFormat,
    in_features: usize,
    out_features: usize,
    role: u8,
    expert: Option<usize>,
    tensor_shape: Arc<[usize]>,
    tensor_strides: Arc<[i64]>,
    byte_len: usize,
    content_hash: u64,
    source: DenseWeightSource,
}

impl super::weight_cache::WeightCacheKey for DenseWeightCacheKey {
    fn weight_bytes(&self) -> Result<usize> {
        self.in_features
            .checked_mul(self.out_features)
            .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| EpError::KernelFailed(format!("dense cached weight byte count overflow for K={}, N={}; use addressable projection dimensions", self.in_features, self.out_features)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DenseWeightSource {
    ExternalMmap {
        mapping_id: usize,
        offset: usize,
        mapped_len: usize,
        len: usize,
    },
    OpaqueConstant {
        base_ptr: usize,
        byte_offset: usize,
        len: usize,
    },
}

impl DenseWeightSource {
    fn from_tensor(view: &TensorView) -> Result<Self> {
        Ok(match view.backing {
            TensorBacking::ExternalMmap(region) => Self::ExternalMmap {
                mapping_id: region.mapping_id,
                offset: region
                    .offset
                    .checked_add(view.byte_offset)
                    .ok_or_else(|| error("external packed weight byte offset overflow"))?,
                mapped_len: region.len,
                len: view.byte_size(),
            },
            TensorBacking::Opaque => Self::OpaqueConstant {
                base_ptr: view.data.0 as usize,
                byte_offset: view.byte_offset,
                len: view.byte_size(),
            },
            TensorBacking::Sealed { .. } => {
                return Err(error(
                    "provider-sealed device weights cannot be admitted by the CPU kernel",
                ));
            }
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum DenseWeightLayout {
    Kn,
    Nk,
}

/// Fill an already allocated/granted dense buffer directly in its consumer's
/// layout. No full-size transpose or second dense allocation is needed.
pub(super) fn decode_dense_weight_into(
    format: BlockFormat,
    k: usize,
    n: usize,
    packed: &[u8],
    output: &mut [f32],
    layout: DenseWeightLayout,
) -> Result<()> {
    let invalid = |reason: String| {
        EpError::KernelFailed(format!(
            "block {format:?} weight decoder K={k}, N={n}: {reason}"
        ))
    };
    if k == 0 || n == 0 {
        return Err(invalid(format!(
            "dense weight geometry requires positive K/N, got K={k}, N={n}"
        )));
    }
    let qk = format.qk();
    let block_bytes = format.block_bytes();
    let blocks = k.div_ceil(qk);
    let expected_bytes = n
        .checked_mul(blocks)
        .and_then(|value| value.checked_mul(block_bytes))
        .ok_or_else(|| {
            invalid("packed weight byte count overflow; use addressable dimensions".into())
        })?;
    if packed.len() != expected_bytes {
        return Err(invalid(format!(
            "packed weight requires exactly {expected_bytes} bytes, got {}",
            packed.len()
        )));
    }
    let elements = k.checked_mul(n).ok_or_else(|| {
        invalid("dense weight element count overflow; use addressable dimensions".into())
    })?;
    if output.len() != elements {
        return Err(invalid(format!(
            "dense weight K={k}, N={n} requires {elements} f32 output elements, got {}",
            output.len()
        )));
    }
    let decoder = format.decoder();
    match layout {
        DenseWeightLayout::Kn => {
            let block_row_elements = qk.min(k).checked_mul(n).ok_or_else(|| {
                invalid("dense block-row element count overflow; use addressable dimensions".into())
            })?;
            output
                .par_chunks_mut(block_row_elements)
                .enumerate()
                .for_each(|(block_index, rows)| {
                    let mut decoded = [0.0f32; IQ_SUPER_QK];
                    let valid = rows.len() / n;
                    for column in 0..n {
                        let start = (column * blocks + block_index) * block_bytes;
                        decoder(&packed[start..start + block_bytes], &mut decoded[..qk]);
                        for (offset, value) in decoded[..valid].iter().copied().enumerate() {
                            rows[offset * n + column] = value;
                        }
                    }
                });
        }
        DenseWeightLayout::Nk => {
            output
                .par_chunks_mut(k)
                .enumerate()
                .for_each(|(column, row)| {
                    let mut decoded = [0.0f32; IQ_SUPER_QK];
                    for block_index in 0..blocks {
                        let packed_start = (column * blocks + block_index) * block_bytes;
                        decoder(
                            &packed[packed_start..packed_start + block_bytes],
                            &mut decoded[..qk],
                        );
                        let start = block_index * qk;
                        let valid = (k - start).min(qk);
                        row[start..start + valid].copy_from_slice(&decoded[..valid]);
                    }
                });
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn dequantize_weight_kn(
    format: BlockFormat,
    k: usize,
    n: usize,
    packed: &[u8],
) -> Result<Vec<f32>> {
    let elements = k
        .checked_mul(n)
        .ok_or_else(|| error("dense test weight element count overflow"))?;
    let mut output = vec![0.0; elements];
    decode_dense_weight_into(format, k, n, packed, &mut output, DenseWeightLayout::Kn)?;
    Ok(output)
}

pub(super) fn projection_plan() -> super::decoded_projection::DecodedProjectionPlan {
    super::decoded_projection::DecodedProjectionPlan::for_current_pool(
        std::num::NonZeroUsize::new(if super::matmul::serial_projection_is_portable() {
            4
        } else {
            1
        })
        .unwrap(),
    )
}

/// Write one projection into caller-owned initialized staging. Geometry errors
/// are rejected before calculation; a decoder/compute failure may alter staging.
/// Callers publish their actual tensor output only after this succeeds.
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_packed_prepared(
    format: BlockFormat,
    packed: &[u8],
    input: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
    bias: Option<&[f32]>,
    plan: super::decoded_projection::DecodedProjectionPlan,
    scratch: &mut ProjectionScratch<'_>,
    output: &mut [f32],
) -> Result<()> {
    if fused_fp32::available_for(format) {
        return fused_fp32::linear_packed_prepared_fused(
            format,
            packed,
            input,
            rows,
            in_features,
            out_features,
            bias,
            plan,
            scratch,
            output,
        );
    }
    if super::matmul::serial_projection_is_portable() {
        linear_packed_prepared_tiled::<4>(
            format,
            packed,
            input,
            rows,
            in_features,
            out_features,
            bias,
            plan,
            scratch,
            output,
        )
    } else {
        linear_packed_prepared_tiled::<1>(
            format,
            packed,
            input,
            rows,
            in_features,
            out_features,
            bias,
            plan,
            scratch,
            output,
        )
    }
}

/// Apply canonical compressed rows without materializing the full f32 weight
/// matrix. Portable compute keeps at most four decoded rows per worker;
/// reference/AVX2 routes retain one row. Every tile is reused across tokens.
#[cfg(test)]
fn linear_packed_grouped(
    format: BlockFormat,
    packed: &[u8],
    input: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>> {
    if fused_fp32::available_for(format) {
        let plan = projection_plan();
        let [cols, dec] = plan.workspace_elements(rows, in_features, out_features)?;
        let mut backing = vec![0.0f32; cols + dec];
        let scratch = ProjectionScratch::test_binding(&mut backing);
        let out_len = rows
            .checked_mul(out_features)
            .ok_or_else(|| error("output element count overflow"))?;
        let mut output = vec![0.0f32; out_len];
        fused_fp32::linear_packed_prepared_fused(
            format,
            packed,
            input,
            rows,
            in_features,
            out_features,
            bias,
            plan,
            &scratch,
            &mut output,
        )?;
        return Ok(output);
    }
    if super::matmul::serial_projection_is_portable() {
        linear_packed_tiled::<4>(format, packed, input, rows, in_features, out_features, bias)
    } else {
        linear_packed_tiled::<1>(format, packed, input, rows, in_features, out_features, bias)
    }
}

/// Validated packed rows and their resolved canonical decoder. Storage policy
/// does not choose another representation parser or arithmetic implementation.
#[derive(Clone, Copy)]
pub(super) struct PackedProjectionRows<'a> {
    packed: &'a [u8],
    stride: usize,
    in_features: usize,
    block_values: usize,
    block_bytes: usize,
    decode: fn(&[u8], &mut [f32]),
}
impl<'a> PackedProjectionRows<'a> {
    pub(super) fn new(
        format: BlockFormat,
        packed: &'a [u8],
        input: &[f32],
        rows: usize,
        in_features: usize,
        out_features: usize,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let stride = in_features
            .div_ceil(format.qk())
            .checked_mul(format.block_bytes())
            .ok_or_else(|| error("streamed packed row byte count overflow"))?;
        let expected = out_features
            .checked_mul(stride)
            .ok_or_else(|| error("streamed packed projection byte count overflow"))?;
        if packed.len() != expected
            || rows.checked_mul(in_features) != Some(input.len())
            || bias.is_some_and(|bias| bias.len() != out_features)
        {
            return Err(error(format!(
                "streamed projection geometry mismatch: packed={} (expected {expected}), input={} for [{rows},{in_features}], bias={:?} for {out_features} outputs",
                packed.len(),
                input.len(),
                bias.map(<[f32]>::len)
            )));
        }
        Ok(Self {
            packed,
            stride,
            in_features,
            block_values: format.qk(),
            block_bytes: format.block_bytes(),
            decode: format.decoder(),
        })
    }

    fn decoder(self) -> impl FnMut(usize, &mut [f32]) -> Result<()> + 'a {
        let mut block = [0.0f32; IQ_SUPER_QK];
        move |feature, weight_row: &mut [f32]| {
            let packed_row = &self.packed[feature * self.stride..(feature + 1) * self.stride];
            for (index, bytes) in packed_row.chunks_exact(self.block_bytes).enumerate() {
                let start = index * self.block_values;
                let count = self.block_values.min(self.in_features - start);
                let target = &mut weight_row[start..start + count];
                if count == self.block_values {
                    (self.decode)(bytes, target);
                } else {
                    (self.decode)(bytes, &mut block[..self.block_values]);
                    target.copy_from_slice(&block[..count]);
                }
            }
            Ok(())
        }
    }
}

fn project_packed_tile<const FEATURE_TILE: usize>(
    input: &[f32],
    decoded: &[f32],
    output: &mut [f32],
    rows: usize,
    k: usize,
    features: usize,
) -> Result<()> {
    // C^T = decoded_rows * input^T writes the column-major tile directly.
    // Keep the established reference/AVX2 geometry and portable K order.
    if FEATURE_TILE == 1 {
        super::matmul::gemm_bt_serial(input, decoded, output, rows, k, 1)
    } else {
        super::matmul::gemm_bt_serial(decoded, input, output, features, k, rows)
    }
}

/// Choose a 16-column-aligned work-stealing tile width for fused packed operators,
/// falling back to bounded evenly divided strips on portable targets.
pub(super) fn choose_fused_col_chunk(
    out_features: usize,
    rows: usize,
    in_features: usize,
    shard_limit: usize,
) -> Option<usize> {
    if fused_fp32::available() {
        return fused_fp32::choose_col_chunk(out_features, rows, in_features, shard_limit);
    }
    let pool_threads = super::decoded_projection::active_projection_pool_width().min(shard_limit);
    if pool_threads <= 1 || out_features <= 16 {
        return None;
    }
    let work = rows
        .saturating_mul(in_features)
        .saturating_mul(out_features);
    if work < 16_384 {
        return None;
    }
    Some(
        out_features
            .div_ceil(pool_threads * 4)
            .max(16)
            .next_multiple_of(16)
            .min(out_features),
    )
}

/// Run up to `shard_limit` concurrently active logical shards across `0..num_tiles`
/// dynamic tiles.
#[inline]
pub(super) fn run_bounded_fused_tiles<F>(shard_limit: usize, num_tiles: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    fused_fp32::run_bounded_tiles(shard_limit, num_tiles, f);
}

pub(super) use fused_fp32::run_indexed_tiles;
const STRIP_STACK_VALUES: usize = 4096;

/// A four-column tile can borrow unused staging if it exceeds stack capacity.
pub(super) fn strip_scratch_width(rows: usize, k: usize) -> usize {
    if cfg!(target_arch = "aarch64") && rows >= 8 && k > STRIP_STACK_VALUES / 4 {
        k.checked_mul(4).unwrap_or(0)
    } else {
        0
    }
}

/// Project columns `col_start..col_start + col_len` for `rows` tokens into
/// `dst_ptr` (row stride `dst_stride`, column offset `dst_col_offset`) on the
/// current worker thread, using 0-ULP fused AVX2+FMA when available and portable
/// `gemm_bt_serial` decoding otherwise.
///
/// # Safety
/// `dst_ptr` must be valid for exclusive writes at
/// `row * dst_stride + (dst_col_offset..dst_col_offset + col_len)` for every
/// `row in 0..rows`, with `dst_col_offset + col_len <= dst_stride`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn project_col_strip_serial(
    format: BlockFormat,
    rows_meta: PackedProjectionRows<'_>,
    input: &[f32],
    rows: usize,
    force_multirow: bool,
    scratch: &mut [f32],
    bias: Option<&[f32]>,
    col_start: usize,
    col_len: usize,
    dst_stride: usize,
    dst_col_offset: usize,
    dst_ptr: *mut f32,
) -> Result<()> {
    let in_features = rows_meta.in_features;
    #[cfg(not(target_arch = "aarch64"))]
    let _ = scratch;
    if rows == 0 || col_len == 0 {
        return Ok(());
    }
    if fused_fp32::available_for(format) {
        // SAFETY: `fused_fp32::available_for(format)` is true and caller verified `dst_ptr` bounds.
        unsafe {
            fused_fp32::project_col_strip_avx2(
                format,
                rows_meta,
                input,
                rows,
                force_multirow,
                in_features,
                bias,
                col_start,
                col_len,
                dst_stride,
                dst_col_offset,
                dst_ptr,
            );
        }
        return Ok(());
    }

    if in_features == 0 {
        let bias_strip = bias.map(|b| &b[col_start..col_start + col_len]);
        for r in 0..rows {
            // SAFETY: caller verified `dst_ptr` owns `dst_col_offset..+col_len` per row;
            // `bias_strip` is bounds-checked above and raw-pointer writes keep uninit destinations sound.
            unsafe {
                let row_ptr = dst_ptr.add(r * dst_stride + dst_col_offset);
                if let Some(strip) = bias_strip {
                    std::ptr::copy_nonoverlapping(strip.as_ptr(), row_ptr, col_len);
                } else {
                    for c in 0..col_len {
                        row_ptr.add(c).write(0.0);
                    }
                }
            }
        }
        return Ok(());
    }

    let mut decode_row = rows_meta.decoder();
    let mut stack_w = [0.0f32; STRIP_STACK_VALUES];
    let mut stack_col = [0.0f32; 256];

    // Feed the NEON 8x4 kernel without growing per-worker scratch. Decode each
    // weight row once and borrow successive token windows from the input.
    #[cfg(target_arch = "aarch64")]
    let tile = if scratch.len() > stack_w.len() {
        scratch
    } else {
        &mut stack_w[..]
    };
    #[cfg(target_arch = "aarch64")]
    if rows >= 8 && col_len >= 4 && in_features <= tile.len() / 4 {
        let window = stack_col.len() / 4;
        let input = &input[..rows * in_features];
        for local in (0..col_len).step_by(4) {
            let width = (col_len - local).min(4);
            let col = col_start + local;
            let weights = &mut tile[..width * in_features];
            for (j, weight) in weights.chunks_exact_mut(in_features).enumerate() {
                decode_row(col + j, weight)?;
            }
            let offsets = bias.map(|b| &b[col..col + width]);
            for (index, tokens) in input.chunks(window * in_features).enumerate() {
                let count = tokens.len() / in_features;
                let output = &mut stack_col[..count * width];
                super::matmul::gemm_bt_serial(tokens, weights, output, count, in_features, width)?;
                for (r, values) in output.chunks_exact(width).enumerate() {
                    let base = (index * window + r) * dst_stride + dst_col_offset + local;
                    for (j, &value) in values.iter().enumerate() {
                        let out = offsets.map_or(value, |b| value + b[j]);
                        // SAFETY: the window stays within rows and local + j
                        // is inside the caller's exclusive column strip.
                        unsafe { dst_ptr.add(base + j).write(out) };
                    }
                }
            }
        }
        return Ok(());
    }

    let mut heap_w = Vec::new();
    let w_buf: &mut [f32] = if in_features <= stack_w.len() {
        &mut stack_w[..in_features]
    } else {
        heap_w.resize(in_features, 0.0);
        &mut heap_w
    };
    let mut heap_col = Vec::new();
    let col_out: &mut [f32] = if rows <= stack_col.len() {
        &mut stack_col[..rows]
    } else {
        heap_col.resize(rows, 0.0);
        &mut heap_col
    };

    for local_c in 0..col_len {
        let col = col_start + local_c;
        decode_row(col, w_buf)?;
        super::matmul::gemm_bt_serial(input, w_buf, col_out, rows, in_features, 1)?;
        let b_val = bias.map(|b| b[col]);
        let dst_c = dst_col_offset + local_c;
        for (r, &val) in col_out.iter().enumerate() {
            let out = if let Some(b) = b_val { val + b } else { val };
            // SAFETY: caller verified `dst_ptr` owns `r * dst_stride + dst_c`.
            unsafe {
                dst_ptr.add(r * dst_stride + dst_c).write(out);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn linear_packed_prepared_tiled<const FEATURE_TILE: usize>(
    format: BlockFormat,
    packed: &[u8],
    input: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
    bias: Option<&[f32]>,
    plan: super::decoded_projection::DecodedProjectionPlan,
    scratch: &mut ProjectionScratch<'_>,
    output: &mut [f32],
) -> Result<()> {
    let packed_rows =
        PackedProjectionRows::new(format, packed, input, rows, in_features, out_features, bias)?;
    let make_decoder = || packed_rows.decoder();
    let project = project_packed_tile::<FEATURE_TILE>;
    let (columns, decoded) = plan.split_scratch(rows, in_features, out_features, scratch)?;
    plan.project::<FEATURE_TILE, _>(
        input,
        rows,
        in_features,
        out_features,
        bias,
        output,
        columns,
        decoded,
        make_decoder,
        project,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn linear_packed_tiled<const FEATURE_TILE: usize>(
    format: BlockFormat,
    packed: &[u8],
    input: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let packed_rows =
        PackedProjectionRows::new(format, packed, input, rows, in_features, out_features, bias)?;
    let make_decoder = || packed_rows.decoder();
    let project = project_packed_tile::<FEATURE_TILE>;
    let elements = rows.checked_mul(out_features).ok_or_else(|| {
        error("owned projection output element count overflows; reduce batch or output features")
    })?;
    let mut output = super::decoded_projection::zeroed_f32(
        "block-quantized projection",
        "owned output staging",
        elements,
    )?;
    super::decoded_projection::linear_decoded_grouped_into::<FEATURE_TILE, _>(
        "block-quantized projection",
        input,
        rows,
        in_features,
        out_features,
        bias,
        &mut output,
        make_decoder,
        project,
        super::decoded_projection::dispatch_decoded_columns,
    )?;
    Ok(output)
}

fn decode_mxfp4_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), MXFP4_BLOCK_BYTES);
    debug_assert_eq!(output.len(), MXFP4_QK);
    let scale = decode_e8m0_scale(block[0]);
    for j in 0..16 {
        let packed = block[1 + j];
        output[j] = decode_mxfp4_value(packed, scale);
        output[j + 16] = decode_mxfp4_value(packed >> 4, scale);
    }
}

fn decode_mxfp4_value(code: u8, scale: f32) -> f32 {
    let value = decode_e2m1(code);
    if value == 0.0 { 0.0 } else { value * scale }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
fn e8m0_half_scale(exponent: u8) -> f32 {
    decode_e8m0_scale(exponent) * 0.5
}

#[inline(always)]
fn f16_le_to_f32(b0: u8, b1: u8) -> f32 {
    let value = half::f16::from_le_bytes([b0, b1]);
    #[cfg(miri)]
    {
        value.to_f32_const()
    }
    #[cfg(not(miri))]
    {
        value.to_f32()
    }
}

fn decode_iq4_nl_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ4_NL_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ4_NL_QK);
    let scale = f16_le_to_f32(block[0], block[1]);
    for j in 0..16 {
        let packed = block[2 + j];
        output[j] = scale * IQ4_NL_CODEBOOK[(packed & 0x0f) as usize] as f32;
        output[j + 16] = scale * IQ4_NL_CODEBOOK[(packed >> 4) as usize] as f32;
    }
}

fn decode_iq4_xs_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ4_XS_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = f16_le_to_f32(block[0], block[1]);
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let quants = &block[8..];
    for subblock in 0..8 {
        let low = (scales_l[subblock / 2] >> (4 * (subblock % 2))) & 0x0f;
        let high = ((scales_h >> (2 * subblock)) & 0x03) as u8;
        let subscale = scale * f32::from((low | (high << 4)) as i8 - 32);
        let output = &mut output[subblock * 32..][..32];
        let quants = &quants[subblock * 16..][..16];
        for j in 0..16 {
            output[j] = subscale * IQ4_NL_CODEBOOK[(quants[j] & 0x0f) as usize] as f32;
            output[j + 16] = subscale * IQ4_NL_CODEBOOK[(quants[j] >> 4) as usize] as f32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn decode_mxfp4_block_avx2_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder selects this wrapper only after AVX2 detection.
    unsafe { decode_mxfp4_block_avx2(block, output) }
}

#[cfg(target_arch = "x86_64")]
fn decode_iq4_nl_block_avx2_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder selects this wrapper only after AVX2 detection.
    unsafe { decode_iq4_nl_block_avx2(block, output) }
}

#[cfg(target_arch = "x86_64")]
fn decode_iq4_xs_block_avx2_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder selects this wrapper only after AVX2 detection.
    unsafe { decode_iq4_xs_block_avx2(block, output) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_mxfp4_block_avx2(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), MXFP4_BLOCK_BYTES);
    debug_assert_eq!(output.len(), MXFP4_QK);
    if block[0] == 0xff {
        // Preserve `0.0 * NaN -> 0.0` semantics from `decode_mxfp4_value`.
        decode_mxfp4_block(block, output);
        return;
    }
    let half_scale = e8m0_half_scale(block[0]);
    // SAFETY: the block and output lengths above cover the 16-byte load and 32 outputs.
    unsafe {
        decode_nibbles_scaled_avx2(&block[1..], &E2M1_DOUBLED, half_scale, output);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_iq4_nl_block_avx2(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ4_NL_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ4_NL_QK);
    let scale = f16_le_to_f32(block[0], block[1]);
    // SAFETY: the block and output lengths above cover the 16-byte load and 32 outputs.
    unsafe {
        decode_nibbles_scaled_avx2(&block[2..], &IQ4_NL_CODEBOOK, scale, output);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_iq4_xs_block_avx2(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ4_XS_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = f16_le_to_f32(block[0], block[1]);
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let quants = &block[8..];
    for subblock in 0..8 {
        let low = (scales_l[subblock / 2] >> (4 * (subblock % 2))) & 0x0f;
        let high = ((scales_h >> (2 * subblock)) & 0x03) as u8;
        let subscale = scale * f32::from((low | (high << 4)) as i8 - 32);
        // SAFETY: each subblock owns 16 packed bytes and 32 decoded outputs.
        unsafe {
            decode_nibbles_scaled_avx2(
                &quants[subblock * 16..][..16],
                &IQ4_NL_CODEBOOK,
                subscale,
                &mut output[subblock * 32..][..32],
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_nibbles_scaled_avx2(
    packed: &[u8],
    codebook: &[i8; 16],
    scale: f32,
    output: &mut [f32],
) {
    use std::arch::x86_64::*;

    debug_assert!(packed.len() >= 16);
    debug_assert!(output.len() >= 32);
    // SAFETY: callers provide at least 16 packed bytes and 32 output elements.
    let (low_values, high_values) = unsafe {
        let bytes = _mm_loadu_si128(packed.as_ptr().cast());
        let mask = _mm_set1_epi8(0x0f);
        let low_indices = _mm_and_si128(bytes, mask);
        let high_indices = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
        let table = _mm_loadu_si128(codebook.as_ptr().cast());
        (
            _mm_shuffle_epi8(table, low_indices),
            _mm_shuffle_epi8(table, high_indices),
        )
    };
    let scale = _mm256_set1_ps(scale);
    // SAFETY: each store writes eight elements inside the validated output slice.
    unsafe {
        let low0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low_values));
        let low1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(low_values)));
        let high0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(high_values));
        let high1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(high_values)));
        _mm256_storeu_ps(output.as_mut_ptr(), _mm256_mul_ps(low0, scale));
        _mm256_storeu_ps(output.as_mut_ptr().add(8), _mm256_mul_ps(low1, scale));
        _mm256_storeu_ps(output.as_mut_ptr().add(16), _mm256_mul_ps(high0, scale));
        _mm256_storeu_ps(output.as_mut_ptr().add(24), _mm256_mul_ps(high1, scale));
    }
}

#[cfg(target_arch = "aarch64")]
fn decode_mxfp4_block_neon_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder selects this wrapper only after NEON detection.
    unsafe { decode_mxfp4_block_neon(block, output) }
}

#[cfg(target_arch = "aarch64")]
fn decode_iq4_nl_block_neon_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder selects this wrapper only after NEON detection.
    unsafe { decode_iq4_nl_block_neon(block, output) }
}

#[cfg(target_arch = "aarch64")]
fn decode_iq4_xs_block_neon_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder selects this wrapper only after NEON detection.
    unsafe { decode_iq4_xs_block_neon(block, output) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn decode_mxfp4_block_neon(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), MXFP4_BLOCK_BYTES);
    debug_assert_eq!(output.len(), MXFP4_QK);
    if block[0] == 0xff {
        // Preserve `0.0 * NaN -> 0.0` semantics from `decode_mxfp4_value`.
        decode_mxfp4_block(block, output);
        return;
    }
    let half_scale = e8m0_half_scale(block[0]);
    // SAFETY: the block and output lengths above cover the 16-byte load and 32 outputs.
    unsafe {
        decode_nibbles_scaled_neon(&block[1..], &E2M1_DOUBLED, half_scale, output);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn decode_iq4_nl_block_neon(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ4_NL_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ4_NL_QK);
    let scale = f16_le_to_f32(block[0], block[1]);
    // SAFETY: the block and output lengths above cover the 16-byte load and 32 outputs.
    unsafe {
        decode_nibbles_scaled_neon(&block[2..], &IQ4_NL_CODEBOOK, scale, output);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn decode_iq4_xs_block_neon(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ4_XS_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = f16_le_to_f32(block[0], block[1]);
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let quants = &block[8..];
    for subblock in 0..8 {
        let low = (scales_l[subblock / 2] >> (4 * (subblock % 2))) & 0x0f;
        let high = ((scales_h >> (2 * subblock)) & 0x03) as u8;
        let subscale = scale * f32::from((low | (high << 4)) as i8 - 32);
        // SAFETY: each subblock owns 16 packed bytes and 32 decoded outputs.
        unsafe {
            decode_nibbles_scaled_neon(
                &quants[subblock * 16..][..16],
                &IQ4_NL_CODEBOOK,
                subscale,
                &mut output[subblock * 32..][..32],
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn decode_nibbles_scaled_neon(
    packed: &[u8],
    codebook: &[i8; 16],
    scale: f32,
    output: &mut [f32],
) {
    use std::arch::aarch64::*;

    debug_assert!(packed.len() >= 16);
    debug_assert!(output.len() >= 32);
    // SAFETY: callers provide at least 16 packed bytes and 32 output elements.
    unsafe {
        let bytes = vld1q_u8(packed.as_ptr());
        let mask = vdupq_n_u8(0x0f);
        let low_indices = vandq_u8(bytes, mask);
        let high_indices = vshrq_n_u8::<4>(bytes);
        let table = vld1q_s8(codebook.as_ptr());
        let low_i8 = vqtbl1q_s8(table, low_indices);
        let high_i8 = vqtbl1q_s8(table, high_indices);
        let vscale = vdupq_n_f32(scale);

        let dst = output.as_mut_ptr();
        let lo01 = vmovl_s8(vget_low_s8(low_i8));
        let lo23 = vmovl_high_s8(low_i8);
        let hi01 = vmovl_s8(vget_low_s8(high_i8));
        let hi23 = vmovl_high_s8(high_i8);

        vst1q_f32(
            dst,
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo01))), vscale),
        );
        vst1q_f32(
            dst.add(4),
            vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo01)), vscale),
        );
        vst1q_f32(
            dst.add(8),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo23))), vscale),
        );
        vst1q_f32(
            dst.add(12),
            vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo23)), vscale),
        );
        vst1q_f32(
            dst.add(16),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi01))), vscale),
        );
        vst1q_f32(
            dst.add(20),
            vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi01)), vscale),
        );
        vst1q_f32(
            dst.add(24),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi23))), vscale),
        );
        vst1q_f32(
            dst.add(28),
            vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi23)), vscale),
        );
    }
}

fn decode_iq3_s_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ3_S_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let quants = &block[2..66];
    let high_bits = &block[66..74];
    let signs = &block[74..106];
    let scales = &block[106..110];

    for group64 in 0..4 {
        let packed_scale = scales[group64];
        for half in 0..2 {
            let subscale = scale * f32::from(1 + 2 * ((packed_scale >> (4 * half)) & 0x0f));
            let qh = high_bits[group64 * 2 + half];
            let quant_base = group64 * 16 + half * 8;
            let sign_base = group64 * 8 + half * 4;
            let output_base = group64 * 64 + half * 32;
            for vector in 0..4 {
                let index0 = usize::from(quants[quant_base + 2 * vector])
                    | (usize::from((qh >> (2 * vector)) & 1) << 8);
                let index1 = usize::from(quants[quant_base + 2 * vector + 1])
                    | (usize::from((qh >> (2 * vector + 1)) & 1) << 8);
                let grid0 = IQ3S_GRID[index0];
                let grid1 = IQ3S_GRID[index1];
                let sign_mask = signs[sign_base + vector];
                let vector_base = output_base + vector * 8;
                for j in 0..4 {
                    let magnitude0 = ((grid0 >> (8 * j)) & 0xff) as f32;
                    let magnitude1 = ((grid1 >> (8 * j)) & 0xff) as f32;
                    output[vector_base + j] = if sign_mask & (1 << j) != 0 {
                        -subscale * magnitude0
                    } else {
                        subscale * magnitude0
                    };
                    output[vector_base + j + 4] = if sign_mask & (1 << (j + 4)) != 0 {
                        -subscale * magnitude1
                    } else {
                        subscale * magnitude1
                    };
                }
            }
        }
    }
}

fn decode_iq3_xxs_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ3_XXS_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let quants = &block[2..66];
    let scales_and_signs = &block[66..98];

    for group32 in 0..8 {
        let metadata_base = group32 * 4;
        let metadata = u32::from_le_bytes([
            scales_and_signs[metadata_base],
            scales_and_signs[metadata_base + 1],
            scales_and_signs[metadata_base + 2],
            scales_and_signs[metadata_base + 3],
        ]);
        let subscale = scale * (0.5 + (metadata >> 28) as f32) * 0.5;
        let quant_base = group32 * 8;
        for vector in 0..4 {
            let sign_mask = IQ2XS_SIGNS[((metadata >> (7 * vector)) & 127) as usize];
            let grid0 = IQ3XXS_GRID[quants[quant_base + 2 * vector] as usize];
            let grid1 = IQ3XXS_GRID[quants[quant_base + 2 * vector + 1] as usize];
            let output_base = group32 * 32 + vector * 8;
            for j in 0..4 {
                let magnitude0 = ((grid0 >> (8 * j)) & 0xff) as f32;
                let magnitude1 = ((grid1 >> (8 * j)) & 0xff) as f32;
                output[output_base + j] = if sign_mask & (1 << j) != 0 {
                    -subscale * magnitude0
                } else {
                    subscale * magnitude0
                };
                output[output_base + j + 4] = if sign_mask & (1 << (j + 4)) != 0 {
                    -subscale * magnitude1
                } else {
                    subscale * magnitude1
                };
            }
        }
    }
}

fn decode_iq2_s_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ2_S_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let quants = &block[2..34];
    let signs = &block[34..66];
    let high_bits = &block[66..74];
    let scales = &block[74..82];

    for (group32, &packed_scale) in scales.iter().enumerate() {
        let qh = high_bits[group32];
        for vector in 0..4 {
            let subscale =
                scale * (0.5 + ((packed_scale >> (4 * (vector / 2))) & 0x0f) as f32) * 0.25;
            let index = usize::from(quants[group32 * 4 + vector])
                | (usize::from((qh >> (2 * vector)) & 0x03) << 8);
            let grid = IQ2S_GRID[index];
            let sign_mask = signs[group32 * 4 + vector];
            let output_base = group32 * 32 + vector * 8;
            for j in 0..8 {
                let magnitude = ((grid >> (8 * j)) & 0xff) as f32;
                output[output_base + j] = if sign_mask & (1 << j) != 0 {
                    -subscale * magnitude
                } else {
                    subscale * magnitude
                };
            }
        }
    }
}

fn decode_iq2_xs_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ2_XS_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let quants = &block[2..66];
    let scales = &block[66..74];

    for (group32, &packed_scale) in scales.iter().enumerate() {
        for vector in 0..4 {
            let quant_base = group32 * 8 + vector * 2;
            let quant = u16::from_le_bytes([quants[quant_base], quants[quant_base + 1]]);
            let subscale =
                scale * (0.5 + ((packed_scale >> (4 * (vector / 2))) & 0x0f) as f32) * 0.25;
            let grid = IQ2XS_GRID[usize::from(quant & 511)];
            let sign_mask = IQ2XS_SIGNS[usize::from(quant >> 9)];
            let output_base = group32 * 32 + vector * 8;
            for j in 0..8 {
                let magnitude = ((grid >> (8 * j)) & 0xff) as f32;
                output[output_base + j] = if sign_mask & (1 << j) != 0 {
                    -subscale * magnitude
                } else {
                    subscale * magnitude
                };
            }
        }
    }
}

fn decode_iq2_xxs_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ2_XXS_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    for group32 in 0..8 {
        let base = 2 + group32 * 8;
        let metadata = u32::from_le_bytes([
            block[base + 4],
            block[base + 5],
            block[base + 6],
            block[base + 7],
        ]);
        let subscale = scale * (0.5 + (metadata >> 28) as f32) * 0.25;
        for vector in 0..4 {
            let grid = IQ2XXS_GRID[block[base + vector] as usize];
            let sign_mask = IQ2XS_SIGNS[((metadata >> (7 * vector)) & 127) as usize];
            let output_base = group32 * 32 + vector * 8;
            for j in 0..8 {
                let magnitude = ((grid >> (8 * j)) & 0xff) as f32;
                output[output_base + j] = if sign_mask & (1 << j) != 0 {
                    -subscale * magnitude
                } else {
                    subscale * magnitude
                };
            }
        }
    }
}

fn decode_iq1_s_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ1_S_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let quants = &block[2..34];
    let high_bits = &block[34..50];

    for group32 in 0..8 {
        let high_base = group32 * 2;
        let qh = u16::from_le_bytes([high_bits[high_base], high_bits[high_base + 1]]);
        let subscale = scale * f32::from(2 * ((qh >> 12) & 7) + 1);
        let delta = if qh & 0x8000 != 0 {
            -IQ1_S_DELTA
        } else {
            IQ1_S_DELTA
        };
        for vector in 0..4 {
            let index = usize::from(quants[group32 * 4 + vector])
                | (usize::from((qh >> (3 * vector)) & 7) << 8);
            let grid = IQ1S_GRID[index];
            let output_base = group32 * 32 + vector * 8;
            for j in 0..8 {
                let value = ((grid >> (8 * j)) & 0xff) as u8 as i8;
                output[output_base + j] = subscale * (f32::from(value) + delta);
            }
        }
    }
}

fn decode_iq1_m_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ1_M_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let quants = &block[..32];
    let high_bits = &block[32..48];
    let scales = &block[48..56];
    let packed_scales = [
        u16::from_le_bytes([scales[0], scales[1]]),
        u16::from_le_bytes([scales[2], scales[3]]),
        u16::from_le_bytes([scales[4], scales[5]]),
        u16::from_le_bytes([scales[6], scales[7]]),
    ];
    let scale_bits = (packed_scales[0] >> 12)
        | ((packed_scales[1] >> 8) & 0x00f0)
        | ((packed_scales[2] >> 4) & 0x0f00)
        | (packed_scales[3] & 0xf000);
    let scale = half::f16::from_bits(scale_bits).to_f32();

    for group32 in 0..8 {
        let packed_scale = packed_scales[group32 / 2];
        let scale_shift = 6 * (group32 % 2);
        let subscale1 = scale * f32::from(2 * ((packed_scale >> scale_shift) & 7) + 1);
        let subscale2 = scale * f32::from(2 * ((packed_scale >> (scale_shift + 3)) & 7) + 1);
        for vector in 0..4 {
            let qh = high_bits[group32 * 2 + vector / 2];
            let high_shift = 4 * (vector % 2);
            let index = usize::from(quants[group32 * 4 + vector])
                | (usize::from((qh >> high_shift) & 7) << 8);
            let delta = if qh & (0x08 << high_shift) != 0 {
                -IQ1_M_DELTA
            } else {
                IQ1_M_DELTA
            };
            let subscale = if vector < 2 { subscale1 } else { subscale2 };
            let grid = IQ1S_GRID[index];
            let output_base = group32 * 32 + vector * 8;
            for j in 0..8 {
                let value = ((grid >> (8 * j)) & 0xff) as u8 as i8;
                output[output_base + j] = subscale * (f32::from(value) + delta);
            }
        }
    }
}

fn decode_q2_k_block(block: &[u8], output: &mut [f32]) {
    nxrt_quantization::dequantize_gguf_block(
        nxrt_ir::dequantize_packed::Format::Q2K,
        block,
        output,
    )
    .expect("validated canonical K-format block and output widths");
}

fn decode_q3_k_block(block: &[u8], output: &mut [f32]) {
    nxrt_quantization::dequantize_gguf_block(
        nxrt_ir::dequantize_packed::Format::Q3K,
        block,
        output,
    )
    .expect("validated canonical K-format block and output widths");
}

fn decode_q5_k_block(block: &[u8], output: &mut [f32]) {
    nxrt_quantization::dequantize_gguf_block(
        nxrt_ir::dequantize_packed::Format::Q5K,
        block,
        output,
    )
    .expect("validated canonical K-format block and output widths");
}

fn decode_q6_k_block(block: &[u8], output: &mut [f32]) {
    nxrt_quantization::dequantize_gguf_block(
        nxrt_ir::dequantize_packed::Format::Q6K,
        block,
        output,
    )
    .expect("validated canonical K-format block and output widths");
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn dot_q8_0_4rows_neon_fp16(
    packed: *const u8,
    row_stride: usize,
    x: *const f32,
    blocks: usize,
    out: &mut [f32; 4],
) {
    use std::arch::aarch64::*;
    let p0 = packed;
    let p1 = unsafe { packed.add(row_stride) };
    let p2 = unsafe { packed.add(row_stride * 2) };
    let p3 = unsafe { packed.add(row_stride * 3) };
    let mut acc = vdupq_n_f32(0.0);
    unsafe {
        for b in 0..blocks {
            let xb = x.add(b * 32);
            let x0 = vld1q_f32(xb);
            let x1 = vld1q_f32(xb.add(4));
            let x2 = vld1q_f32(xb.add(8));
            let x3 = vld1q_f32(xb.add(12));
            let x4 = vld1q_f32(xb.add(16));
            let x5 = vld1q_f32(xb.add(20));
            let x6 = vld1q_f32(xb.add(24));
            let x7 = vld1q_f32(xb.add(28));
            let boff = b * Q8_0_BLOCK_BYTES;
            let bp0 = p0.add(boff);
            let bp1 = p1.add(boff);
            let bp2 = p2.add(boff);
            let bp3 = p3.add(boff);
            let raw_scales = [
                u16::from_le_bytes([*bp0, *bp0.add(1)]),
                u16::from_le_bytes([*bp1, *bp1.add(1)]),
                u16::from_le_bytes([*bp2, *bp2.add(1)]),
                u16::from_le_bytes([*bp3, *bp3.add(1)]),
            ];
            let scales = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(raw_scales.as_ptr())));
            macro_rules! dot_row_vec {
                ($bp:expr) => {{
                    let q_lo = vld1q_s8($bp.add(2).cast::<i8>());
                    let q_hi = vld1q_s8($bp.add(18).cast::<i8>());
                    let s01 = vmovl_s8(vget_low_s8(q_lo));
                    let s23 = vmovl_high_s8(q_lo);
                    let s45 = vmovl_s8(vget_low_s8(q_hi));
                    let s67 = vmovl_high_s8(q_hi);
                    let mut d0 = vmulq_f32(x0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s01))));
                    let mut d1 = vmulq_f32(x1, vcvtq_f32_s32(vmovl_high_s16(s01)));
                    let mut d2 = vmulq_f32(x2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s23))));
                    let mut d3 = vmulq_f32(x3, vcvtq_f32_s32(vmovl_high_s16(s23)));
                    d0 = vfmaq_f32(d0, x4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s45))));
                    d1 = vfmaq_f32(d1, x5, vcvtq_f32_s32(vmovl_high_s16(s45)));
                    d2 = vfmaq_f32(d2, x6, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s67))));
                    d3 = vfmaq_f32(d3, x7, vcvtq_f32_s32(vmovl_high_s16(s67)));
                    vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3))
                }};
            }
            let r0 = dot_row_vec!(bp0);
            let r1 = dot_row_vec!(bp1);
            let r2 = dot_row_vec!(bp2);
            let r3 = dot_row_vec!(bp3);
            let dots = vpaddq_f32(vpaddq_f32(r0, r1), vpaddq_f32(r2, r3));
            acc = vfmaq_f32(acc, scales, dots);
        }
        vst1q_f32(out.as_mut_ptr(), acc);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q8_0_4rows_neon(
    packed: *const u8,
    row_stride: usize,
    x: *const f32,
    blocks: usize,
    out: &mut [f32; 4],
) {
    use std::arch::aarch64::*;
    let p0 = packed;
    let p1 = unsafe { packed.add(row_stride) };
    let p2 = unsafe { packed.add(row_stride * 2) };
    let p3 = unsafe { packed.add(row_stride * 3) };
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    unsafe {
        for b in 0..blocks {
            let xb = x.add(b * 32);
            let x0 = vld1q_f32(xb);
            let x1 = vld1q_f32(xb.add(4));
            let x2 = vld1q_f32(xb.add(8));
            let x3 = vld1q_f32(xb.add(12));
            let x4 = vld1q_f32(xb.add(16));
            let x5 = vld1q_f32(xb.add(20));
            let x6 = vld1q_f32(xb.add(24));
            let x7 = vld1q_f32(xb.add(28));
            let boff = b * Q8_0_BLOCK_BYTES;
            macro_rules! accum_row {
                ($ptr:expr, $acc:expr) => {{
                    let bp = $ptr.add(boff);
                    let scale = half::f16::from_le_bytes([*bp, *bp.add(1)]).to_f32();
                    let q_lo = vld1q_s8(bp.add(2).cast::<i8>());
                    let q_hi = vld1q_s8(bp.add(18).cast::<i8>());
                    let s01 = vmovl_s8(vget_low_s8(q_lo));
                    let s23 = vmovl_high_s8(q_lo);
                    let s45 = vmovl_s8(vget_low_s8(q_hi));
                    let s67 = vmovl_high_s8(q_hi);
                    let mut d0 = vmulq_f32(x0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s01))));
                    let mut d1 = vmulq_f32(x1, vcvtq_f32_s32(vmovl_high_s16(s01)));
                    let mut d2 = vmulq_f32(x2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s23))));
                    let mut d3 = vmulq_f32(x3, vcvtq_f32_s32(vmovl_high_s16(s23)));
                    d0 = vfmaq_f32(d0, x4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s45))));
                    d1 = vfmaq_f32(d1, x5, vcvtq_f32_s32(vmovl_high_s16(s45)));
                    d2 = vfmaq_f32(d2, x6, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s67))));
                    d3 = vfmaq_f32(d3, x7, vcvtq_f32_s32(vmovl_high_s16(s67)));
                    let sum = vaddvq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)));
                    $acc = scale.mul_add(sum, $acc);
                }};
            }
            accum_row!(p0, a0);
            accum_row!(p1, a1);
            accum_row!(p2, a2);
            accum_row!(p3, a3);
        }
    }
    out[0] = a0;
    out[1] = a1;
    out[2] = a2;
    out[3] = a3;
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q8_0_1row_neon(packed: *const u8, x: *const f32, blocks: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc = 0.0f32;
    unsafe {
        for b in 0..blocks {
            let xb = x.add(b * 32);
            let bp = packed.add(b * Q8_0_BLOCK_BYTES);
            let scale = half::f16::from_le_bytes([*bp, *bp.add(1)]).to_f32();
            let q_lo = vld1q_s8(bp.add(2).cast::<i8>());
            let q_hi = vld1q_s8(bp.add(18).cast::<i8>());
            let s01 = vmovl_s8(vget_low_s8(q_lo));
            let s23 = vmovl_high_s8(q_lo);
            let s45 = vmovl_s8(vget_low_s8(q_hi));
            let s67 = vmovl_high_s8(q_hi);
            let mut d0 = vmulq_f32(vld1q_f32(xb), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s01))));
            let mut d1 = vmulq_f32(vld1q_f32(xb.add(4)), vcvtq_f32_s32(vmovl_high_s16(s01)));
            let mut d2 = vmulq_f32(
                vld1q_f32(xb.add(8)),
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(s23))),
            );
            let mut d3 = vmulq_f32(vld1q_f32(xb.add(12)), vcvtq_f32_s32(vmovl_high_s16(s23)));
            d0 = vfmaq_f32(
                d0,
                vld1q_f32(xb.add(16)),
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(s45))),
            );
            d1 = vfmaq_f32(
                d1,
                vld1q_f32(xb.add(20)),
                vcvtq_f32_s32(vmovl_high_s16(s45)),
            );
            d2 = vfmaq_f32(
                d2,
                vld1q_f32(xb.add(24)),
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(s67))),
            );
            d3 = vfmaq_f32(
                d3,
                vld1q_f32(xb.add(28)),
                vcvtq_f32_s32(vmovl_high_s16(s67)),
            );
            let sum = vaddvq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)));
            acc = scale.mul_add(sum, acc);
        }
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn pack_q8_0_scale_bits(
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    p3: *const u8,
) -> std::arch::aarch64::uint16x4_t {
    use std::arch::aarch64::*;
    // SAFETY: Each block starts with an unaligned little-endian FP16 scale.
    unsafe {
        let s0 = u64::from(u16::from_le(p0.cast::<u16>().read_unaligned()));
        let s1 = u64::from(u16::from_le(p1.cast::<u16>().read_unaligned()));
        let s2 = u64::from(u16::from_le(p2.cast::<u16>().read_unaligned()));
        let s3 = u64::from(u16::from_le(p3.cast::<u16>().read_unaligned()));
        vreinterpret_u16_u64(vdup_n_u64(s0 | (s1 << 16) | (s2 << 32) | (s3 << 48)))
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16,dotprod")]
unsafe fn dot_q8_0_8rows_neon_sdot_fp16(
    packed: *const u8,
    row_stride: usize,
    x_scales: *const f32,
    x_hi: *const i8,
    x_lo: *const i8,
    blocks: usize,
    has_next_tile: bool,
    out_a: &mut [f32; 4],
    out_b: &mut [f32; 4],
) {
    use std::arch::aarch64::*;
    let p0 = packed;
    let p1 = unsafe { packed.add(row_stride) };
    let p2 = unsafe { packed.add(row_stride * 2) };
    let p3 = unsafe { packed.add(row_stride * 3) };
    let p4 = unsafe { packed.add(row_stride * 4) };
    let p5 = unsafe { packed.add(row_stride * 5) };
    let p6 = unsafe { packed.add(row_stride * 6) };
    let p7 = unsafe { packed.add(row_stride * 7) };
    let mut acc_a0 = vdupq_n_f32(0.0);
    let mut acc_b0 = vdupq_n_f32(0.0);
    let mut acc_a1 = vdupq_n_f32(0.0);
    let mut acc_b1 = vdupq_n_f32(0.0);
    let zero = vdupq_n_s32(0);
    macro_rules! step_block {
        ($b:expr, $acc_a:expr, $acc_b:expr) => {{
            let xoff = $b * 32;
            let xh0 = vld1q_s8(x_hi.add(xoff));
            let xh1 = vld1q_s8(x_hi.add(xoff + 16));
            let xl0 = vld1q_s8(x_lo.add(xoff));
            let xl1 = vld1q_s8(x_lo.add(xoff + 16));
            let xs = *x_scales.add($b);
            let boff = $b * Q8_0_BLOCK_BYTES;

            let bp0 = p0.add(boff);
            let bp1 = p1.add(boff);
            let bp2 = p2.add(boff);
            let bp3 = p3.add(boff);
            let bp4 = p4.add(boff);
            let bp5 = p5.add(boff);
            let bp6 = p6.add(boff);
            let bp7 = p7.add(boff);

            let u_a = pack_q8_0_scale_bits(bp0, bp1, bp2, bp3);
            let u_b = pack_q8_0_scale_bits(bp4, bp5, bp6, bp7);
            let sc_a = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(u_a)), xs);
            let sc_b = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(u_b)), xs);

            macro_rules! dot_4rows_sdot {
                ($r0:expr, $r1:expr, $r2:expr, $r3:expr) => {{
                    let q0a = vld1q_s8($r0.add(2).cast::<i8>());
                    let q0b = vld1q_s8($r0.add(18).cast::<i8>());
                    let q1a = vld1q_s8($r1.add(2).cast::<i8>());
                    let q1b = vld1q_s8($r1.add(18).cast::<i8>());
                    let q2a = vld1q_s8($r2.add(2).cast::<i8>());
                    let q2b = vld1q_s8($r2.add(18).cast::<i8>());
                    let q3a = vld1q_s8($r3.add(2).cast::<i8>());
                    let q3b = vld1q_s8($r3.add(18).cast::<i8>());
                    let h0 = vdotq_s32(vdotq_s32(zero, q0a, xh0), q0b, xh1);
                    let h1 = vdotq_s32(vdotq_s32(zero, q1a, xh0), q1b, xh1);
                    let h2 = vdotq_s32(vdotq_s32(zero, q2a, xh0), q2b, xh1);
                    let h3 = vdotq_s32(vdotq_s32(zero, q3a, xh0), q3b, xh1);
                    let hi4 = vpaddq_s32(vpaddq_s32(h0, h1), vpaddq_s32(h2, h3));
                    let l0 = vdotq_s32(vdotq_s32(zero, q0a, xl0), q0b, xl1);
                    let l1 = vdotq_s32(vdotq_s32(zero, q1a, xl0), q1b, xl1);
                    let l2 = vdotq_s32(vdotq_s32(zero, q2a, xl0), q2b, xl1);
                    let l3 = vdotq_s32(vdotq_s32(zero, q3a, xl0), q3b, xl1);
                    let lo4 = vpaddq_s32(vpaddq_s32(l0, l1), vpaddq_s32(l2, l3));
                    vaddq_s32(vshlq_n_s32::<8>(hi4), lo4)
                }};
            }
            let dots_a = dot_4rows_sdot!(bp0, bp1, bp2, bp3);
            $acc_a = vfmaq_f32($acc_a, sc_a, vcvtq_f32_s32(dots_a));

            let dots_b = dot_4rows_sdot!(bp4, bp5, bp6, bp7);
            $acc_b = vfmaq_f32($acc_b, sc_b, vcvtq_f32_s32(dots_b));
        }};
    }
    unsafe {
        let mut b = 0usize;
        while b + 2 <= blocks {
            if b + 8 < blocks {
                let pf = (b + 8) * Q8_0_BLOCK_BYTES;
                std::arch::asm!(
                    "prfm pldl1strm, [{p0}]",
                    "prfm pldl1strm, [{p1}]",
                    "prfm pldl1strm, [{p2}]",
                    "prfm pldl1strm, [{p3}]",
                    "prfm pldl1strm, [{p4}]",
                    "prfm pldl1strm, [{p5}]",
                    "prfm pldl1strm, [{p6}]",
                    "prfm pldl1strm, [{p7}]",
                    p0 = in(reg) p0.add(pf),
                    p1 = in(reg) p1.add(pf),
                    p2 = in(reg) p2.add(pf),
                    p3 = in(reg) p3.add(pf),
                    p4 = in(reg) p4.add(pf),
                    p5 = in(reg) p5.add(pf),
                    p6 = in(reg) p6.add(pf),
                    p7 = in(reg) p7.add(pf),
                    options(nostack, readonly, preserves_flags),
                );
            } else if has_next_tile && blocks >= 8 {
                let pf = 8 * row_stride + (b + 8 - blocks) * Q8_0_BLOCK_BYTES;
                std::arch::asm!(
                    "prfm pldl1strm, [{p0}]",
                    "prfm pldl1strm, [{p1}]",
                    "prfm pldl1strm, [{p2}]",
                    "prfm pldl1strm, [{p3}]",
                    "prfm pldl1strm, [{p4}]",
                    "prfm pldl1strm, [{p5}]",
                    "prfm pldl1strm, [{p6}]",
                    "prfm pldl1strm, [{p7}]",
                    p0 = in(reg) p0.add(pf),
                    p1 = in(reg) p1.add(pf),
                    p2 = in(reg) p2.add(pf),
                    p3 = in(reg) p3.add(pf),
                    p4 = in(reg) p4.add(pf),
                    p5 = in(reg) p5.add(pf),
                    p6 = in(reg) p6.add(pf),
                    p7 = in(reg) p7.add(pf),
                    options(nostack, readonly, preserves_flags),
                );
            }
            step_block!(b, acc_a0, acc_b0);
            step_block!(b + 1, acc_a1, acc_b1);
            b += 2;
        }
        if b < blocks {
            step_block!(b, acc_a0, acc_b0);
        }
        vst1q_f32(out_a.as_mut_ptr(), vaddq_f32(acc_a0, acc_a1));
        vst1q_f32(out_b.as_mut_ptr(), vaddq_f32(acc_b0, acc_b1));
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16,dotprod")]
unsafe fn dot_q8_0_4rows_neon_sdot_fp16(
    packed: *const u8,
    row_stride: usize,
    x_scales: *const f32,
    x_hi: *const i8,
    x_lo: *const i8,
    blocks: usize,
    out: &mut [f32; 4],
) {
    use std::arch::aarch64::*;
    let p0 = packed;
    let p1 = unsafe { packed.add(row_stride) };
    let p2 = unsafe { packed.add(row_stride * 2) };
    let p3 = unsafe { packed.add(row_stride * 3) };
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let zero = vdupq_n_s32(0);
    macro_rules! step_block4 {
        ($b:expr, $acc:expr) => {{
            let xoff = $b * 32;
            let xh0 = vld1q_s8(x_hi.add(xoff));
            let xh1 = vld1q_s8(x_hi.add(xoff + 16));
            let xl0 = vld1q_s8(x_lo.add(xoff));
            let xl1 = vld1q_s8(x_lo.add(xoff + 16));
            let xs = *x_scales.add($b);
            let boff = $b * Q8_0_BLOCK_BYTES;
            let bp0 = p0.add(boff);
            let bp1 = p1.add(boff);
            let bp2 = p2.add(boff);
            let bp3 = p3.add(boff);
            let u = pack_q8_0_scale_bits(bp0, bp1, bp2, bp3);
            let scales = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(u)), xs);
            let q0a = vld1q_s8(bp0.add(2).cast::<i8>());
            let q0b = vld1q_s8(bp0.add(18).cast::<i8>());
            let q1a = vld1q_s8(bp1.add(2).cast::<i8>());
            let q1b = vld1q_s8(bp1.add(18).cast::<i8>());
            let q2a = vld1q_s8(bp2.add(2).cast::<i8>());
            let q2b = vld1q_s8(bp2.add(18).cast::<i8>());
            let q3a = vld1q_s8(bp3.add(2).cast::<i8>());
            let q3b = vld1q_s8(bp3.add(18).cast::<i8>());
            let h0 = vdotq_s32(vdotq_s32(zero, q0a, xh0), q0b, xh1);
            let h1 = vdotq_s32(vdotq_s32(zero, q1a, xh0), q1b, xh1);
            let h2 = vdotq_s32(vdotq_s32(zero, q2a, xh0), q2b, xh1);
            let h3 = vdotq_s32(vdotq_s32(zero, q3a, xh0), q3b, xh1);
            let hi4 = vpaddq_s32(vpaddq_s32(h0, h1), vpaddq_s32(h2, h3));
            let l0 = vdotq_s32(vdotq_s32(zero, q0a, xl0), q0b, xl1);
            let l1 = vdotq_s32(vdotq_s32(zero, q1a, xl0), q1b, xl1);
            let l2 = vdotq_s32(vdotq_s32(zero, q2a, xl0), q2b, xl1);
            let l3 = vdotq_s32(vdotq_s32(zero, q3a, xl0), q3b, xl1);
            let lo4 = vpaddq_s32(vpaddq_s32(l0, l1), vpaddq_s32(l2, l3));
            let dots = vaddq_s32(vshlq_n_s32::<8>(hi4), lo4);
            $acc = vfmaq_f32($acc, scales, vcvtq_f32_s32(dots));
        }};
    }
    unsafe {
        let mut b = 0usize;
        while b + 2 <= blocks {
            if b + 8 < blocks {
                let pf = (b + 8) * Q8_0_BLOCK_BYTES;
                std::arch::asm!(
                    "prfm pldl1strm, [{p0}]",
                    "prfm pldl1strm, [{p1}]",
                    "prfm pldl1strm, [{p2}]",
                    "prfm pldl1strm, [{p3}]",
                    p0 = in(reg) p0.add(pf),
                    p1 = in(reg) p1.add(pf),
                    p2 = in(reg) p2.add(pf),
                    p3 = in(reg) p3.add(pf),
                    options(nostack, readonly, preserves_flags),
                );
            }
            step_block4!(b, acc0);
            step_block4!(b + 1, acc1);
            b += 2;
        }
        if b < blocks {
            step_block4!(b, acc0);
        }
        vst1q_f32(out.as_mut_ptr(), vaddq_f32(acc0, acc1));
    }
}

/// Quantize a finite `f32` activation row into 15-bit split-byte `(scale, q_hi, q_lo)`
/// blocks such that `q15 = 256 * q_hi + q_lo` (`q_hi in [-127, 127]`, `q_lo in [-128, 127]`).
/// Returns `false` if any element is non-finite so the caller falls back to exact FP32 NEON.
#[cfg(target_arch = "aarch64")]
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_activation_split15_neon(
    x: &[f32],
    blocks: usize,
    x_scales: &mut [f32],
    x_hi: &mut [i8],
    x_lo: &mut [i8],
) -> bool {
    use std::arch::aarch64::*;
    const MAX_Q15: f32 = 32512.0; // 127 * 256
    let v_exp_mask = vdupq_n_u32(0x7f80_0000);
    let v_clamp_hi = vdupq_n_f32(MAX_Q15);
    let v_clamp_lo = vdupq_n_f32(-MAX_Q15);
    let v_128 = vdupq_n_s32(128);
    let xp = x.as_ptr();
    let hp = x_hi.as_mut_ptr();
    let lp = x_lo.as_mut_ptr();
    unsafe {
        for b in 0..blocks {
            let base = xp.add(b * 32);
            let v0 = vld1q_f32(base);
            let v1 = vld1q_f32(base.add(4));
            let v2 = vld1q_f32(base.add(8));
            let v3 = vld1q_f32(base.add(12));
            let v4 = vld1q_f32(base.add(16));
            let v5 = vld1q_f32(base.add(20));
            let v6 = vld1q_f32(base.add(24));
            let v7 = vld1q_f32(base.add(28));
            // Check finiteness: any NaN or Inf has exponent bits == 0x7f80_0000.
            let nf0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), v_exp_mask), v_exp_mask);
            let nf1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), v_exp_mask), v_exp_mask);
            let nf2 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v2), v_exp_mask), v_exp_mask);
            let nf3 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v3), v_exp_mask), v_exp_mask);
            let nf4 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v4), v_exp_mask), v_exp_mask);
            let nf5 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v5), v_exp_mask), v_exp_mask);
            let nf6 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v6), v_exp_mask), v_exp_mask);
            let nf7 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v7), v_exp_mask), v_exp_mask);
            let any_nf = vorrq_u32(
                vorrq_u32(vorrq_u32(nf0, nf1), vorrq_u32(nf2, nf3)),
                vorrq_u32(vorrq_u32(nf4, nf5), vorrq_u32(nf6, nf7)),
            );
            if vmaxvq_u32(any_nf) != 0 {
                return false;
            }
            let m01 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
            let m23 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
            let m45 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
            let m67 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
            let amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67)));
            let h_dst = hp.add(b * 32);
            let l_dst = lp.add(b * 32);
            if amax == 0.0 {
                *x_scales.get_unchecked_mut(b) = 0.0;
                let z = vdupq_n_s8(0);
                vst1q_s8(h_dst, z);
                vst1q_s8(h_dst.add(16), z);
                vst1q_s8(l_dst, z);
                vst1q_s8(l_dst.add(16), z);
            } else {
                *x_scales.get_unchecked_mut(b) = amax / MAX_Q15;
                let inv_scale = vdupq_n_f32(MAX_Q15 / amax);
                macro_rules! q4 {
                    ($v:expr) => {{
                        let clamped =
                            vmaxq_f32(vminq_f32(vmulq_f32($v, inv_scale), v_clamp_hi), v_clamp_lo);
                        let q15 = vcvtnq_s32_f32(clamped);
                        let qh = vshrq_n_s32::<8>(vaddq_s32(q15, v_128));
                        let ql = vsubq_s32(q15, vshlq_n_s32::<8>(qh));
                        (vmovn_s32(qh), vmovn_s32(ql))
                    }};
                }
                let (h0, l0) = q4!(v0);
                let (h1, l1) = q4!(v1);
                let (h2, l2) = q4!(v2);
                let (h3, l3) = q4!(v3);
                let (h4, l4) = q4!(v4);
                let (h5, l5) = q4!(v5);
                let (h6, l6) = q4!(v6);
                let (h7, l7) = q4!(v7);
                vst1q_s8(
                    h_dst,
                    vcombine_s8(
                        vmovn_s16(vcombine_s16(h0, h1)),
                        vmovn_s16(vcombine_s16(h2, h3)),
                    ),
                );
                vst1q_s8(
                    h_dst.add(16),
                    vcombine_s8(
                        vmovn_s16(vcombine_s16(h4, h5)),
                        vmovn_s16(vcombine_s16(h6, h7)),
                    ),
                );
                vst1q_s8(
                    l_dst,
                    vcombine_s8(
                        vmovn_s16(vcombine_s16(l0, l1)),
                        vmovn_s16(vcombine_s16(l2, l3)),
                    ),
                );
                vst1q_s8(
                    l_dst.add(16),
                    vcombine_s8(
                        vmovn_s16(vcombine_s16(l4, l5)),
                        vmovn_s16(vcombine_s16(l6, l7)),
                    ),
                );
            }
        }
    }
    true
}

#[cfg(target_arch = "aarch64")]
fn quantize_activation_split15_into(
    x: &[f32],
    blocks: usize,
    x_scales: &mut [f32],
    x_hi: &mut [i8],
    x_lo: &mut [i8],
) -> bool {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON feature detected; slices have length >= blocks * 32 / blocks.
        return unsafe { quantize_activation_split15_neon(x, blocks, x_scales, x_hi, x_lo) };
    }
    const MAX_Q15: f32 = 32512.0; // 127 * 256
    for b in 0..blocks {
        let slice = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in slice {
            if !v.is_finite() {
                return false;
            }
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 {
            x_scales[b] = 0.0;
            x_hi[b * 32..(b + 1) * 32].fill(0);
            x_lo[b * 32..(b + 1) * 32].fill(0);
        } else {
            let scale = amax / MAX_Q15;
            let inv_scale = MAX_Q15 / amax;
            x_scales[b] = scale;
            let hi_out = &mut x_hi[b * 32..(b + 1) * 32];
            let lo_out = &mut x_lo[b * 32..(b + 1) * 32];
            for i in 0..32 {
                let q15 = (slice[i] * inv_scale)
                    .round_ties_even()
                    .clamp(-MAX_Q15, MAX_Q15) as i32;
                let qh = (q15 + 128) >> 8;
                let ql = q15 - (qh << 8);
                hi_out[i] = qh as i8;
                lo_out[i] = ql as i8;
            }
        }
    }
    true
}

#[cfg(target_arch = "aarch64")]
pub(super) fn uses_q8_0_f32_neon(format: BlockFormat, k: usize) -> bool {
    matches!(
        format,
        BlockFormat::Q8_0 | BlockFormat::Onnx(nxrt_ir::dequantize_packed::Format::Q8_0)
    ) && k.is_multiple_of(Q8_0_QK)
        && std::arch::is_aarch64_feature_detected!("neon")
}

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn project_q8_0_f32_neon(
    packed: &[u8],
    activations: &[f32],
    rows: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    output: &mut [f32],
) {
    const STACK_BLOCKS: usize = 512; // covers k <= 16384 with zero heap allocs
    let blocks = k / Q8_0_QK;
    let row_stride = blocks * Q8_0_BLOCK_BYTES;
    let threads = crate::kernels::decoded_projection::active_projection_pool_width().max(1);
    let has_fp16 = std::arch::is_aarch64_feature_detected!("fp16");
    let has_dotprod = has_fp16 && std::arch::is_aarch64_feature_detected!("dotprod");
    let chunk_cols = n.div_ceil(threads * 4).next_multiple_of(8).clamp(16, 256);
    let parallel = n.saturating_mul(k) >= 32 * 1024
        && threads > 1
        && crate::task_runtime::caller_has_standard_fp_mode()
        && !crate::task_runtime::in_task();
    if rows >= 2 && has_dotprod && n >= 16 {
        // Multi-token prefill: quantize all activation rows once, then run a
        // single parallel pass over 32-column (128-byte cache-line-aligned) tiles
        // keeping 8 Q8_0 weight rows (~17–70 KiB) L1D-hot across every token.
        let mut xs_all = vec![0.0f32; rows * blocks];
        let mut xh_all = vec![0i8; rows * blocks * Q8_0_QK];
        let mut xl_all = vec![0i8; rows * blocks * Q8_0_QK];
        let mut all_finite = true;
        for r in 0..rows {
            let x = &activations[r * k..(r + 1) * k];
            if !quantize_activation_split15_into(
                x,
                blocks,
                &mut xs_all[r * blocks..(r + 1) * blocks],
                &mut xh_all[r * blocks * Q8_0_QK..(r + 1) * blocks * Q8_0_QK],
                &mut xl_all[r * blocks * Q8_0_QK..(r + 1) * blocks * Q8_0_QK],
            ) {
                all_finite = false;
                break;
            }
        }
        if all_finite {
            #[derive(Clone, Copy)]
            struct SyncMutPtr(*mut f32);
            // SAFETY: workers write strictly disjoint column tiles `col_start..col_end`
            // within each output row `r * n`.
            unsafe impl Send for SyncMutPtr {}
            unsafe impl Sync for SyncMutPtr {}

            let out_ptr = SyncMutPtr(output.as_mut_ptr());
            let tile_cols = 32usize; // 128 B output alignment = 1 Apple Silicon cache line
            let num_tiles = n.div_ceil(tile_cols);
            let tiled_rows = rows / q8_0_neon_prefill::ROWS * q8_0_neon_prefill::ROWS;
            let run_tile = |tile: usize| {
                let col_start = tile * tile_cols;
                let take = (n - col_start).min(tile_cols);
                let full8 = take / 8 * 8;
                let full4 = take / 4 * 4;
                let mut tmp_a = [0.0f32; 4];
                let mut tmp_b = [0.0f32; 4];
                let out_base = out_ptr;
                let write4 = |r: usize, col: usize, values: &[f32; 4]| {
                    // SAFETY: The tile owns these four columns of row r.
                    unsafe {
                        let dst = out_base.0.add(r * n + col);
                        if let Some(b) = bias {
                            for i in 0..4 {
                                *dst.add(i) = values[i] + b[col + i];
                            }
                        } else {
                            std::ptr::copy_nonoverlapping(values.as_ptr(), dst, 4);
                        }
                    }
                };
                if tiled_rows != 0 {
                    for local in (0..full4).step_by(4) {
                        let col = col_start + local;
                        let weights = &packed[col * row_stride..(col + 4) * row_stride];
                        for r in (0..tiled_rows).step_by(q8_0_neon_prefill::ROWS) {
                            let end = r + q8_0_neon_prefill::ROWS;
                            // SAFETY: fp16+dotprod was detected and these are complete tiles.
                            let tile = unsafe {
                                q8_0_neon_prefill::project_tile(
                                    weights,
                                    row_stride,
                                    &xs_all[r * blocks..end * blocks],
                                    &xh_all[r * k..end * k],
                                    &xl_all[r * k..end * k],
                                    blocks,
                                )
                            };
                            for (offset, row) in tile.iter().enumerate() {
                                write4(r + offset, col, row);
                            }
                        }
                    }
                }
                for local in (0..full8).step_by(8) {
                    let col = col_start + local;
                    let w_ptr = unsafe { packed.as_ptr().add(col * row_stride) };
                    for r in tiled_rows..rows {
                        unsafe {
                            dot_q8_0_8rows_neon_sdot_fp16(
                                w_ptr,
                                row_stride,
                                xs_all.as_ptr().add(r * blocks),
                                xh_all.as_ptr().add(r * blocks * Q8_0_QK),
                                xl_all.as_ptr().add(r * blocks * Q8_0_QK),
                                blocks,
                                false,
                                &mut tmp_a,
                                &mut tmp_b,
                            );
                        }
                        write4(r, col, &tmp_a);
                        write4(r, col + 4, &tmp_b);
                    }
                }
                if full4 > full8 {
                    let col = col_start + full8;
                    let w_ptr = unsafe { packed.as_ptr().add(col * row_stride) };
                    for r in tiled_rows..rows {
                        unsafe {
                            dot_q8_0_4rows_neon_sdot_fp16(
                                w_ptr,
                                row_stride,
                                xs_all.as_ptr().add(r * blocks),
                                xh_all.as_ptr().add(r * blocks * Q8_0_QK),
                                xl_all.as_ptr().add(r * blocks * Q8_0_QK),
                                blocks,
                                &mut tmp_a,
                            );
                        }
                        write4(r, col, &tmp_a);
                    }
                }
                for offset in full4..take {
                    let col = col_start + offset;
                    let w_ptr = unsafe { packed.as_ptr().add(col * row_stride) };
                    let b_val = bias.map_or(0.0, |b| b[col]);
                    for r in 0..rows {
                        unsafe {
                            let val =
                                dot_q8_0_1row_neon(w_ptr, activations.as_ptr().add(r * k), blocks);
                            *out_base.0.add(r * n + col) = val + b_val;
                        }
                    }
                }
            };
            if parallel && num_tiles > 1 {
                if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
                    (0..num_tiles).into_par_iter().for_each(run_tile);
                } else {
                    crate::task_runtime::for_each_range(num_tiles, 1, |start, end| {
                        for tile in start..end {
                            run_tile(tile);
                        }
                    });
                }
            } else {
                for tile in 0..num_tiles {
                    run_tile(tile);
                }
            }
            return;
        }
    }
    let mut stack_scales = [0.0f32; STACK_BLOCKS];
    let mut stack_hi = [0i8; STACK_BLOCKS * 32];
    let mut stack_lo = [0i8; STACK_BLOCKS * 32];
    let mut heap_scales = Vec::new();
    let mut heap_hi = Vec::new();
    let mut heap_lo = Vec::new();
    if has_dotprod && n >= 16 && blocks > STACK_BLOCKS {
        heap_scales.resize(blocks, 0.0f32);
        heap_hi.resize(blocks * 32, 0i8);
        heap_lo.resize(blocks * 32, 0i8);
    }
    for r in 0..rows {
        let x = &activations[r * k..(r + 1) * k];
        let y = &mut output[r * n..(r + 1) * n];
        let (xs_buf, xh_buf, xl_buf): (&mut [f32], &mut [i8], &mut [i8]) = if blocks <= STACK_BLOCKS
        {
            (
                &mut stack_scales[..blocks],
                &mut stack_hi[..blocks * 32],
                &mut stack_lo[..blocks * 32],
            )
        } else {
            (&mut heap_scales, &mut heap_hi, &mut heap_lo)
        };
        // Use 15-bit split-byte SDOT on non-trivial projections (n >= 16) when
        // all activations are finite; amortizes quantization across >= 16 rows
        // and runs 4.7x fewer NEON instructions per block at ~1.5e-5 precision.
        let use_sdot = has_dotprod
            && n >= 16
            && quantize_activation_split15_into(x, blocks, xs_buf, xh_buf, xl_buf);
        let xs_slice: &[f32] = xs_buf;
        let xh_slice: &[i8] = xh_buf;
        let xl_slice: &[i8] = xl_buf;
        let compute_chunk = |col_start: usize, dst: &mut [f32]| {
            if use_sdot {
                let full8 = dst.len() / 8 * 8;
                let full4 = dst.len() / 4 * 4;
                let mut tmp_a = [0.0f32; 4];
                let mut tmp_b = [0.0f32; 4];
                for local in (0..full8).step_by(8) {
                    let col = col_start + local;
                    // SAFETY: col + 7 < n, packed has length n * row_stride, and dotprod+fp16 detected.
                    unsafe {
                        dot_q8_0_8rows_neon_sdot_fp16(
                            packed.as_ptr().add(col * row_stride),
                            row_stride,
                            xs_slice.as_ptr(),
                            xh_slice.as_ptr(),
                            xl_slice.as_ptr(),
                            blocks,
                            local + 8 < full8,
                            &mut tmp_a,
                            &mut tmp_b,
                        );
                    }
                    if let Some(b) = bias {
                        for i in 0..4 {
                            dst[local + i] = tmp_a[i] + b[col + i];
                            dst[local + 4 + i] = tmp_b[i] + b[col + 4 + i];
                        }
                    } else {
                        dst[local..local + 4].copy_from_slice(&tmp_a);
                        dst[local + 4..local + 8].copy_from_slice(&tmp_b);
                    }
                }
                if full4 > full8 {
                    let col = col_start + full8;
                    // SAFETY: col + 3 < n, packed has length n * row_stride, and dotprod+fp16 detected.
                    unsafe {
                        dot_q8_0_4rows_neon_sdot_fp16(
                            packed.as_ptr().add(col * row_stride),
                            row_stride,
                            xs_slice.as_ptr(),
                            xh_slice.as_ptr(),
                            xl_slice.as_ptr(),
                            blocks,
                            &mut tmp_a,
                        );
                    }
                    if let Some(b) = bias {
                        for i in 0..4 {
                            dst[full8 + i] = tmp_a[i] + b[col + i];
                        }
                    } else {
                        dst[full8..full8 + 4].copy_from_slice(&tmp_a);
                    }
                }
                for (offset, slot) in dst[full4..].iter_mut().enumerate() {
                    let col = col_start + full4 + offset;
                    let val = unsafe {
                        dot_q8_0_1row_neon(
                            packed.as_ptr().add(col * row_stride),
                            x.as_ptr(),
                            blocks,
                        )
                    };
                    *slot = val + bias.map_or(0.0, |b| b[col]);
                }
                return;
            }
            let full = dst.len() / 4 * 4;
            let mut tmp = [0.0f32; 4];
            for local in (0..full).step_by(4) {
                let col = col_start + local;
                // SAFETY: col + 3 < n and packed has length n * row_stride.
                unsafe {
                    if has_fp16 {
                        dot_q8_0_4rows_neon_fp16(
                            packed.as_ptr().add(col * row_stride),
                            row_stride,
                            x.as_ptr(),
                            blocks,
                            &mut tmp,
                        );
                    } else {
                        dot_q8_0_4rows_neon(
                            packed.as_ptr().add(col * row_stride),
                            row_stride,
                            x.as_ptr(),
                            blocks,
                            &mut tmp,
                        );
                    }
                }
                if let Some(b) = bias {
                    for i in 0..4 {
                        dst[local + i] = tmp[i] + b[col + i];
                    }
                } else {
                    dst[local..local + 4].copy_from_slice(&tmp);
                }
            }
            for (offset, slot) in dst[full..].iter_mut().enumerate() {
                let col = col_start + full + offset;
                // SAFETY: col < n and packed has length n * row_stride.
                let val = unsafe {
                    dot_q8_0_1row_neon(packed.as_ptr().add(col * row_stride), x.as_ptr(), blocks)
                };
                *slot = val + bias.map_or(0.0, |b| b[col]);
            }
        };
        if parallel {
            // Split strictly on 8-column boundaries so every interior chunk
            // takes the same SDOT8 path as serial execution (no thread-count-
            // dependent SDOT8/SDOT4 rounding drift).
            let aligned = (y.len() / 8) * 8;
            let (y_aligned, y_tail) = y.split_at_mut(aligned);
            if !y_aligned.is_empty() {
                if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
                    y_aligned
                        .par_chunks_mut(chunk_cols)
                        .enumerate()
                        .for_each(|(chunk, dst)| compute_chunk(chunk * chunk_cols, dst));
                } else {
                    let min_groups = (chunk_cols / 8).max(1);
                    crate::task_runtime::chunk_runs_mut(
                        y_aligned,
                        8,
                        min_groups,
                        |first_group, dst| compute_chunk(first_group * 8, dst),
                    );
                }
            }
            if !y_tail.is_empty() {
                compute_chunk(aligned, y_tail);
            }
        } else {
            compute_chunk(0, y);
        }
    }
}

fn decode_q8_0_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), Q8_0_BLOCK_BYTES);
    debug_assert_eq!(output.len(), Q8_0_QK);
    let source = block.try_into().expect("validated Q8_0 block byte width");
    nxrt_quantization::dequantize_q8_0_block(
        source,
        output.try_into().expect("validated Q8_0 output width"),
    );
}

pub(super) fn required_positive_attr(node: &Node, name: &str) -> Result<usize> {
    let value = optional_int_attr(node, name)?
        .ok_or_else(|| error(format!("missing required integer attribute '{name}'")))?;
    if value <= 0 {
        return Err(error(format!(
            "attribute '{name}' must be positive, got {value}"
        )));
    }
    Ok(value as usize)
}

pub(super) fn optional_int_attr(node: &Node, name: &str) -> Result<Option<i64>> {
    match node.attr(name) {
        Some(attribute) => attribute
            .as_int()
            .map(Some)
            .ok_or_else(|| error(format!("attribute '{name}' must be an integer"))),
        None => Ok(None),
    }
}

fn require_dtype(name: &str, got: DataType, expected: DataType) -> Result<()> {
    if got != expected {
        return Err(error(format!(
            "{name} must have dtype {expected:?}, got {got:?}"
        )));
    }
    Ok(())
}

fn require_shape(name: &str, got: &[usize], expected: &[usize]) -> Result<()> {
    if got != expected {
        return Err(error(format!(
            "{name} must have shape {expected:?}, got {got:?}"
        )));
    }
    Ok(())
}

fn error(message: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("{DOMAIN}::{OP}: {}", message.into()))
}

#[cfg(test)]
/// Build a decodable packed projection tensor `[experts, out_features,
/// ceil(in_features/qk), block_bytes]` for an arbitrary native format. Each
/// block is filled with a deterministic byte pattern plus the format's own
/// scale header so every decoder accepts it. This is the fixture that lets a
/// single projection carry its own qtype/block width independently of the
/// other projections (the whole point of the mixed-projection ABI).
pub(super) fn packed_for_format(
    format: BlockFormat,
    experts: usize,
    out_features: usize,
    in_features: usize,
) -> Vec<u8> {
    let block_bytes = format.block_bytes();
    let blocks_per_row = in_features.div_ceil(format.qk());
    let mut packed = vec![0u8; experts * out_features * blocks_per_row * block_bytes];
    for (block_index, block) in packed.chunks_exact_mut(block_bytes).enumerate() {
        for (index, byte) in block.iter_mut().enumerate() {
            *byte = block_index.wrapping_mul(29).wrapping_add(index * 17) as u8;
        }
        match format {
            BlockFormat::Mxfp4 => block[0] = 127,
            BlockFormat::Iq1M => {
                // The f16 scale is distributed over four high nibbles.
                let bits = half::f16::from_f32(0.125).to_bits();
                for group in 0..4 {
                    let scale = ((bits >> (4 * group)) & 0xf) << 12;
                    block[48 + 2 * group..50 + 2 * group].copy_from_slice(&scale.to_le_bytes());
                }
            }
            BlockFormat::Q2K => {
                block[80..82].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes());
                block[82..84].copy_from_slice(&half::f16::from_f32(0.0625).to_le_bytes());
            }
            BlockFormat::Q3K => {
                block[108..110].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes())
            }
            BlockFormat::Q5K => {
                block[..2].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes());
                block[2..4].copy_from_slice(&half::f16::from_f32(0.0625).to_le_bytes());
            }
            BlockFormat::Q6K => {
                block[208..210].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes())
            }
            _ => block[..2].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes()),
        }
    }
    packed
}

// Test-only observation of actual metadata planning, scoped to the calling
// thread so unrelated parallel tests cannot turn a warm-cache check into noise.
#[cfg(test)]
thread_local! {
    static WORKSPACE_METADATA_QUERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::super::weight_cache::{
        DEFAULT_DENSE_WEIGHT_CACHE_BYTES, parse_dense_weight_cache_bytes,
    };
    use super::*;
    use crate::CpuExecutionProvider;
    use crate::kernels::testutil::PreparedTestKernel;
    use crate::kernels::testutil::{InitialWorkspaceForTest, Owned};
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_ir::{Attribute, Graph, NodeId, static_shape};
    use nxrt_loader::Model;

    fn model_node(
        format: &str,
        a_shape: &[usize],
        b_shape: &[usize],
        output_shape: &[usize],
        k: usize,
        n: usize,
        with_bias: bool,
    ) -> (Graph, NodeId) {
        let mut graph = Graph::new();
        graph.set_opset_import(DOMAIN, 1);
        let a = graph.create_named_value(
            "A",
            DataType::Float32,
            static_shape(a_shape.iter().copied()),
        );
        graph.add_input(a);
        let packed_b = graph.create_named_value(
            "packed_B",
            DataType::Uint8,
            static_shape(b_shape.iter().copied()),
        );
        graph.add_input(packed_b);
        let mut inputs = vec![Some(a), Some(packed_b)];
        if with_bias {
            let bias = graph.create_named_value("bias", DataType::Float32, static_shape([n]));
            graph.add_input(bias);
            inputs.push(Some(bias));
        }
        let output = graph.create_named_value(
            "Y",
            DataType::Float32,
            static_shape(output_shape.iter().copied()),
        );
        let mut node = Node::new(NodeId(0), OP, inputs, vec![output]);
        node.set_domain(DOMAIN);
        node.attributes.insert("K".into(), Attribute::Int(k as i64));
        node.attributes.insert("N".into(), Attribute::Int(n as i64));
        node.attributes.insert(
            "format".into(),
            Attribute::String(format.as_bytes().to_vec()),
        );
        node.attributes
            .insert("block_layout_version".into(), Attribute::Int(1));
        let node = graph.insert_node(node);
        graph.add_output(output);
        (graph, node)
    }

    fn compute_values(tensor: &Owned, dtype: DataType) -> Vec<f32> {
        match dtype {
            DataType::Float32 => tensor.to_f32(),
            DataType::Float16 => tensor.to_f16_as_f32(),
            DataType::BFloat16 => tensor.to_bf16_as_f32(),
            _ => panic!("test requires a supported compute storage dtype, got {dtype:?}"),
        }
    }

    fn kernel(graph: &Graph, node: NodeId) -> Box<dyn Kernel> {
        let model = Model::new(graph);
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 1)
            .expect("CPU EP must register BlockQuantizedMatMul")
    }

    #[test]
    fn execution_refinement_selects_current_pool_and_consumes_plan() {
        use std::num::NonZeroUsize;
        const R: usize = 3;
        const K: usize = 32;
        const N: usize = 64;
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let mut kernel = one.install(|| BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: K,
            n: N,
            format: BlockFormat::Mxfp4,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::with_limit(0)),
        });
        let mut packed = Vec::new();
        for _ in 0..N {
            packed.push(127);
            packed.extend([0x22; 16]);
        }
        let x = Owned::f32(&[R, K], &[1.; R * K]);
        let w = Owned::u8(&[N, 1, 17], &packed);
        let mut y = Owned::zeros_f32(&[R, N]);
        for target in [&four, &one, &four] {
            let width = target.current_num_threads();
            let kernel = &mut kernel;
            let (x, w, y) = (&x, &w, &mut y);
            target.install(move || {
                let inputs = [x.view(), w.view()];
                let metadata = inputs
                    .iter()
                    .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                    .collect::<Vec<_>>();
                let cached = kernel.workspace_requirement(&metadata, &[]).unwrap();
                assert!(matches!(
                    cached,
                    nxrt_ep_api::WorkspacePreparation::Deferred
                ));
                let req = kernel
                    .workspace_requirement_for_execution(&inputs, &[], &metadata, &[], Some(cached))
                    .unwrap()
                    .initial_requirement()
                    .unwrap();
                let tile = if super::super::matmul::serial_projection_is_portable() {
                    4
                } else {
                    1
                };
                let expected = (2 * R * N + width * tile * K) * 4;
                assert_eq!(req.capacity.minimum(), expected as u64);
                let mut scratch = vec![f32::NAN; expected / 4 + 7];
                scratch[expected / 4..].fill(83.);
                let view = WorkspaceView::new(
                    nxrt_ep_api::DevicePtrMut(scratch.as_mut_ptr().cast()),
                    expected,
                );
                for preparation in [Some(cached), None] {
                    let queries_before = WORKSPACE_METADATA_QUERIES.with(std::cell::Cell::get);
                    assert_eq!(
                        kernel
                            .workspace_requirement_for_execution(
                                &inputs,
                                &[y.view_mut()],
                                &metadata,
                                &[],
                                preparation
                            )
                            .unwrap()
                            .initial_requirement()
                            .unwrap(),
                        req
                    );
                    assert_eq!(
                        WORKSPACE_METADATA_QUERIES.with(std::cell::Cell::get) - queries_before,
                        0,
                        "live refinement must not issue a metadata query"
                    );
                    let selected = kernel
                        .prepared_projection
                        .borrow()
                        .as_ref()
                        .unwrap()
                        .projection;
                    let explicit = super::super::decoded_projection::DecodedProjectionPlan::new(
                        NonZeroUsize::new(width).unwrap(),
                        NonZeroUsize::new(tile).unwrap(),
                    );
                    assert_eq!(
                        selected.layout(R, K, N).unwrap().bytes(),
                        explicit.layout(R, K, N).unwrap().bytes()
                    );
                    kernel
                        .execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(view))
                        .unwrap();
                    assert!(y.to_f32().iter().all(|v| *v == K as f32));
                    assert!(scratch[expected / 4..].iter().all(|v| *v == 83.));
                    let unchanged = y.bytes.clone();
                    assert!(
                        kernel
                            .execute_admitted_with_workspace(
                                &inputs,
                                &mut [y.view_mut()],
                                Some(view)
                            )
                            .unwrap_err()
                            .to_string()
                            .contains("absent or consumed")
                    );
                    kernel
                        .workspace_requirement_for_execution(
                            &inputs,
                            &[y.view_mut()],
                            &metadata,
                            &[],
                            None,
                        )
                        .unwrap();
                    let mut invalid = metadata.clone();
                    invalid[0].present = false;
                    assert!(
                        kernel
                            .workspace_requirement_for_execution(
                                &inputs,
                                &[y.view_mut()],
                                &invalid,
                                &[],
                                None
                            )
                            .is_err()
                    );
                    assert!(
                        kernel
                            .execute_admitted_with_workspace(
                                &inputs,
                                &mut [y.view_mut()],
                                Some(view)
                            )
                            .unwrap_err()
                            .to_string()
                            .contains("absent or consumed")
                    );
                    assert_eq!(y.bytes, unchanged);
                }
            });
        }
    }

    #[test]
    fn prepared_projection_fills_caller_destination_and_preserves_separate_previous_output() {
        for format in [BlockFormat::Mxfp4, BlockFormat::Q8_0] {
            for (rows, k, n) in [
                (0, 32, 13),
                (1, 32, 13),
                (3, 35, 13),
                (3, 32, 1),
                (3, 0, 13),
                (3, 32, 0),
            ] {
                let packed = packed_for_format(format, 1, n, k);
                let input: Vec<_> = (0..rows * k).map(|i| (i % 19) as f32 / 100.).collect();
                let bias: Vec<_> = (0..n).map(|i| i as f32 / 10.).collect();
                let expected =
                    linear_packed_grouped(format, &packed, &input, rows, k, n, Some(&bias))
                        .unwrap();
                let plan = projection_plan();
                let mut scratch = vec![f32::NAN; plan.layout(rows, k, n).unwrap().bytes() / 4];
                let mut actual = vec![f32::NAN; rows * n];
                linear_packed_prepared(
                    format,
                    &packed,
                    &input,
                    rows,
                    k,
                    n,
                    Some(&bias),
                    plan,
                    &mut ProjectionScratch::test_binding(&mut scratch),
                    &mut actual,
                )
                .unwrap();
                assert_eq!(
                    actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "{format:?} rows={rows} K={k} N={n}"
                );
                scratch.fill(f32::NEG_INFINITY);
                let mut next = vec![f32::NEG_INFINITY; rows * n];
                linear_packed_prepared(
                    format,
                    &packed,
                    &input,
                    rows,
                    k,
                    n,
                    Some(&bias),
                    plan,
                    &mut ProjectionScratch::test_binding(&mut scratch),
                    &mut next,
                )
                .unwrap();
                assert_eq!(
                    actual, next,
                    "later projection overwrites scratch without modifying previous owned output"
                );
            }
        }
    }

    #[test]
    fn prepared_projection_bounds_caller_target_and_rejects_invalid_extents_before_writes() {
        let (rows, k, n) = (3, 35, 13);
        let format = BlockFormat::Mxfp4;
        let packed = packed_for_format(format, 1, n, k);
        let input = vec![0.125; rows * k];
        let bias = vec![0.5; n];
        let expected =
            linear_packed_grouped(format, &packed, &input, rows, k, n, Some(&bias)).unwrap();
        let plan = projection_plan();
        let scratch_len = plan.layout(rows, k, n).unwrap().bytes() / 4;
        let mut scratch = vec![f32::NAN; scratch_len];
        let guard = 123.5f32;
        let elements = rows * n;
        let mut backing = vec![guard; elements + 2];
        linear_packed_prepared(
            format,
            &packed,
            &input,
            rows,
            k,
            n,
            Some(&bias),
            plan,
            &mut ProjectionScratch::test_binding(&mut scratch),
            &mut backing[1..1 + elements],
        )
        .unwrap();
        assert_eq!(backing[0], guard);
        assert_eq!(backing[elements + 1], guard);
        assert_eq!(&backing[1..1 + elements], expected);
        for (packed_len, input_len, output_len, workspace_len, extra_bias) in [
            (packed.len() - 1, input.len(), elements, scratch_len, false),
            (packed.len(), input.len() - 1, elements, scratch_len, false),
            (packed.len(), input.len(), elements, scratch_len, true),
            (packed.len(), input.len(), 0, scratch_len, false),
            (packed.len(), input.len(), elements - 1, scratch_len, false),
            (packed.len(), input.len(), elements + 1, scratch_len, false),
            (packed.len(), input.len(), elements, 0, false),
            (packed.len(), input.len(), elements, scratch_len - 1, false),
        ] {
            let mut output = vec![guard; output_len];
            let bias = vec![0.5; n + usize::from(extra_bias)];
            let error = linear_packed_prepared(
                format,
                &packed[..packed_len],
                &input[..input_len],
                rows,
                k,
                n,
                Some(&bias),
                plan,
                &mut ProjectionScratch::test_binding(&mut scratch[..workspace_len]),
                &mut output,
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("geometry mismatch")
                    || error.contains("disagree with plan")
                    || error.contains("initialized scratch"),
                "{error}"
            );
            assert!(
                output
                    .iter()
                    .all(|value| value.to_bits() == guard.to_bits()),
                "invalid geometry modified caller staging: {error}"
            );
        }
    }

    #[test]
    fn mxfp4_known_block_matches_ocp_e2m1_and_llama_layout() {
        let mut packed = vec![127u8];
        packed.extend((0u8..16).map(|code| code | (code << 4)));
        let view = Owned::u8(&[1, 1, 17], &packed);
        let kernel = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: 32,
            n: 1,
            format: BlockFormat::Mxfp4,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };
        let actual = kernel.dequantize_weight_kn(&view.view()).unwrap();
        let values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mut expected = Vec::with_capacity(32);
        expected.extend(values);
        expected.extend(values.map(|value| -value));
        expected.extend(values);
        expected.extend(values.map(|value| -value));
        assert_eq!(actual, expected);
    }

    #[test]
    fn e8m0_decode_covers_subnormal_extremes_and_nan() {
        assert_eq!((e8m0_half_scale(0) * 2.0).to_bits(), 0x0040_0000);
        assert_eq!((e8m0_half_scale(1) * 2.0).to_bits(), 0x0080_0000);
        assert_eq!(e8m0_half_scale(127), 0.5);
        assert_eq!(e8m0_half_scale(128), 1.0);
        assert_eq!((e8m0_half_scale(254) * 2.0).to_bits(), 0x7f00_0000);
        assert!(e8m0_half_scale(255).is_nan());
    }

    #[test]
    fn simd_nibble_decoders_match_scalar_bit_exact_for_all_exponents_and_scales() {
        // Exhaustively verify MXFP4 across all 256 E8M0 exponents (including 0, 1,
        // 253, 254, and 255 where zero nibbles must decode to +0.0 rather than NaN).
        let mxfp4_simd = BlockFormat::Mxfp4.decoder();
        let mxfp4_scalar = BlockFormat::Mxfp4.scalar_decoder();
        let mut mxfp4_block = [0u8; MXFP4_BLOCK_BYTES];
        for j in 0..16 {
            mxfp4_block[1 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        for exp in 0u8..=255 {
            mxfp4_block[0] = exp;
            let mut got = [0.0f32; MXFP4_QK];
            let mut want = [0.0f32; MXFP4_QK];
            mxfp4_simd(&mxfp4_block, &mut got);
            mxfp4_scalar(&mxfp4_block, &mut want);
            for (lane, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits(),
                    "Mxfp4 exp={exp} lane={lane}: got={g:?} ({:#x}), want={w:?} ({:#x})",
                    g.to_bits(),
                    w.to_bits()
                );
            }
        }

        // Verify IQ4_NL and IQ4_XS across normal, negative, zero, subnormal, Inf, and NaN FP16 scales.
        let fp16_scales: [u16; 8] = [
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // smallest subnormal
            0x3c00, // 1.0
            0xbc00, // -1.0
            0x7bff, // max finite
            0x7c00, // +Inf
            0x7e00, // NaN
        ];
        let iq4_nl_simd = BlockFormat::Iq4Nl.decoder();
        let iq4_nl_scalar = BlockFormat::Iq4Nl.scalar_decoder();
        let mut iq4_nl_block = [0u8; IQ4_NL_BLOCK_BYTES];
        for j in 0..16 {
            iq4_nl_block[2 + j] = (j as u8) | (((j * 5 + 3) as u8 & 0x0f) << 4);
        }
        for scale_bits in fp16_scales {
            iq4_nl_block[..2].copy_from_slice(&scale_bits.to_le_bytes());
            let mut got = [0.0f32; IQ4_NL_QK];
            let mut want = [0.0f32; IQ4_NL_QK];
            iq4_nl_simd(&iq4_nl_block, &mut got);
            iq4_nl_scalar(&iq4_nl_block, &mut want);
            for (lane, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits(),
                    "Iq4Nl scale={scale_bits:#06x} lane={lane}: got={g:?}, want={w:?}"
                );
            }
        }

        let iq4_xs_simd = BlockFormat::Iq4Xs.decoder();
        let iq4_xs_scalar = BlockFormat::Iq4Xs.scalar_decoder();
        let mut iq4_xs_block = [0u8; IQ4_XS_BLOCK_BYTES];
        iq4_xs_block[2..4].copy_from_slice(&0b11_10_01_00_11_10_01_00u16.to_le_bytes());
        iq4_xs_block[4..8].copy_from_slice(&[0x1f, 0x37, 0x82, 0xe4]);
        for (i, byte) in iq4_xs_block[8..].iter_mut().enumerate() {
            *byte = ((i * 37 + 11) & 0xff) as u8;
        }
        for scale_bits in fp16_scales {
            iq4_xs_block[..2].copy_from_slice(&scale_bits.to_le_bytes());
            let mut got = [0.0f32; IQ_SUPER_QK];
            let mut want = [0.0f32; IQ_SUPER_QK];
            iq4_xs_simd(&iq4_xs_block, &mut got);
            iq4_xs_scalar(&iq4_xs_block, &mut want);
            for (lane, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits(),
                    "Iq4Xs scale={scale_bits:#06x} lane={lane}: got={g:?}, want={w:?}"
                );
            }
        }
    }

    #[test]
    fn glm52_k_quant_and_q8_known_blocks_match_ggml_layouts() {
        let mut q2 = vec![0u8; Q2_K_BLOCK_BYTES];
        q2[0] = 0x32;
        q2[80..82].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        q2[82..84].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes());

        let mut q3 = vec![0u8; Q3_K_BLOCK_BYTES];
        q3[108..110].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());

        let mut q5 = vec![0u8; Q5_K_BLOCK_BYTES];
        q5[..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        q5[2..4].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes());
        q5[4] = 2;
        q5[8] = 3;

        let mut q6 = vec![0u8; Q6_K_BLOCK_BYTES];
        q6[192] = 2;
        q6[208..210].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());

        let mut q8 = vec![0u8; Q8_0_BLOCK_BYTES];
        q8[..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        q8[2] = (-4i8) as u8;

        for (format, block, expected) in [
            (BlockFormat::Q2K, q2, -0.75),
            (BlockFormat::Q3K, q3, 64.0),
            (BlockFormat::Q5K, q5, -0.75),
            (BlockFormat::Q6K, q6, -32.0),
            (BlockFormat::Q8_0, q8, -2.0),
        ] {
            let mut output = vec![0.0; format.qk()];
            format.scalar_decoder()(&block, &mut output);
            assert_eq!(output[0], expected, "{format:?}");
        }
    }

    #[test]
    fn mxfp4_batched_matmul_with_partial_block_and_bias_matches_reference() {
        let (m, k, n): (usize, usize, usize) = (2, 45, 2);
        let blocks = k.div_ceil(32);
        let mut packed = vec![0u8; n * blocks * MXFP4_BLOCK_BYTES];
        let mut weight_nk = vec![0.0f32; n * k];
        for output in 0..n {
            for block in 0..blocks {
                let start = (output * blocks + block) * MXFP4_BLOCK_BYTES;
                packed[start] = 127 + output as u8;
                for j in 0..16 {
                    let low = ((j + block + output) % 16) as u8;
                    let high = ((15 + output - (j % 2)) % 16) as u8;
                    packed[start + 1 + j] = low | (high << 4);
                }
                let mut decoded = [0.0; 32];
                decode_mxfp4_block(&packed[start..start + MXFP4_BLOCK_BYTES], &mut decoded);
                for offset in 0..(k - block * 32).min(32) {
                    weight_nk[output * k + block * 32 + offset] = decoded[offset];
                }
            }
        }
        let activations: Vec<f32> = (0..m * k)
            .map(|index| ((index * 7 % 19) as f32 - 9.0) / 8.0)
            .collect();
        let bias = [0.25, -0.5];
        let mut expected = vec![0.0; m * n];
        for row in 0..m {
            for output in 0..n {
                expected[row * n + output] = bias[output]
                    + (0..k)
                        .map(|inner| activations[row * k + inner] * weight_nk[output * k + inner])
                        .sum::<f32>();
            }
        }

        let (graph, node) = model_node("mxfp4", &[m, k], &[n, blocks, 17], &[m, n], k, n, true);
        let kernel = kernel(&graph, node);
        let a = Owned::f32(&[m, k], &activations);
        let b = Owned::u8(&[n, blocks, 17], &packed);
        let bias = Owned::f32(&[n], &bias);
        let mut y = Owned::zeros_f32(&[m, n]);
        kernel
            .execute_prepared(&[a.view(), b.view(), bias.view()], &mut [y.view_mut()])
            .unwrap();
        for (actual, expected) in y.to_f32().iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-5, "{actual} != {expected}");
        }
    }

    #[test]
    fn block_quantized_matmul_manifest_counter_proves_dense_f32_dequant_dispatch() {
        let before =
            BLOCK_QUANTIZED_MATMUL_DENSE_F32_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
        let (graph, node) = model_node("mxfp4", &[1, 32], &[1, 1, 17], &[1, 1], 32, 1, false);
        let kernel = kernel(&graph, node);
        let mut packed = vec![127u8];
        packed.extend([0u8; 16]);
        let a = Owned::f32(&[1, 32], &[1.0; 32]);
        let b = Owned::u8(&[1, 1, 17], &packed);
        let mut y = Owned::zeros_f32(&[1, 1]);

        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
            .unwrap();

        let after =
            BLOCK_QUANTIZED_MATMUL_DENSE_F32_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            after > before,
            "dispatch manifest counter must prove BlockQuantizedMatMul ran the dense-f32 dequant path"
        );
        assert_eq!(y.to_f32(), vec![0.0]);
    }

    #[test]
    fn mxfp4_bfloat16_decode_and_prefill_match_widened_reference() {
        let (k, n) = (32, 2);
        let mut packed = vec![0u8; n * MXFP4_BLOCK_BYTES];
        for output in 0..n {
            let start = output * MXFP4_BLOCK_BYTES;
            packed[start] = 127 + output as u8;
            for index in 0..16 {
                let low = ((index + output) % 16) as u8;
                let high = ((15 + output - index % 2) % 16) as u8;
                packed[start + 1 + index] = low | (high << 4);
            }
        }
        let packed_weight = Owned::u8(&[n, 1, MXFP4_BLOCK_BYTES], &packed);
        let kernel = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k,
            n,
            format: BlockFormat::Mxfp4,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };
        let weight = kernel.dequantize_weight_kn(&packed_weight.view()).unwrap();

        for rows in [1, 4] {
            let activation_values: Vec<f32> = (0..rows * k)
                .map(|index| ((index * 13 % 31) as f32 - 15.0) * 0.0625)
                .collect();
            let activation = Owned::bf16(&[rows, k], &activation_values);
            let bias = Owned::bf16(&[n], &[0.375, -0.625]);
            let mut output = Owned::zeros(DataType::BFloat16, &[rows, n]);
            kernel
                .execute_prepared(
                    &[activation.view(), packed_weight.view(), bias.view()],
                    &mut [output.view_mut()],
                )
                .unwrap();

            let widened_activation = activation.to_bf16_as_f32();
            let widened_bias = bias.to_bf16_as_f32();
            let mut expected = vec![0.0; rows * n];
            for row in 0..rows {
                for column in 0..n {
                    expected[row * n + column] = widened_bias[column]
                        + (0..k)
                            .map(|inner| {
                                widened_activation[row * k + inner] * weight[inner * n + column]
                            })
                            .sum::<f32>();
                }
            }
            for (index, (actual, expected)) in output
                .to_bf16_as_f32()
                .into_iter()
                .zip(expected)
                .enumerate()
            {
                let tolerance = 5e-3 + 1e-2 * expected.abs();
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "rows {rows}, element {index}: {actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn iq4_nl_uses_llama_codebook_and_fp16_scale() {
        let mut packed = half::f16::from_f32(0.5).to_le_bytes().to_vec();
        packed.extend((0u8..16).map(|code| code | ((15 - code) << 4)));
        let view = Owned::u8(&[1, 1, IQ4_NL_BLOCK_BYTES], &packed);
        let decoder = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: 32,
            n: 1,
            format: BlockFormat::Iq4Nl,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };
        let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
        let expected: Vec<f32> = IQ4_NL_CODEBOOK
            .iter()
            .chain(IQ4_NL_CODEBOOK.iter().rev())
            .map(|value| *value as f32 * 0.5)
            .collect();
        assert_eq!(actual, expected);

        let activation: Vec<f32> = (1..=32).map(|value| value as f32 / 16.0).collect();
        let reference = activation
            .iter()
            .zip(&expected)
            .map(|(a, b)| a * b)
            .sum::<f32>();
        let (graph, node) = model_node("iq4_nl", &[1, 32], &[1, 1, 18], &[1, 1], 32, 1, false);
        let kernel = kernel(&graph, node);
        let a = Owned::f32(&[1, 32], &activation);
        let b = Owned::u8(&[1, 1, 18], &packed);
        let mut y = Owned::zeros_f32(&[1, 1]);
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
            .unwrap();
        assert!((y.to_f32()[0] - reference).abs() <= 1e-5);
    }

    #[test]
    fn iq4_xs_decodes_six_bit_subscales_and_iq4_nl_values() {
        let mut packed = half::f16::from_f32(0.5).to_le_bytes().to_vec();
        packed.extend(0xaaaau16.to_le_bytes());
        packed.extend([0x55; 4]);
        packed.extend([0x98; 128]);
        let view = Owned::u8(&[1, 1, IQ4_XS_BLOCK_BYTES], &packed);
        let decoder = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: IQ_SUPER_QK,
            n: 1,
            format: BlockFormat::Iq4Xs,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };
        let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
        let mut expected = Vec::with_capacity(IQ_SUPER_QK);
        for _ in 0..8 {
            expected.extend([2.5; 16]);
            expected.extend([32.5; 16]);
        }
        // First sub-block: ls = 0b10_0101 = 37, dl = 0.5*(37-32) = 2.5.
        // Byte 0x98 therefore gives 2.5*codebook[8] = 2.5 at y[0] and
        // 2.5*codebook[9] = 32.5 at y[16].
        assert_eq!(actual, expected);
    }

    #[test]
    fn iq3_s_decodes_grid_high_bits_signs_and_odd_subscales() {
        let mut packed = vec![0u8; IQ3_S_BLOCK_BYTES];
        packed[..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        packed[66] = 0x01;
        packed[74] = 0x81;
        packed[106..110].fill(0x10);
        let view = Owned::u8(&[1, 1, IQ3_S_BLOCK_BYTES], &packed);
        let decoder = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: IQ_SUPER_QK,
            n: 1,
            format: BlockFormat::Iq3S,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };
        let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
        let mut expected = vec![0.0; IQ_SUPER_QK];
        for group64 in 0..4 {
            expected[group64 * 64..group64 * 64 + 32].fill(0.5);
            expected[group64 * 64 + 32..group64 * 64 + 64].fill(1.5);
        }
        expected[0..4].copy_from_slice(&[-3.5, 2.5, 4.5, 2.5]);
        expected[7] = -0.5;
        // qh bit zero raises the first index to 256, whose grid is {7,5,9,5};
        // the paired zero index is {1,1,1,1}. Scale byte 0x10 gives db1=0.5
        // and db2=1.5. signs[0]=0x81 negates weights zero and seven.
        assert_eq!(actual, expected);
    }

    #[test]
    fn iq3_xxs_decodes_two_grids_packed_signs_and_scale() {
        let mut packed = vec![0u8; IQ3_XXS_BLOCK_BYTES];
        packed[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
        let metadata = 2u32 << 28 | 3u32 << 21 | 2u32 << 14 | 1u32 << 7;
        for group32 in 0..8 {
            packed[2 + group32 * 8..2 + group32 * 8 + 8]
                .copy_from_slice(&[0, 255, 1, 254, 2, 253, 3, 252]);
            packed[66 + group32 * 4..66 + group32 * 4 + 4].copy_from_slice(&metadata.to_le_bytes());
        }
        let view = Owned::u8(&[1, 1, IQ3_XXS_BLOCK_BYTES], &packed);
        let decoder = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: IQ_SUPER_QK,
            n: 1,
            format: BlockFormat::Iq3Xxs,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };
        let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
        let group = [
            10.0, 10.0, 10.0, 10.0, 10.0, 70.0, 130.0, 155.0, -50.0, 10.0, 10.0, 10.0, 90.0, 50.0,
            110.0, -155.0, 90.0, -10.0, 10.0, 10.0, 50.0, 10.0, 110.0, -155.0, -30.0, -30.0, 10.0,
            10.0, 10.0, 10.0, 110.0, 155.0,
        ];
        let expected: Vec<f32> = group.into_iter().cycle().take(IQ_SUPER_QK).collect();
        // scale4=2 gives db=2*(0.5+2)*0.5=2.5. The first pair uses
        // grids 0={4,4,4,4} and 255={4,28,52,62}; sign index zero is positive.
        // Sign indices 1,2,3 then apply masks 0x81, 0x82, and 0x03.
        assert_eq!(actual, expected);
    }

    #[test]
    fn iq2_s_decodes_ten_bit_grids_explicit_signs_and_nibble_scales() {
        let mut packed = vec![0u8; IQ2_S_BLOCK_BYTES];
        packed[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
        for group32 in 0..8 {
            packed[2 + group32 * 4..2 + group32 * 4 + 4].copy_from_slice(&[0, 0, 0, 255]);
            packed[34 + group32 * 4..34 + group32 * 4 + 4]
                .copy_from_slice(&[0x00, 0x81, 0x82, 0x03]);
            packed[66 + group32] = 0xe4;
            packed[74 + group32] = 0x21;
        }
        let view = Owned::u8(&[1, 1, IQ2_S_BLOCK_BYTES], &packed);
        let decoder = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: IQ_SUPER_QK,
            n: 1,
            format: BlockFormat::Iq2S,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };
        let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
        let group = [
            6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, -18.75, 18.75, 18.75, 18.75, 18.75, 6.0, 18.75,
            -6.0, 31.25, -31.25, 53.75, 10.0, 31.25, 10.0, 10.0, -31.25, -53.75, -53.75, 53.75,
            53.75, 53.75, 53.75, 53.75, 53.75,
        ];
        let expected: Vec<f32> = group.into_iter().cycle().take(IQ_SUPER_QK).collect();
        // qh=0xe4 combines low indices {0,0,0,255} into {0,256,512,1023}.
        // Scale byte 0x21 gives db={0.75,1.25}; signs are explicit per vector.
        assert_eq!(actual, expected);
    }

    #[test]
    fn iq2_xs_decodes_nine_bit_grids_sign_table_and_nibble_scales() {
        let mut packed = vec![0u8; IQ2_XS_BLOCK_BYTES];
        packed[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
        let grids = [0u16, 511, 1, 510];
        for group32 in 0..8 {
            for (vector, grid) in grids.into_iter().enumerate() {
                let quant = grid | ((vector as u16) << 9);
                let base = 2 + group32 * 8 + vector * 2;
                packed[base..base + 2].copy_from_slice(&quant.to_le_bytes());
            }
            packed[66 + group32] = 0x21;
        }
        let view = Owned::u8(&[1, 1, IQ2_XS_BLOCK_BYTES], &packed);
        let decoder = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: IQ_SUPER_QK,
            n: 1,
            format: BlockFormat::Iq2Xs,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };
        let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
        let group = [
            6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, -32.25, 32.25, 32.25, 32.25, 32.25, 32.25,
            32.25, -32.25, 53.75, -10.0, 10.0, 10.0, 10.0, 10.0, 10.0, -10.0, -31.25, -10.0, 31.25,
            53.75, 53.75, 53.75, 53.75, 53.75,
        ];
        let expected: Vec<f32> = group.into_iter().cycle().take(IQ_SUPER_QK).collect();
        // Scale byte 0x21 gives db={0.75,1.25}. Grid 511 is all 43s,
        // while grid 510 is {25,8,25,43,43,43,43,43}; sign indices 0..3
        // select masks 0x00, 0x81, 0x82, and 0x03.
        assert_eq!(actual, expected);
    }

    #[test]
    fn iq2_xxs_decodes_packed_grid_sign_and_scale_metadata() {
        let mut packed = vec![0u8; IQ2_XXS_BLOCK_BYTES];
        packed[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
        let metadata = 2u32 << 28 | 3u32 << 21 | 2u32 << 14 | 1u32 << 7;
        for group32 in 0..8 {
            let base = 2 + group32 * 8;
            packed[base..base + 4].copy_from_slice(&[0, 1, 254, 255]);
            packed[base + 4..base + 8].copy_from_slice(&metadata.to_le_bytes());
        }
        let view = Owned::u8(&[1, 1, IQ2_XXS_BLOCK_BYTES], &packed);
        let decoder = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: IQ_SUPER_QK,
            n: 1,
            format: BlockFormat::Iq2Xxs,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };
        let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
        let sign_masks = [0u8, 129, 130, 3];
        let grids = [
            [8, 8, 8, 8, 8, 8, 8, 8],
            [43, 8, 8, 8, 8, 8, 8, 8],
            [8, 8, 25, 25, 8, 43, 43, 43],
            [8, 25, 8, 8, 25, 43, 43, 43],
        ];
        let mut expected = Vec::with_capacity(IQ_SUPER_QK);
        for _ in 0..8 {
            for (sign_mask, grid) in sign_masks.into_iter().zip(grids) {
                for (j, magnitude) in grid.into_iter().enumerate() {
                    let value = magnitude as f32 * 1.25;
                    expected.push(if sign_mask & (1 << j) != 0 {
                        -value
                    } else {
                        value
                    });
                }
            }
        }
        // scale4=2 gives db=2*(0.5+2)*0.25=1.25. Grid indices 0,1,254,255
        // begin {8,...}, {43,8,...}, {8,8,25,...}, and {8,25,8,...}.
        // Sign indices 0,1,2,3 map to 0x00,0x81,0x82,0x03.
        assert_eq!(actual, expected);
    }

    #[test]
    fn iq1_s_decodes_eleven_bit_grids_odd_scale_and_delta() {
        let mut packed = vec![0u8; IQ1_S_BLOCK_BYTES];
        packed[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
        packed[4] = 0xff;
        packed[34..36].copy_from_slice(&0xa1c0u16.to_le_bytes());
        let view = Owned::u8(&[1, 1, IQ1_S_BLOCK_BYTES], &packed);
        let decoder = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: IQ_SUPER_QK,
            n: 1,
            format: BlockFormat::Iq1S,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };
        let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
        let mut expected = vec![-1.75; IQ_SUPER_QK];
        expected[..32].fill(-11.25);
        expected[16..24].fill(8.75);
        // qh=0xa1c0 gives odd scale 5, negative delta, and index 2047
        // for vector two. With d=2, grid 0=-1 and grid 2047=+1:
        // 10*(-1-0.125)=-11.25 and 10*(1-0.125)=8.75.
        assert_eq!(actual, expected);
    }

    #[test]
    fn iq1_m_decodes_bitsliced_fp16_two_odd_scales_and_vector_deltas() {
        let mut packed = vec![0u8; IQ1_M_BLOCK_BYTES];
        packed[1] = 0xff;
        packed[2] = 0xff;
        packed[32] = 0xf0;
        packed[33] = 0x8f;
        packed[48..56].copy_from_slice(&[0x1a, 0, 0, 0, 0, 0, 0, 0x40]);
        let view = Owned::u8(&[1, 1, IQ1_M_BLOCK_BYTES], &packed);
        let decoder = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: IQ_SUPER_QK,
            n: 1,
            format: BlockFormat::Iq1M,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };
        let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
        let mut expected = vec![-1.75; IQ_SUPER_QK];
        expected[..8].fill(-8.75);
        expected[8..16].fill(8.75);
        expected[16..24].fill(12.25);
        expected[24..32].fill(-15.75);
        // Scale high nibbles reconstruct fp16 0x4000 (2.0). sc[0]=0x001a
        // gives odd multipliers 5 and 7. qh selects grids 0,2047,2047,0
        // with deltas +,-,-,-, producing -8.75,8.75,12.25,-15.75.
        assert_eq!(actual, expected);
    }

    #[test]
    fn vendored_iq_grid_fingerprints_match_llama_cpp() {
        fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
            bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
            })
        }

        assert_eq!(fnv1a(IQ2XS_SIGNS), 0xf19b_a8f8_c329_2ba5);
        assert_eq!(
            fnv1a(IQ2XXS_GRID.into_iter().flat_map(u64::to_le_bytes)),
            0xbb4e_e025_b5ac_6e8e
        );
        assert_eq!(
            fnv1a(IQ3S_GRID.into_iter().flat_map(u32::to_le_bytes)),
            0xfa37_020c_25b4_4829
        );
        assert_eq!(
            fnv1a(IQ2XS_GRID.into_iter().flat_map(u64::to_le_bytes)),
            0xc9b1_ee61_e799_09bd
        );
        assert_eq!(
            fnv1a(IQ2S_GRID.into_iter().flat_map(u64::to_le_bytes)),
            0x123e_dd38_a3b6_2b90
        );
        assert_eq!(
            fnv1a(IQ3XXS_GRID.into_iter().flat_map(u32::to_le_bytes)),
            0xdfa5_dc83_d6a1_55d5
        );
        assert_eq!(
            fnv1a(IQ1S_GRID.into_iter().flat_map(u64::to_le_bytes)),
            0x6703_ed86_3501_ae2e
        );
    }

    #[test]
    fn selected_decoders_are_bit_exact_with_scalar_reference() {
        for format in [
            BlockFormat::Mxfp4,
            BlockFormat::Iq4Nl,
            BlockFormat::Iq4Xs,
            BlockFormat::Iq3S,
            BlockFormat::Iq3Xxs,
            BlockFormat::Iq2S,
            BlockFormat::Iq2Xs,
            BlockFormat::Iq2Xxs,
            BlockFormat::Iq1S,
            BlockFormat::Iq1M,
        ] {
            let mut block = vec![0u8; format.block_bytes()];
            for (index, byte) in block.iter_mut().enumerate() {
                *byte = index.wrapping_mul(73).wrapping_add(19) as u8;
            }
            match format {
                BlockFormat::Mxfp4 => block[0] = 128,
                BlockFormat::Iq1M => block[48..56].fill(0),
                _ => block[..2].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes()),
            }

            let mut scalar = [0.0f32; IQ_SUPER_QK];
            let mut selected = [0.0f32; IQ_SUPER_QK];
            format.scalar_decoder()(&block, &mut scalar[..format.qk()]);
            format.decoder()(&block, &mut selected[..format.qk()]);
            assert_eq!(
                scalar[..format.qk()]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                selected[..format.qk()]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "{format:?} selected decoder changed f32 bits"
            );
        }
    }

    #[test]
    fn new_iq_formats_register_with_upstream_block_sizes() {
        for (format, block_bytes) in [
            ("iq2_xs", IQ2_XS_BLOCK_BYTES),
            ("iq2_s", IQ2_S_BLOCK_BYTES),
            ("iq3_xxs", IQ3_XXS_BLOCK_BYTES),
            ("iq1_s", IQ1_S_BLOCK_BYTES),
            ("iq1_m", IQ1_M_BLOCK_BYTES),
        ] {
            let (graph, node) = model_node(
                format,
                &[1, IQ_SUPER_QK],
                &[1, 1, block_bytes],
                &[1, 1],
                IQ_SUPER_QK,
                1,
                false,
            );
            let model = Model::new(&graph);
            CpuExecutionProvider::new()
                .unwrap()
                .get_kernel(model.graph.node(node), &[], 1)
                .expect("implemented IQ format must create a CPU kernel");
        }
    }

    fn packed_smoke_matrix(format: BlockFormat, n: usize) -> (usize, Vec<u8>) {
        let k = format.qk();
        let block_bytes = format.block_bytes();
        let mut packed = vec![0u8; n * block_bytes];
        for output in 0..n {
            let block = &mut packed[output * block_bytes..][..block_bytes];
            match format {
                BlockFormat::Mxfp4 => {
                    block[0] = 127;
                    for (index, byte) in block[1..].iter_mut().enumerate() {
                        *byte = ((index as u8) & 0x0f) | (((15 - index as u8) & 0x0f) << 4);
                    }
                }
                BlockFormat::Iq1M => {}
                _ => block[..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes()),
            }
        }
        (k, packed)
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_multi_column_strips_match_single_columns_with_strided_output() {
        let format = BlockFormat::Onnx(nxrt_ir::dequantize_packed::Format::Q4_0);
        let bias: Vec<_> = (0..11).map(|i| i as f32 / 13.0).collect();
        for (rows, k) in [(8, 1024), (65, 93), (379, 896)] {
            let packed = packed_for_format(format, 1, 11, k);
            let input: Vec<_> = (0..rows * k)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0)
                .collect();
            for offsets in [None, Some(bias.as_slice())] {
                let meta = PackedProjectionRows::new(format, &packed, &input, rows, k, 11, offsets)
                    .unwrap();
                let project = |step: usize| {
                    let mut dst = vec![f32::NAN; rows * 13];
                    for col in (0..7).step_by(step) {
                        // SAFETY: the strip starts at 3 and ends before 10
                        // in each exclusively owned row of 13 elements.
                        unsafe {
                            project_col_strip_serial(
                                format,
                                meta,
                                &input,
                                rows,
                                false,
                                &mut [],
                                offsets,
                                2 + col,
                                step,
                                13,
                                3 + col,
                                dst.as_mut_ptr(),
                            )
                        }
                        .unwrap();
                    }
                    dst.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                };
                assert_eq!(project(7), project(1));
            }
        }
    }

    #[test]
    fn packed_rows_preserve_exact_values_and_bounds_across_full_and_partial_blocks() {
        for format in [
            BlockFormat::Onnx(nxrt_ir::dequantize_packed::Format::Q4K),
            BlockFormat::Q6K,
            BlockFormat::Q8_0,
            BlockFormat::Mxfp4,
            BlockFormat::Iq4Xs,
        ] {
            let width = format.qk();
            for k in [width, 2 * width, 2 * width - 3] {
                let packed = packed_for_format(format, 1, 2, k);
                let input = vec![0.25; k];
                let rows =
                    PackedProjectionRows::new(format, &packed, &input, 1, k, 2, None).unwrap();
                let mut decode = rows.decoder();
                for feature in 0..2 {
                    let mut expected = Vec::new();
                    for bytes in packed[feature * rows.stride..(feature + 1) * rows.stride]
                        .chunks_exact(format.block_bytes())
                    {
                        let mut block = vec![0.0; width];
                        (format.decoder())(bytes, &mut block);
                        expected.extend(block);
                    }
                    expected.truncate(k);
                    let mut guarded = vec![-123.0; k + 2];
                    decode(feature, &mut guarded[1..k + 1]).unwrap();
                    assert_eq!(guarded[0], -123.0);
                    assert_eq!(guarded[k + 1], -123.0);
                    assert_eq!(
                        guarded[1..k + 1]
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        "{format:?}, k={k}, feature={feature}"
                    );
                }
            }
        }
    }

    #[test]
    fn streamed_rows_match_dense_projection_oracle_for_all_formats_and_tails() {
        for format in [
            BlockFormat::Mxfp4,
            BlockFormat::Iq4Nl,
            BlockFormat::Iq4Xs,
            BlockFormat::Iq3S,
            BlockFormat::Iq3Xxs,
            BlockFormat::Iq2S,
            BlockFormat::Iq2Xs,
            BlockFormat::Iq2Xxs,
            BlockFormat::Iq1S,
            BlockFormat::Iq1M,
            BlockFormat::Q2K,
            BlockFormat::Q3K,
            BlockFormat::Q5K,
            BlockFormat::Q6K,
            BlockFormat::Q8_0,
        ] {
            let n = 5;
            let (width, packed) = packed_smoke_matrix(format, n);
            for k in [width, width - 3] {
                let dense_kn = dequantize_weight_kn(format, k, n, &packed).unwrap();
                for rows in [0, 1, 7] {
                    let input = (0..rows * k)
                        .map(|index| ((index * 7 % 29) as f32 - 14.) / 16.)
                        .collect::<Vec<_>>();
                    let bias = (0..n).map(|i| i as f32 / 8.).collect::<Vec<_>>();
                    let actual =
                        linear_packed_grouped(format, &packed, &input, rows, k, n, Some(&bias))
                            .unwrap();
                    for row in 0..rows {
                        for column in 0..n {
                            let expected = (0..k)
                                .map(|i| {
                                    input[row * k + i] as f64 * dense_kn[i * n + column] as f64
                                })
                                .sum::<f64>()
                                + bias[column] as f64;
                            let delta = (actual[row * n + column] as f64 - expected).abs();
                            assert!(
                                delta <= 1e-5 + 1e-4 * expected.abs(),
                                "{format:?} rows={rows} k={k}, [{row},{column}]: {} vs {expected}",
                                actual[row * n + column]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn streamed_workspace_is_required_and_warm_loans_make_no_issuer_calls() {
        use crate::kernels::testutil::RecordingGovernor;
        use nxrt_ep_api::{DevicePtrMut, ExecutionProvider};
        use nxrt_memory_governor::{HolderId, HostWorkspacePool, ProcessMemoryManager};
        for (arithmetic, format, budget) in [
            (ActivationArithmetic::Float32, BlockFormat::Mxfp4, 0),
            (ActivationArithmetic::Float32, BlockFormat::Q8_0, 1 << 20),
            (ActivationArithmetic::Q8_0, BlockFormat::Q8_0, 0),
            (ActivationArithmetic::Q8_0, BlockFormat::Q8_0, 1 << 20),
            (
                ActivationArithmetic::Q8_0,
                BlockFormat::Onnx(nxrt_ir::dequantize_packed::Format::Q4_0),
                1 << 20,
            ),
        ] {
            let block_bytes = format.block_bytes();
            let (m, k, n) = (3, 35, 13);
            let packed = packed_for_format(format, 1, n, k);
            let activations: Vec<f32> = (0..m * k).map(|i| (i % 19) as f32 / 16.).collect();
            let a = Owned::f32(&[m, k], &activations);
            let b = Owned::u8(&[n, k.div_ceil(32), block_bytes], &packed);
            let mut y = Owned::zeros_f32(&[m, n]);
            let books = RecordingGovernor::new_host(1 << 20);
            let memory = books.weight_memory(HolderId::new(13));
            let manager = ProcessMemoryManager::new().unwrap();
            let pool = HostWorkspacePool::governed(&manager, Arc::new(books.clone())).unwrap();
            let resources = crate::CpuMemoryResources::new(memory.clone(), Default::default())
                .unwrap()
                .with_workspace_pool(pool.clone())
                .unwrap();
            let cpu = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
            let kernel = BlockQuantizedMatMulKernel {
                backend: crate::backend::CpuBackend::from_env().unwrap(),
                arithmetic,
                k,
                n,
                format,
                packed_b_constant: true,
                prepared_projection: std::cell::RefCell::new(None),
                node_state: BlockNodeState::new(WeightCache::new(memory, budget)),
            };
            let views = [a.view(), b.view()];
            let metadata = views
                .iter()
                .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                .collect::<Vec<_>>();
            assert!(matches!(
                kernel.workspace_requirement(&metadata, &[]).unwrap(),
                nxrt_ep_api::WorkspacePreparation::Deferred
            ));
            let requirement = kernel
                .workspace_requirement_for_execution(&views, &[y.view_mut()], &metadata, &[], None)
                .unwrap()
                .initial_requirement()
                .unwrap();
            assert!(requirement.capacity.minimum() > 0);
            let error = kernel
                .execute(&[a.view(), b.view()], &mut [y.view_mut()])
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("BlockQuantizedMatMul execution workspace binding"),
                "{error}"
            );
            let mut expected = vec![0.; m * n];
            let plan = PackedProjectionPlan::for_current_pool(arithmetic);
            let mut reference_storage = vec![0.; plan.layout(m, k, n).unwrap().bytes() / 4];
            plan.project(
                format,
                &packed,
                &activations,
                m,
                k,
                n,
                None,
                &mut ProjectionScratch::test_binding(&mut reference_storage),
                &mut expected,
            )
            .unwrap();
            let mut warm_counts = None;
            for iteration in 0..65 {
                let mut loan = cpu
                    .allocate_workspace(
                        nxrt_ep_api::CapacityRange::exact(
                            (requirement.capacity.minimum() as usize) as u64,
                        ),
                        requirement.alignment,
                        requirement.role(),
                    )
                    .unwrap();
                let view = WorkspaceView::new(DevicePtrMut(loan.as_mut_ptr()), loan.len());
                kernel
                    .workspace_requirement_for_execution(
                        &views,
                        &[y.view_mut()],
                        &metadata,
                        &[],
                        None,
                    )
                    .unwrap()
                    .initial_requirement()
                    .unwrap();
                kernel
                    .execute_admitted_with_workspace(
                        &[a.view(), b.view()],
                        &mut [y.view_mut()],
                        Some(view),
                    )
                    .unwrap();
                cpu.deallocate_workspace(loan).unwrap();
                let counts = (books.claims(), books.releases());
                if iteration == 0 {
                    warm_counts = Some(counts);
                }
                assert_eq!(
                    Some(counts),
                    warm_counts,
                    "warm checkout/compute/return must not call the issuer, including zero-byte calls"
                );
                assert_eq!(y.to_f32(), expected);
            }
            if arithmetic == ActivationArithmetic::Float32 && budget != 0 {
                assert_eq!(
                    kernel.node_state.cache.stats().0,
                    1,
                    "dense route must retain its admitted weight"
                );
                assert!(
                    kernel.node_state.cache.activity().1 > 0,
                    "dense positive control must exercise expansion"
                );
            } else {
                assert_eq!(kernel.node_state.cache.activity(), (0, 0));
            }
            drop(cpu);
            pool.trim_idle(u64::MAX).unwrap();
            assert!(
                books.releases() > warm_counts.unwrap().1,
                "actual physical trim must return funding"
            );
        }
    }

    #[test]
    fn streamed_rows_reject_invalid_extents_before_computation() {
        let (_, packed) = packed_smoke_matrix(BlockFormat::Mxfp4, 1);
        for (bytes, input, bias) in [
            (&packed[..16], vec![0.; 32], None),
            (&packed[..], vec![0.; 31], None),
            (&packed[..], vec![0.; 32], Some(vec![0.; 2])),
        ] {
            let error =
                linear_packed_grouped(BlockFormat::Mxfp4, bytes, &input, 1, 32, 1, bias.as_deref())
                    .unwrap_err()
                    .to_string();
            assert!(error.contains("geometry mismatch"), "{error}");
        }
        assert!(
            linear_packed_grouped(BlockFormat::Mxfp4, &[], &[], usize::MAX, 1, 2, None).is_err()
        );
    }

    #[test]
    fn dense_layouts_fill_the_given_target_and_match_for_all_formats_with_tails() {
        for name in [
            "mxfp4", "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs", "iq2_s", "iq2_xs", "iq2_xxs", "iq1_s",
            "iq1_m", "q2_k", "q3_k", "q5_k", "q6_k", "q8_0",
        ] {
            let format = BlockFormat::parse(name).unwrap();
            let (k, n) = (2 * format.qk() - 3, 3);
            let packed = packed_for_format(format, 1, n, k);
            let kn = dequantize_weight_kn(format, k, n, &packed).unwrap();
            let mut nk = vec![f32::NAN; k * n];
            decode_dense_weight_into(format, k, n, &packed, &mut nk, DenseWeightLayout::Nk)
                .unwrap();
            for input in 0..k {
                for output in 0..n {
                    assert_eq!(
                        nk[output * k + input].to_bits(),
                        kn[input * n + output].to_bits(),
                        "{name}, K index {input}, N index {output}"
                    );
                }
            }
        }
    }

    #[test]
    fn dense_layout_decoder_rejects_bad_geometry_payload_and_target_without_panicking() {
        let packed = packed_for_format(BlockFormat::Mxfp4, 1, 2, 32);
        for layout in [DenseWeightLayout::Kn, DenseWeightLayout::Nk] {
            assert!(
                decode_dense_weight_into(BlockFormat::Mxfp4, 0, 2, &[], &mut [], layout).is_err()
            );
            assert!(
                decode_dense_weight_into(BlockFormat::Mxfp4, 32, 0, &[], &mut [], layout).is_err()
            );
            let mut target = vec![0.; 64];
            let failure = decode_dense_weight_into(
                BlockFormat::Mxfp4,
                32,
                2,
                &packed[..packed.len() - 1],
                &mut target,
                layout,
            )
            .unwrap_err()
            .to_string();
            assert!(failure.contains("exactly"), "{failure}");
            let failure = decode_dense_weight_into(
                BlockFormat::Mxfp4,
                32,
                2,
                &packed,
                &mut target[..63],
                layout,
            )
            .unwrap_err()
            .to_string();
            assert!(failure.contains("64 f32 output"), "{failure}");
        }
    }

    #[test]
    fn governed_projection_refusal_matches_streaming_for_all_formats_storage_and_layouts() {
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
        for name in [
            "mxfp4", "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs", "iq2_s", "iq2_xs", "iq2_xxs", "iq1_s",
            "iq1_m", "q2_k", "q3_k", "q5_k", "q6_k", "q8_0",
        ] {
            let format = BlockFormat::parse(name).unwrap();
            let (k, n) = (2 * format.qk() - 3, 3);
            let shape = [n, 2, format.block_bytes()];
            let bytes = k * n * 4;
            for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
                let values: Vec<_> = (0..2 * k).map(|index| (index % 13) as f32 / 128.).collect();
                let input = match dtype {
                    DataType::Float32 => Owned::f32(&[2, k], &values),
                    DataType::Float16 => Owned::f16(&[2, k], &values),
                    DataType::BFloat16 => Owned::bf16(&[2, k], &values),
                    _ => unreachable!(),
                };
                let biases = [0.125, -0.25, 0.5];
                let bias = match dtype {
                    DataType::Float32 => Owned::f32(&[n], &biases),
                    DataType::Float16 => Owned::f16(&[n], &biases),
                    DataType::BFloat16 => Owned::bf16(&[n], &biases),
                    _ => unreachable!(),
                };
                for constant in [false, true] {
                    for strided in [false, true] {
                        for budget in [0, bytes - 1] {
                            let governor =
                                LedgerGovernor::new(LeaseLedger::new(0, budget as u64, 0));
                            let memory =
                                crate::DerivedWeightMemory::governed(&governor, HolderId::new(13))
                                    .unwrap();
                            let actual = BlockQuantizedMatMulKernel {
                                backend: crate::backend::CpuBackend::from_env().unwrap(),
                                arithmetic: ActivationArithmetic::Float32,
                                k,
                                n,
                                format,
                                packed_b_constant: constant,
                                prepared_projection: std::cell::RefCell::new(None),
                                node_state: BlockNodeState::new(
                                    WeightCache::with_limit_and_memory(bytes, memory),
                                ),
                            };
                            let streamed = BlockQuantizedMatMulKernel {
                                backend: crate::backend::CpuBackend::from_env().unwrap(),
                                arithmetic: ActivationArithmetic::Float32,
                                k,
                                n,
                                format,
                                packed_b_constant: constant,
                                prepared_projection: std::cell::RefCell::new(None),
                                node_state: BlockNodeState::new(WeightCache::with_limit(0)),
                            };
                            let mut packed = packed_for_format(format, 1, n, k);
                            let mut padded: Vec<_> =
                                packed.iter().flat_map(|&byte| [byte, 0xa5]).collect();
                            let strides: Vec<_> = nxrt_ir::compute_contiguous_strides(&shape)
                                .expect("fixture shape has representable contiguous strides")
                                .into_iter()
                                .map(|stride| stride * if strided { 2 } else { 1 })
                                .collect();
                            for pass in 0..2 {
                                if !constant && pass == 1 {
                                    let last = packed.len() - 1;
                                    packed[last] ^= 1;
                                    padded[2 * last] = packed[last];
                                }
                                let source = if strided { &padded } else { &packed };
                                let weights = TensorView::new(
                                    nxrt_ep_api::DevicePtr(source.as_ptr().cast()),
                                    DataType::Uint8,
                                    &shape,
                                    &strides,
                                    nxrt_ir::DeviceId::cpu(),
                                );
                                let inputs = [input.view(), weights, bias.view()];
                                let mut expected = Owned::zeros(dtype, &[2, n]);
                                let mut output = Owned::zeros(dtype, &[2, n]);
                                streamed
                                    .execute_prepared(&inputs, &mut [expected.view_mut()])
                                    .unwrap();
                                actual
                                    .execute_prepared(&inputs, &mut [output.view_mut()])
                                    .unwrap();
                                assert_eq!(
                                    output.bytes, expected.bytes,
                                    "{name}/{dtype:?}, constant={constant}, strided={strided}, budget={budget}, pass={pass}"
                                );
                                assert!(
                                    compute_values(&output, dtype)
                                        .iter()
                                        .all(|value| value.is_finite())
                                );
                                assert_eq!(
                                    actual.node_state.cache.activity(),
                                    (0, 0),
                                    "refused projection must not decode any dense weight"
                                );
                                assert_eq!(governor.used(Tier::Host), 0);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn provider_factories_share_derived_grants_with_host_kv_and_recover_after_release() {
        use nxrt_memory_api::{MemoryRole, Tier};
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
        let (k, n) = (32, 2);
        let bytes = (k * n * 4) as u64;
        let governor = LedgerGovernor::new(LeaseLedger::new(0, bytes + 16, 0));
        let kv = governor
            .reserve(Tier::Host, 16, MemoryRole::KvCache, HolderId::new(1))
            .unwrap();
        let provider = CpuExecutionProvider::with_resources(
            crate::CpuMemoryResources::new(
                crate::DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap(),
                crate::CpuWeightCacheLimits {
                    dense_bytes: bytes as usize,
                    ..Default::default()
                },
            )
            .unwrap(),
        )
        .unwrap();
        let (graph, node) = model_node("mxfp4", &[1, k], &[n, 1, 17], &[1, n], k, n, false);
        let input = Owned::f32(&[1, k], &vec![0.0625; k]);
        let weights = Owned::u8(&[n, 1, 17], &packed_for_format(BlockFormat::Mxfp4, 1, n, k));
        let mut first = provider.get_kernel(graph.node(node), &[], 1).unwrap();
        let mut second = provider.get_kernel(graph.node(node), &[], 1).unwrap();
        first.set_constant_inputs(&[false, true]);
        second.set_constant_inputs(&[false, true]);
        let mut expected = Owned::zeros_f32(&[1, n]);
        let mut actual = Owned::zeros_f32(&[1, n]);
        first
            .execute_prepared(&[input.view(), weights.view()], &mut [expected.view_mut()])
            .unwrap();
        assert_eq!(governor.used(Tier::Host), bytes + 16);
        let concrete = first
            .as_any()
            .downcast_ref::<BlockQuantizedMatMulKernel>()
            .unwrap();
        let view = weights.view();
        let resolved = concrete
            .node_state
            .identity
            .resolve(&view, BlockFormat::Mxfp4, k, n, 0, None, || {
                PackedByteSource::full(OP, &view)?.digest()
            })
            .unwrap();
        let active = concrete.node_state.cache.test_get(&resolved).unwrap();
        second
            .execute_prepared(&[input.view(), weights.view()], &mut [actual.view_mut()])
            .unwrap();
        assert_eq!(actual.to_f32(), expected.to_f32());
        assert_eq!(
            governor.used(Tier::Host),
            bytes + 16,
            "second kernel cannot take a separate full Host budget"
        );
        assert_eq!(
            second
                .as_any()
                .downcast_ref::<BlockQuantizedMatMulKernel>()
                .unwrap()
                .node_state
                .cache
                .stats(),
            (0, 0),
            "an active reader prevents cross-cache eviction and forces row execution"
        );
        drop(first);
        assert_eq!(
            governor.used(Tier::Host),
            bytes + 16,
            "active weights outlive their kernel and cannot fund another projection"
        );
        drop(active);
        assert_eq!(governor.used(Tier::Host), 16);
        second
            .execute_prepared(&[input.view(), weights.view()], &mut [actual.view_mut()])
            .unwrap();
        assert_eq!(governor.used(Tier::Host), bytes + 16);
        assert_eq!(actual.to_f32(), expected.to_f32());
        drop(provider);
        drop(second);
        assert_eq!(governor.used(Tier::Host), 16);
        drop(kv);
        assert_eq!(governor.used(Tier::Host), 0);
    }

    #[test]
    fn bounded_projection_matches_dense_and_f64_for_all_formats_and_tail_shapes() {
        for format in [
            BlockFormat::Mxfp4,
            BlockFormat::Iq4Nl,
            BlockFormat::Iq4Xs,
            BlockFormat::Iq3S,
            BlockFormat::Iq3Xxs,
            BlockFormat::Iq2S,
            BlockFormat::Iq2Xs,
            BlockFormat::Iq2Xxs,
            BlockFormat::Iq1S,
            BlockFormat::Iq1M,
            BlockFormat::Q2K,
            BlockFormat::Q3K,
            BlockFormat::Q5K,
            BlockFormat::Q6K,
            BlockFormat::Q8_0,
        ] {
            let (rows, k, n) = (6, 2 * format.qk() - 3, 5);
            let packed = packed_for_format(format, 1, n, k);
            let dense_kn = dequantize_weight_kn(format, k, n, &packed).unwrap();
            assert!(dense_kn.iter().all(|value| value.is_finite()));
            assert!(
                dense_kn.iter().any(|&value| value != 0.0),
                "{format:?} fixture must exercise nonzero weights"
            );
            let values = (0..rows * k)
                .map(|i| (i as f32 % 31. - 15.) / 2048.)
                .collect::<Vec<_>>();
            let biases = (0..n).map(|i| i as f32 / 4.).collect::<Vec<_>>();
            let a = Owned::f32(&[2, 3, k], &values);
            let b = Owned::u8(&[n, 2, format.block_bytes()], &packed);
            let bias = Owned::f32(&[n], &biases);
            let bytes = k * n * std::mem::size_of::<f32>();
            let make = |budget| BlockQuantizedMatMulKernel {
                backend: crate::backend::CpuBackend::from_env().unwrap(),
                arithmetic: ActivationArithmetic::Float32,
                k,
                n,
                format,
                packed_b_constant: true,
                prepared_projection: std::cell::RefCell::new(None),
                node_state: BlockNodeState::new(WeightCache::with_limit(budget)),
            };
            let dense = make(bytes);
            for budget in [bytes - 1, 0] {
                let streamed = make(budget);
                for _ in 0..2 {
                    let mut expected = Owned::zeros_f32(&[2, 3, n]);
                    let mut actual = Owned::zeros_f32(&[2, 3, n]);
                    let inputs = [a.view(), b.view(), bias.view()];
                    dense
                        .execute_prepared(&inputs, &mut [expected.view_mut()])
                        .unwrap();
                    streamed
                        .execute_prepared(&inputs, &mut [actual.view_mut()])
                        .unwrap();
                    for (index, (got, dense_value)) in actual
                        .to_f32()
                        .into_iter()
                        .zip(expected.to_f32())
                        .enumerate()
                    {
                        let row = index / n;
                        let column = index % n;
                        let oracle = (0..k)
                            .map(|inner| {
                                f64::from(values[row * k + inner])
                                    * f64::from(dense_kn[inner * n + column])
                            })
                            .sum::<f64>()
                            + f64::from(biases[column]);
                        assert!(
                            (f64::from(got) - oracle).abs() <= 1e-5 + 1e-4 * oracle.abs(),
                            "{format:?} index {index}: {got} vs f64 {oracle}"
                        );
                        assert!(
                            (got - dense_value).abs() <= 1e-5 + 1e-4 * dense_value.abs(),
                            "{format:?} index {index}: {got} vs dense {dense_value}"
                        );
                    }
                }
                assert_eq!(streamed.node_state.cache.stats(), (0, 0));
                assert_eq!(streamed.node_state.cache.activity(), (0, 0));
                assert_eq!(streamed.node_state.identity.stats(), (0, 0));
            }
            assert_eq!(dense.node_state.cache.stats(), (1, bytes));
            assert_eq!(dense.node_state.cache.activity().1, 1);
        }
    }

    #[test]
    fn bounded_projection_refreshes_strided_weights_for_all_activation_storage_types() {
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let floats = |shape: &[usize], values: &[f32]| match dtype {
                DataType::Float32 => Owned::f32(shape, values),
                DataType::Float16 => Owned::f16(shape, values),
                DataType::BFloat16 => Owned::bf16(shape, values),
                _ => unreachable!(),
            };
            let kernel = BlockQuantizedMatMulKernel {
                backend: crate::backend::CpuBackend::from_env().unwrap(),
                arithmetic: ActivationArithmetic::Float32,
                k: 32,
                n: 2,
                format: BlockFormat::Mxfp4,
                packed_b_constant: true,
                prepared_projection: std::cell::RefCell::new(None),
                node_state: BlockNodeState::new(WeightCache::with_limit(0)),
            };
            let a = floats(&[2, 32], &[1.; 64]);
            let bias = floats(&[2], &[0.5, -0.5]);
            let mut packed = vec![0x22; 34];
            packed[0] = 127;
            packed[17] = 127;
            let mut b = Owned::u8(&[2, 1, 17], &packed);
            for changed in [false, true] {
                if changed {
                    // SAFETY: b owns this Uint8 allocation and all input views
                    // from the previous call have been dropped.
                    unsafe {
                        *b.view_mut().data_ptr_mut::<u8>().add(1) = 0x24;
                    }
                }
                let mut y = Owned::zeros(dtype, &[2, 2]);
                kernel
                    .execute_prepared(&[a.view(), b.view(), bias.view()], &mut [y.view_mut()])
                    .unwrap();
                assert_eq!(
                    compute_values(&y, dtype),
                    if changed {
                        vec![33.5, 31.5, 33.5, 31.5]
                    } else {
                        vec![32.5, 31.5, 32.5, 31.5]
                    }
                );
            }
            packed[1] = 0x24;
            let padded = packed
                .into_iter()
                .flat_map(|byte| [byte, 0xa5])
                .collect::<Vec<_>>();
            let shape = [2, 1, 17];
            let strides = [34, 34, 2];
            let b = TensorView::new(
                nxrt_ep_api::DevicePtr(padded.as_ptr().cast()),
                DataType::Uint8,
                &shape,
                &strides,
                nxrt_ir::DeviceId::cpu(),
            );
            let mut y = Owned::zeros(dtype, &[2, 2]);
            kernel
                .execute_prepared(&[a.view(), b, bias.view()], &mut [y.view_mut()])
                .unwrap();
            assert_eq!(compute_values(&y, dtype), vec![33.5, 31.5, 33.5, 31.5]);
            assert_eq!(kernel.node_state.identity.stats(), (0, 0));
            assert_eq!(kernel.node_state.cache.activity(), (0, 0));
        }
    }

    #[test]
    fn bounded_projection_empty_rows_skip_expansion_and_preserve_bias_validation() {
        let kernel = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: 32,
            n: 2,
            format: BlockFormat::Mxfp4,
            packed_b_constant: true,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::with_limit(1024)),
        };
        let a = Owned::f32(&[0, 32], &[]);
        let b = Owned::u8(
            &[2, 1, 17],
            &packed_for_format(BlockFormat::Mxfp4, 1, 2, 32),
        );
        let mut y = Owned::zeros_f32(&[0, 2]);
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
            .unwrap();
        assert!(y.to_f32().is_empty());
        let wrong_bias = Owned::f32(&[3], &[0.; 3]);
        let error = kernel
            .execute_prepared(
                &[a.view(), b.view(), wrong_bias.view()],
                &mut [y.view_mut()],
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("bias must have shape [2]"), "{error}");
        assert_eq!(kernel.node_state.identity.stats(), (0, 0));
        assert_eq!(kernel.node_state.cache.activity(), (0, 0));
    }

    #[test]
    fn cached_dense_matches_uncached_for_supported_formats_and_activation_dtypes() {
        let n = 2usize;
        for format in [
            BlockFormat::Mxfp4,
            BlockFormat::Iq4Nl,
            BlockFormat::Iq4Xs,
            BlockFormat::Iq3S,
            BlockFormat::Iq3Xxs,
            BlockFormat::Iq2S,
            BlockFormat::Iq2Xs,
            BlockFormat::Iq2Xxs,
            BlockFormat::Iq1S,
            BlockFormat::Iq1M,
        ] {
            let (k, packed) = packed_smoke_matrix(format, n);
            let activations: Vec<f32> = (0..k)
                .map(|index| ((index * 7 % 23) as f32 - 11.0) / 16.0)
                .collect();
            let packed_b = Owned::u8(&[n, 1, format.block_bytes()], &packed);
            for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
                let activation = match dtype {
                    DataType::Float32 => Owned::f32(&[1, k], &activations),
                    DataType::Float16 => Owned::f16(&[1, k], &activations),
                    DataType::BFloat16 => Owned::bf16(&[1, k], &activations),
                    _ => unreachable!(),
                };
                let uncached = BlockQuantizedMatMulKernel {
                    backend: crate::backend::CpuBackend::from_env().unwrap(),
                    arithmetic: ActivationArithmetic::Float32,
                    k,
                    n,
                    format,
                    packed_b_constant: false,
                    prepared_projection: std::cell::RefCell::new(None),
                    node_state: BlockNodeState::new(WeightCache::default()),
                };
                let mut expected = Owned::zeros(dtype, &[1, n]);
                uncached
                    .execute_prepared(
                        &[activation.view(), packed_b.view()],
                        &mut [expected.view_mut()],
                    )
                    .unwrap();

                let mut cached = BlockQuantizedMatMulKernel {
                    backend: crate::backend::CpuBackend::from_env().unwrap(),
                    arithmetic: ActivationArithmetic::Float32,
                    k,
                    n,
                    format,
                    packed_b_constant: false,
                    prepared_projection: std::cell::RefCell::new(None),
                    node_state: BlockNodeState::new(WeightCache::default()),
                };
                cached.set_constant_inputs(&[false, true]);
                let hits_before = BLOCK_QUANT_MATMUL_CACHED_DENSE_TEST_HITS.load(Ordering::Relaxed);
                let mut actual = Owned::zeros(dtype, &[1, n]);
                cached
                    .execute_prepared(
                        &[activation.view(), packed_b.view()],
                        &mut [actual.view_mut()],
                    )
                    .unwrap();
                cached
                    .execute_prepared(
                        &[activation.view(), packed_b.view()],
                        &mut [actual.view_mut()],
                    )
                    .unwrap();

                assert_eq!(
                    cached.node_state.cache.stats().0,
                    1,
                    "{format:?}/{dtype:?} should reuse one cached dense matrix"
                );
                assert!(
                    BLOCK_QUANT_MATMUL_CACHED_DENSE_TEST_HITS.load(Ordering::Relaxed) > hits_before,
                    "{format:?}/{dtype:?} should hit cached-dense on the second call"
                );
                for (index, (actual, expected)) in compute_values(&actual, dtype)
                    .into_iter()
                    .zip(compute_values(&expected, dtype))
                    .enumerate()
                {
                    assert!(
                        actual.to_bits() == expected.to_bits() || (actual - expected).abs() <= 1e-5,
                        "{format:?}/{dtype:?} element {index}: cached {actual} != uncached {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn constant_mxfp4_weight_uses_bounded_cached_dense_path() {
        let (m, k, n) = (2usize, 32usize, 2usize);
        let mut packed = vec![0u8; n * MXFP4_BLOCK_BYTES];
        for output in 0..n {
            let block = &mut packed[output * MXFP4_BLOCK_BYTES..][..MXFP4_BLOCK_BYTES];
            block[0] = 127;
            for byte in &mut block[1..] {
                *byte = if output == 0 { 0x22 } else { 0x33 };
            }
        }
        let activations: Vec<f32> = (0..m * k)
            .map(|index| ((index % 17) as f32 - 8.0) / 8.0)
            .collect();
        let a = Owned::f32(&[m, k], &activations);
        let b = Owned::u8(&[n, 1, MXFP4_BLOCK_BYTES], &packed);
        let mut y = Owned::zeros_f32(&[m, n]);
        let mut kernel = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k,
            n,
            format: BlockFormat::Mxfp4,
            packed_b_constant: true,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };
        kernel.set_constant_inputs(&[false, true]);

        let hits_before = BLOCK_QUANT_MATMUL_CACHED_DENSE_TEST_HITS.load(Ordering::Relaxed);
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
            .unwrap();
        let identity_after_first = kernel.node_state.identity.stats();
        let activity_after_first = kernel.node_state.cache.activity();
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
            .unwrap();

        assert_eq!(
            kernel.node_state.cache.stats().0,
            1,
            "constant packed_B should occupy one bounded dense cache entry across repeated calls"
        );
        assert_eq!(
            kernel.node_state.identity.stats(),
            identity_after_first,
            "a stable constant cache hit must not copy or hash packed_B again"
        );
        assert_eq!(
            identity_after_first,
            (1, packed.len()),
            "the initial contiguous weight should be hashed once without materialization"
        );
        assert_eq!(
            kernel.node_state.cache.activity(),
            (activity_after_first.0 + 1, activity_after_first.1),
            "the repeated call must hit without another dense expansion"
        );
        assert!(
            BLOCK_QUANT_MATMUL_CACHED_DENSE_TEST_HITS.load(Ordering::Relaxed) > hits_before,
            "second execution must prove the cached-dense optimized path"
        );
    }

    #[test]
    fn weight_cache_is_bounded_and_lru_evicts() {
        let cache = WeightCache::<DenseWeightCacheKey>::with_limit(16);
        let packed1 = Owned::u8(&[4], &[1, 2, 3, 4]);
        let packed2 = Owned::u8(&[4], &[5, 6, 7, 8]);
        let identity1 = DenseWeightIdentity::default();
        let identity2 = DenseWeightIdentity::default();
        let packed1_view = packed1.view();
        let packed2_view = packed2.view();
        let key1 = identity1
            .resolve(&packed1_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                PackedByteSource::full(OP, &packed1_view)?.digest()
            })
            .unwrap();
        let key2 = identity2
            .resolve(&packed2_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                PackedByteSource::full(OP, &packed2_view)?.digest()
            })
            .unwrap();
        let _ = cache
            .test_get_or_insert_with(key1.as_ref(), || Ok(vec![1.0, 2.0, 3.0, 4.0]))
            .unwrap();
        assert_eq!(cache.stats(), (1, 16));
        let (_, status) = cache
            .test_get_or_insert_with(key1.as_ref(), || unreachable!("cache hit"))
            .unwrap();
        assert_eq!(status, WeightCacheStatus::Hit);
        let _ = cache
            .test_get_or_insert_with(key2.as_ref(), || Ok(vec![5.0, 6.0, 7.0, 8.0]))
            .unwrap();
        assert_eq!(
            cache.stats(),
            (1, 16),
            "second 16-byte entry must evict the older first entry under a 16-byte bound"
        );
        let (_, status) = cache
            .test_get_or_insert_with(key1.as_ref(), || Ok(vec![9.0, 10.0, 11.0, 12.0]))
            .unwrap();
        assert_eq!(status, WeightCacheStatus::MissStored);
    }

    #[test]
    fn weight_cache_disabled_and_oversize_entries_are_not_retained() {
        let packed = Owned::u8(&[4], &[1, 2, 3, 4]);
        let identity = DenseWeightIdentity::default();
        let packed_view = packed.view();
        let key = identity
            .resolve(&packed_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                PackedByteSource::full(OP, &packed_view)?.digest()
            })
            .unwrap();

        for limit in [0, 15] {
            let cache = WeightCache::<DenseWeightCacheKey>::with_limit(limit);
            for expected_builds in 1..=2 {
                let (_, status) = cache
                    .test_get_or_insert_with(key.as_ref(), || Ok(vec![1.0, 2.0, 3.0, 4.0]))
                    .unwrap();
                assert_eq!(status, WeightCacheStatus::MissNotStored);
                assert_eq!(cache.stats(), (0, 0));
                assert_eq!(cache.activity(), (0, expected_builds));
            }
        }
    }

    #[test]
    fn dense_weight_identity_failed_digest_is_not_published_and_warm_views_are_validated() {
        let packed = Owned::u8(&[4], &[1, 2, 3, 4]);
        let view = packed.view();
        let identity = DenseWeightIdentity::default();
        let error = identity
            .resolve(&view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                Err(EpError::KernelFailed(
                    "digest source unavailable; rebind packed storage".into(),
                ))
            })
            .unwrap_err();
        assert!(error.to_string().contains("rebind packed storage"));
        assert_eq!(identity.stats(), (0, 0));
        let key = identity
            .resolve(&view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                PackedByteSource::full(OP, &view)?.digest()
            })
            .unwrap();
        assert_eq!(identity.stats(), (1, 4));
        let mut invalid = view;
        invalid.dtype = DataType::Float32;
        let error = identity
            .resolve(&invalid, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                unreachable!("invalid warm descriptor cannot request payload")
            })
            .unwrap_err();
        assert!(
            error.to_string().contains("Host-accessible Uint8"),
            "{error}"
        );
        let repeated = identity
            .resolve(&view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                unreachable!("failed warm validation cannot evict a valid key")
            })
            .unwrap();
        assert!(Arc::ptr_eq(&key, &repeated));
        assert_eq!(identity.stats(), (1, 4));
    }

    #[test]
    fn dense_weight_identity_rekeys_when_the_constant_source_changes() {
        let first = Owned::u8(&[4], &[1, 2, 3, 4]);
        let second = Owned::u8(&[4], &[4, 3, 2, 1]);
        let identity = DenseWeightIdentity::default();
        let first_view = first.view();
        let first_key = identity
            .resolve(&first_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                PackedByteSource::full(OP, &first_view)?.digest()
            })
            .unwrap();
        let repeated_key = identity
            .resolve(&first_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                unreachable!("stable identity must not request the payload again")
            })
            .unwrap();
        assert!(Arc::ptr_eq(&first_key, &repeated_key));

        let second_view = second.view();
        let second_key = identity
            .resolve(&second_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                PackedByteSource::full(OP, &second_view)?.digest()
            })
            .unwrap();
        assert_ne!(first_key, second_key);
        assert_eq!(
            identity.stats(),
            (1, 8),
            "each observable source identity must be hashed exactly once"
        );
    }

    #[test]
    fn dense_weight_identity_uses_mmap_owner_metadata_not_just_address() {
        let packed = Owned::u8(&[4], &[1, 2, 3, 4]);
        let identity = DenseWeightIdentity::default();
        let first_view = packed.view().with_backing(TensorBacking::ExternalMmap(
            nxrt_ep_api::ExternalMmapRegion {
                mapping_id: 41,
                offset: 128,
                len: 4,
            },
        ));
        let first_key = identity
            .resolve(&first_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                PackedByteSource::full(OP, &first_view)?.digest()
            })
            .unwrap();
        let second_view = packed.view().with_backing(TensorBacking::ExternalMmap(
            nxrt_ep_api::ExternalMmapRegion {
                mapping_id: 42,
                offset: 128,
                len: 4,
            },
        ));
        let second_key = identity
            .resolve(&second_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                PackedByteSource::full(OP, &second_view)?.digest()
            })
            .unwrap();
        assert_ne!(first_key, second_key);
        assert_eq!(identity.stats(), (1, 8));
    }

    #[test]
    fn weight_cache_env_parser_handles_disable_whitespace_and_overflow() {
        assert_eq!(parse_dense_weight_cache_bytes(Some("0")), 0);
        assert_eq!(parse_dense_weight_cache_bytes(Some(" 4096 ")), 4096);
        assert_eq!(
            parse_dense_weight_cache_bytes(Some("184467440737095516160")),
            DEFAULT_DENSE_WEIGHT_CACHE_BYTES
        );
        assert_eq!(
            parse_dense_weight_cache_bytes(Some("not-a-number")),
            DEFAULT_DENSE_WEIGHT_CACHE_BYTES
        );
        assert_eq!(
            parse_dense_weight_cache_bytes(None),
            DEFAULT_DENSE_WEIGHT_CACHE_BYTES
        );
    }

    #[test]
    fn weight_cache_concurrent_miss_builds_once() {
        use std::sync::Barrier;

        let cache = std::sync::Arc::new(WeightCache::<DenseWeightCacheKey>::with_limit(1024));
        let packed = Owned::u8(&[4], &[9, 8, 7, 6]);
        let identity = DenseWeightIdentity::default();
        let packed_view = packed.view();
        let key = identity
            .resolve(&packed_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
                PackedByteSource::full(OP, &packed_view)?.digest()
            })
            .unwrap();
        let builds = std::sync::Arc::new(AtomicUsize::new(0));
        let barrier = std::sync::Arc::new(Barrier::new(4));
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let cache = std::sync::Arc::clone(&cache);
                let builds = std::sync::Arc::clone(&builds);
                let barrier = std::sync::Arc::clone(&barrier);
                let key = Arc::clone(&key);
                scope.spawn(move || {
                    barrier.wait();
                    let _ = cache
                        .test_get_or_insert_with(key.as_ref(), || {
                            builds.fetch_add(1, Ordering::Relaxed);
                            Ok(vec![1.0, 2.0, 3.0, 4.0])
                        })
                        .unwrap();
                });
            }
        });
        assert_eq!(
            builds.load(Ordering::Relaxed),
            1,
            "concurrent cache miss for the same immutable weight must build once"
        );
    }

    #[test]
    fn packed_epilogue_apply_in_place_routes_through_task_runtime_and_respects_rayon_pool() {
        let len = 12_345usize;
        let seed: Vec<f32> = (0..len)
            .map(|i| ((i as i32 % 97) - 48) as f32 * 0.0625)
            .collect();

        let mut expected = seed.clone();
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| PackedEpilogue::GeluErf.apply_in_place(&mut expected));

        // Production path outside Rayon: must dispatch via `task_runtime` rather than global Rayon.
        let mut actual_native = seed.clone();
        let native_obs = fused_fp32::ShardObserver::new(0);
        let before = crate::task_runtime::testing::counters();
        fused_fp32::with_shard_observer(&native_obs, || {
            PackedEpilogue::GeluErf.apply_in_place(&mut actual_native);
        });
        let after = crate::task_runtime::testing::counters();
        assert_eq!(actual_native, expected);
        assert_eq!(native_obs.tiles_claimed(), 4);
        if crate::task_runtime::width() > 1 {
            assert!(
                (after.dispatches - before.dispatches)
                    + (after.slot_exhausted - before.slot_exhausted)
                    >= 1,
                "PackedEpilogue::apply_in_place outside Rayon must enter task_runtime"
            );
        }

        // Explicit Rayon test pool path: must execute on the caller's Rayon pool within its width.
        let mut actual_rayon = seed;
        let rayon_obs = fused_fp32::ShardObserver::new(5);
        rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap()
            .install(|| {
                fused_fp32::with_shard_observer(&rayon_obs, || {
                    PackedEpilogue::GeluErf.apply_in_place(&mut actual_rayon);
                });
            });
        assert_eq!(actual_rayon, expected);
        assert_eq!(rayon_obs.tiles_claimed(), 4);
        assert!(
            rayon_obs.peak_active() <= 3,
            "Rayon epilogue peak active shards {} exceeded pool width 3",
            rayon_obs.peak_active()
        );
    }

    #[test]
    #[ignore = "representative CPU throughput benchmark; run with --release -- --ignored"]
    fn benchmark_prefill_4096x4096_m64() {
        use std::hint::black_box;
        use std::time::Instant;

        const M: usize = 64;
        const K: usize = 4096;
        const N: usize = 4096;

        for format in [BlockFormat::Mxfp4, BlockFormat::Iq4Nl] {
            let block_bytes = format.block_bytes();
            let blocks = K.div_ceil(format.qk());
            let mut packed = vec![0u8; N * blocks * block_bytes];
            for (index, block) in packed.chunks_exact_mut(block_bytes).enumerate() {
                match format {
                    BlockFormat::Mxfp4 => block[0] = 128,
                    BlockFormat::Iq4Nl => {
                        block[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
                    }
                    _ => unreachable!(),
                }
                for (offset, byte) in block[block_bytes - format.qk() / 2..]
                    .iter_mut()
                    .enumerate()
                {
                    *byte = index.wrapping_mul(17).wrapping_add(offset * 29) as u8;
                }
            }
            let packed = Owned::u8(&[N, blocks, block_bytes], &packed);
            let kernel = BlockQuantizedMatMulKernel {
                backend: crate::backend::CpuBackend::from_env().unwrap(),
                arithmetic: ActivationArithmetic::Float32,
                k: K,
                n: N,
                format,
                packed_b_constant: false,
                prepared_projection: std::cell::RefCell::new(None),
                node_state: BlockNodeState::new(WeightCache::default()),
            };

            let decode_start = Instant::now();
            let weight = black_box(kernel.dequantize_weight_kn(&packed.view()).unwrap());
            let decode = decode_start.elapsed();
            let activations: Vec<f32> = (0..M * K)
                .map(|index| (index % 31) as f32 * (1.0 / 31.0))
                .collect();
            let mut result = vec![0.0f32; M * N];
            let gemm_start = Instant::now();
            gemm_with_backend(
                crate::backend::CpuBackend::from_env().unwrap(),
                black_box(&activations),
                black_box(&weight),
                black_box(&mut result),
                M,
                K,
                N,
            )
            .unwrap();
            let gemm_time = gemm_start.elapsed();
            let gflops = 2.0 * M as f64 * K as f64 * N as f64 / gemm_time.as_secs_f64() / 1.0e9;
            eprintln!(
                "{format:?}: decode={:.1} ms prefill={:.1} ms ({gflops:.1} GFLOP/s)",
                decode.as_secs_f64() * 1.0e3,
                gemm_time.as_secs_f64() * 1.0e3,
            );
            black_box(result);
        }
    }
    #[test]
    fn derived_block_weight_state_shares_funding_without_a_semantic_codec() {
        use nxrt_memory_api::{DeviceKey, Tier};
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
        let (k, n) = (32, 2);
        let bytes = (k * n * 4) as u64;
        let books = LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, bytes, 0));
        let resources = crate::CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(&books, HolderId::new(41)).unwrap(),
            crate::CpuWeightCacheLimits {
                dense_bytes: bytes as usize,
                ..Default::default()
            },
        )
        .unwrap();
        let provider = CpuExecutionProvider::with_resources(resources).unwrap();
        let (graph, node) = model_node("mxfp4", &[1, k], &[n, 1, 17], &[1, n], k, n, false);
        assert!(
            provider
                .create_node_run_state(graph.node(node), 1)
                .unwrap()
                .is_none()
        );
        let mut owner = provider
            .get_kernel(graph.node(node), &[vec![1, k]], 1)
            .unwrap();
        let mut peer = provider
            .get_kernel(graph.node(node), &[vec![2, k]], 1)
            .unwrap();
        owner.set_constant_inputs(&[false, true]);
        peer.set_constant_inputs(&[false, true]);
        let mut semantic_bindings = 0;
        owner
            .bind_node_run_state(&mut |state| {
                semantic_bindings += 1;
                state
            })
            .unwrap();
        assert_eq!(
            semantic_bindings, 0,
            "derived cache is not a semantic participant"
        );
        let input = Owned::f32(&[1, k], &vec![0.0625; k]);
        let weights = Owned::u8(&[n, 1, 17], &packed_for_format(BlockFormat::Mxfp4, 1, n, k));
        let mut output = Owned::zeros_f32(&[1, n]);
        owner
            .execute_prepared(&[input.view(), weights.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(books.used(Tier::Host), bytes);
        assert!(
            peer.adopt_shareable_constant_state(owner.shareable_constant_state().unwrap())
                .unwrap()
        );
        let input_rows = Owned::f32(&[2, k], &vec![0.0625; 2 * k]);
        let mut rows = Owned::zeros_f32(&[2, n]);
        peer.execute_prepared(&[input_rows.view(), weights.view()], &mut [rows.view_mut()])
            .unwrap();
        assert_eq!(rows.to_f32(), output.to_f32().repeat(2));
        assert_eq!(
            books.used(Tier::Host),
            bytes,
            "one physical backing has one actual grant"
        );
        let foreign = CpuExecutionProvider::with_resources(
            crate::CpuMemoryResources::new(
                crate::DerivedWeightMemory::governed(&books, HolderId::new(41)).unwrap(),
                crate::CpuWeightCacheLimits {
                    dense_bytes: bytes as usize,
                    ..Default::default()
                },
            )
            .unwrap(),
        )
        .unwrap();
        let mut foreign_kernel = foreign.get_kernel(graph.node(node), &[], 1).unwrap();
        let error = foreign_kernel
            .adopt_shareable_constant_state(owner.shareable_constant_state().unwrap())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("different derived-weight grant source")
        );
        drop(owner);
        assert_eq!(books.used(Tier::Host), bytes);
        drop(peer);
        assert_eq!(books.used(Tier::Host), 0);
    }
}

mod fused_fp32;

#[cfg(target_arch = "aarch64")]
mod q8_0_neon_prefill;

#[cfg(test)]
mod packed_dot_contract;

#[cfg(test)]
mod q8_execution_tests;

#[cfg(test)]
mod output_workspace_tests;
