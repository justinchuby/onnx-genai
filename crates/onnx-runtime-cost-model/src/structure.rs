//! The **machine-independent** half of the cost model: the structure an EP
//! reports for a kernel, and the estimated [`Cost`] that results once a
//! [`crate::DeviceProfile`] supplies the rates.
//!
//! `cost = structure / rate`. [`KernelStructure`] is exactly the portable facts
//! an execution provider knows from a kernel and its shapes — bytes moved,
//! FLOPs, launch count — with no machine constant anywhere. It mirrors the
//! fields an EP fills on `onnx_runtime_ep_api::Cost` (`bytes_moved`) plus
//! `Kernel::estimated_flops`, so the numbers the EP already produces flow
//! straight in.

use std::time::Duration;

use onnx_runtime_ir::DataType;
use serde::{Deserialize, Serialize};

use crate::hardware::QuantizationFormat;

/// Coarse memory access pattern of an operator, derived structurally from its
/// graph geometry and operator semantics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemoryAccessPattern {
    /// Dense matrix/tensor streaming over contiguous weight + activation tiles.
    DenseStreaming,
    /// Sparse indexed lookup into a table much larger than the gathered output
    /// (e.g., high-vocab token embedding `Gather`).
    SparseIndexed,
    /// Pointwise, layout, or normalization pass over activations.
    Elementwise,
    /// Reduction across one or more axes.
    Reduction,
    /// Scaled dot-product attention over Q/K/V and KV state.
    Attention,
    /// Pattern could not be classified structurally.
    #[default]
    Unknown,
}

/// Execution phase used to evaluate phase-asymmetric workloads (e.g. Prefill
/// high-M compute-bound projections vs. Decode M=1 bandwidth-bound projections).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionPhase {
    /// Prompt / chunk prefill processing `token_count` tokens in parallel.
    Prefill { token_count: u64 },
    /// Autoregressive decode processing `batch_size` tokens per step.
    Decode { batch_size: u64 },
    /// Phase-neutral / general execution.
    #[default]
    General,
}

/// Coarse phase discriminant for phase-specific placement overrides.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum PhaseKind {
    Prefill,
    Decode,
    #[default]
    General,
}

impl ExecutionPhase {
    /// Coarse phase category for table/override lookup.
    pub const fn kind(self) -> PhaseKind {
        match self {
            Self::Prefill { .. } => PhaseKind::Prefill,
            Self::Decode { .. } => PhaseKind::Decode,
            Self::General => PhaseKind::General,
        }
    }

    /// Effective token/batch multiplier `M` implied by this phase, if any.
    pub const fn effective_m(self) -> Option<u64> {
        match self {
            Self::Prefill { token_count } => Some(token_count),
            Self::Decode { batch_size } => Some(batch_size),
            Self::General => None,
        }
    }
}

/// Roofline bottleneck classification derived from `(KernelStructure, DeviceProfile)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RooflineRegime {
    /// Dominated by device memory bandwidth (`memory_time > compute_time`).
    MemoryBound,
    /// Dominated by compute throughput (`compute_time >= memory_time`).
    ComputeBound,
    /// Dominated by fixed kernel launch / dispatch latency.
    LaunchBound,
    /// Cannot classify because required rates or FLOPs are unknown.
    #[default]
    Unknown,
}

/// Structural workload category derived from ONNX IR topology, tensor geometry,
/// and arithmetic intensity — never from model or layer names.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum WorkloadClass {
    /// Large indexed table lookup whose table footprint vastly exceeds gathered output.
    SparseEmbeddingLookup,
    /// Low-M / low-arithmetic-intensity linear projection (bandwidth-bound GEMV).
    DecodeMemoryBoundProjection,
    /// High-M / high-arithmetic-intensity linear projection (compute-bound GEMM).
    ComputeBoundProjection,
    /// Attention / KV-state operation.
    Attention,
    /// Elementwise, normalization, cast, or view-like operation.
    ElementwiseOrNorm,
    /// Region containing symbolic/runtime-varying shapes or data-dependent shapes.
    DynamicShapeRegion,
    /// General / uncategorized operator.
    #[default]
    General,
}

/// The portable, machine-independent cost structure of one kernel invocation.
///
/// FLOPs are `Option` because they are genuinely unknown for some kernels (a
/// dynamic batch dimension the EP could not resolve at match time). An unknown
/// FLOP count must stay unknown so the model declines a compute-bound estimate
/// rather than inventing one — the same discipline the rate side follows.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KernelStructure {
    /// Total memory traffic (bytes) read + written by the kernel. Derived from
    /// the real dtypes and shapes (sub-byte-aware), never assumed `elems * 4`.
    pub bytes_moved: u64,
    /// Persistent immutable weight bytes required resident for this kernel.
    #[serde(default)]
    pub weight_bytes: u64,
    /// Transient input + output activation bytes touched by this kernel.
    #[serde(default)]
    pub activation_bytes: u64,
    /// Floating-point operations, or `None` if the EP could not derive it.
    pub flops: Option<u64>,
    /// The dtype whose compute-throughput rate governs this kernel (the compute
    /// dtype), or `None` if the kernel is not compute-bound / dtype is unknown.
    #[serde(with = "opt_dtype_serde")]
    pub compute_dtype: Option<DataType>,
    /// Quantization / storage format of the primary operand/weights, if known.
    #[serde(default)]
    pub quantization_format: Option<QuantizationFormat>,
    /// Structural memory access pattern of this kernel.
    #[serde(default)]
    pub access_pattern: MemoryAccessPattern,
    /// Number of device launches / dispatches (for launch-overhead accounting).
    pub launch_count: u32,
}

impl KernelStructure {
    /// A structure that only knows its memory traffic.
    pub fn from_bytes(bytes_moved: u64) -> Self {
        Self {
            bytes_moved,
            launch_count: 1,
            ..Self::default()
        }
    }

    /// Set persistent weight footprint in bytes.
    pub fn with_weight_bytes(mut self, weight_bytes: u64) -> Self {
        self.weight_bytes = weight_bytes;
        self
    }

    /// Set transient activation footprint in bytes.
    pub fn with_activation_bytes(mut self, activation_bytes: u64) -> Self {
        self.activation_bytes = activation_bytes;
        self
    }

    /// Set the FLOP count.
    pub fn with_flops(mut self, flops: u64) -> Self {
        self.flops = Some(flops);
        self
    }

    /// Set the governing compute dtype.
    pub fn with_compute_dtype(mut self, dtype: DataType) -> Self {
        self.compute_dtype = Some(dtype);
        self
    }

    /// Set the primary quantization / numeric format.
    pub fn with_quantization_format(mut self, format: QuantizationFormat) -> Self {
        self.quantization_format = Some(format);
        self
    }

    /// Set the structural memory access pattern.
    pub fn with_access_pattern(mut self, pattern: MemoryAccessPattern) -> Self {
        self.access_pattern = pattern;
        self
    }

    /// Set the launch count.
    pub fn with_launch_count(mut self, launch_count: u32) -> Self {
        self.launch_count = launch_count;
        self
    }

    /// Operational / arithmetic intensity (`FLOPs / bytes_moved`), or `None`
    /// when FLOPs are unknown or memory traffic is zero.
    pub fn arithmetic_intensity(&self) -> Option<f64> {
        let flops = self.flops?;
        if self.bytes_moved == 0 {
            return None;
        }
        Some(flops as f64 / self.bytes_moved as f64)
    }

    /// Combined persistent weight + transient activation footprint in bytes.
    pub fn memory_footprint_bytes(&self) -> u64 {
        self.weight_bytes.saturating_add(self.activation_bytes)
    }
}

/// Detailed roofline evaluation pairing a [`Cost`] with its bottleneck regime
/// and arithmetic-intensity context for inspectable placement explanations.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CostEstimate {
    /// Estimated wall time, memory traffic, and lower-bound honesty flag.
    pub cost: Cost,
    /// Dominant roofline bottleneck on the evaluated device.
    pub regime: RooflineRegime,
    /// Kernel arithmetic intensity (`FLOPs / byte`), when known.
    pub arithmetic_intensity: Option<f64>,
    /// Device ridge point (`FLOP/s / (B/s)`), when both compute and memory
    /// rates are calibrated for the kernel's dtype.
    pub ridge_point: Option<f64>,
}

/// Serde adapter for `Option<DataType>`: `DataType` lives in the IR crate and
/// does not derive serde, so it is stored as its stable ONNX dtype integer.
mod opt_dtype_serde {
    use onnx_runtime_ir::DataType;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(
        value: &Option<DataType>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        value.map(DataType::to_onnx).serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<DataType>, D::Error> {
        let raw = Option::<i32>::deserialize(deserializer)?;
        Ok(raw.and_then(DataType::from_onnx))
    }
}

/// An estimated cost: wall time plus the memory traffic it accounts for.
///
/// This is the §6.3 `Cost { time, memory_bytes }`. It is produced *only* by
/// combining a [`KernelStructure`] with a device's rates, so it never contains
/// a fabricated constant — if a rate is missing the model returns `None` and no
/// `Cost` is produced at all.
///
/// # Lower bound vs. point estimate
///
/// `time` is **not always a point estimate**. Some formulas legitimately omit a
/// term the model could not price without inventing a constant — an unmeasured
/// transfer `latency_base` (treated as zero), or the compute term of an op whose
/// FLOPs or dtype throughput are unknown (leaving a memory-bound-only figure).
/// In those cases the true cost is **≥** `time`, and [`is_lower_bound`] is set.
///
/// This distinction is load-bearing for placement, not cosmetic. The omitted
/// terms are all *optimistic*: a lower-bound transfer time under-states the cost
/// of moving data, which biases a placement search toward moving it. Issue #994
/// exists precisely because we move data we should not (an embedding gather that
/// ships 389 MB to produce 10 KB), so a consumer that treats a lower bound as an
/// estimate can "confirm" a move the real cost would have rejected. A reader of a
/// [`Cost`] must therefore be unable to mistake the two: check [`is_lower_bound`]
/// before using a cost to justify moving data.
///
/// [`is_lower_bound`]: Cost::is_lower_bound
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cost {
    /// Estimated wall time. A point estimate when `is_lower_bound` is `false`;
    /// otherwise a lower bound (the true time is `>=` this).
    pub time: Duration,
    /// Bytes of memory traffic this cost accounts for.
    pub memory_bytes: u64,
    /// Whether `time` is a lower bound rather than a point estimate, because the
    /// formula omitted an unpriceable (and optimistic) term. See the type-level
    /// docs. Never use a lower-bound cost to justify moving data.
    pub is_lower_bound: bool,
}

impl Cost {
    /// The zero cost (a free op / same-device transfer). Exact, not a bound.
    pub fn zero() -> Self {
        Self {
            time: Duration::ZERO,
            memory_bytes: 0,
            is_lower_bound: false,
        }
    }

    /// A point-estimate cost: every term the formula needs was priced from a
    /// measured rate.
    pub fn estimate(time: Duration, memory_bytes: u64) -> Self {
        Self {
            time,
            memory_bytes,
            is_lower_bound: false,
        }
    }

    /// A lower-bound cost: an unpriceable, optimistic term was omitted (e.g. an
    /// unmeasured transfer latency, or a missing compute term). The true cost is
    /// `>=` `time`; callers must not treat it as a point estimate.
    pub fn lower_bound(time: Duration, memory_bytes: u64) -> Self {
        Self {
            time,
            memory_bytes,
            is_lower_bound: true,
        }
    }
}
