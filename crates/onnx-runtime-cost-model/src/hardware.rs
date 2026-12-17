//! Hardware capability and constraint profiles for Execution Providers.
//!
//! While [`DeviceProfile`] captures machine-specific *rates* (memory bandwidth,
//! compute throughput, launch latency), placement decisions also depend on what
//! an EP's hardware and compiler can execute natively: dynamic-shape support,
//! preferred quantization formats, memory topology (unified host RAM vs.
//! discrete device RAM), tensor rank/element limits, memory capacity, and
//! per-partition dispatch overhead.
//!
//! All properties here are capability- and hardware-driven — never keyed by
//! model name, layer name, or vendor string (`RULES.md` Rule 2, Rule 4, Rule 10).

use std::time::Duration;

use onnx_runtime_ir::DataType;
use serde::{Deserialize, Serialize};

use crate::profile::DeviceProfile;

/// How an EP handles symbolic (runtime-varying) tensor dimensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DynamicShapeSupport {
    /// Supports arbitrary symbolic dimensions at runtime without recompilation
    /// (e.g., eager CPU/GPU kernels).
    #[default]
    Full,
    /// Supports symbolic dimensions within bounded buckets or multi-profile
    /// specializations, preferring static shapes when available.
    BoundedStatic,
    /// Requires all tensor dimensions to be statically resolved at compile time
    /// (e.g., fixed-shape NPU/accelerator graph compilers).
    FixedOnly,
}

/// Relationship between an EP's memory space and host CPU memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemoryTopology {
    /// Shares physical memory with the host CPU (zero-copy or negligible
    /// transfer cost between host and device).
    #[default]
    UnifiedHost,
    /// Separate device memory requiring explicit host<->device copies over an
    /// interconnect (e.g., PCIe).
    DiscreteDevice,
}

/// Vendor-agnostic numeric / quantization format classification used for
/// capability matching and preference scoring.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum QuantizationFormat {
    Float32,
    Float16,
    BFloat16,
    Float8,
    Int8Symmetric,
    Int8Asymmetric,
    UInt8,
    Int4Block,
    UInt4Block,
    Int16,
    UInt16,
    PackedSubByte,
    Custom(String),
}

impl QuantizationFormat {
    /// Classify a standard ONNX [`DataType`] into a coarse quantization format.
    pub fn from_dtype(dtype: DataType) -> Option<Self> {
        match dtype {
            DataType::Float32 => Some(Self::Float32),
            DataType::Float16 => Some(Self::Float16),
            DataType::BFloat16 => Some(Self::BFloat16),
            DataType::Float8E4M3FN
            | DataType::Float8E4M3FNUZ
            | DataType::Float8E5M2
            | DataType::Float8E5M2FNUZ
            | DataType::Float8E8M0 => Some(Self::Float8),
            DataType::Int8 => Some(Self::Int8Symmetric),
            DataType::Uint8 => Some(Self::UInt8),
            DataType::Int4 => Some(Self::Int4Block),
            DataType::Uint4 => Some(Self::UInt4Block),
            DataType::Int16 => Some(Self::Int16),
            DataType::Uint16 => Some(Self::UInt16),
            DataType::Float4E2M1 | DataType::Int2 | DataType::Uint2 => Some(Self::PackedSubByte),
            _ => None,
        }
    }

    /// Whether this format represents quantized integer or sub-byte storage.
    pub fn is_quantized(&self) -> bool {
        !matches!(self, Self::Float32 | Self::Float16 | Self::BFloat16)
    }
}

/// Complete hardware capability and calibrated rate profile for one EP.
///
/// Combines calibrated hardware rates ([`DeviceProfile`]) with structural
/// hardware constraints so [`PlacementPlanner`] can check eligibility, price
/// execution and transfers, and explain every fallback clearly.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EpHardwareProfile {
    /// Calibrated compute throughput, memory bandwidth curve, and per-kernel
    /// launch overhead.
    pub device_profile: DeviceProfile,
    /// Dynamic-shape capability of this EP / compiler.
    pub dynamic_shape_support: DynamicShapeSupport,
    /// Whether this EP shares host physical memory or uses discrete device RAM.
    pub memory_topology: MemoryTopology,
    /// Preferred numeric/quantization formats in priority order (front = most
    /// preferred). Used for scoring and tie-breaking when multiple EPs support
    /// a region.
    pub preferred_quantization: Vec<QuantizationFormat>,
    /// Explicitly supported numeric/quantization formats. Empty means "defer to
    /// the EP's `supports_op` oracle without pre-filtering by format".
    pub supported_quantization: Vec<QuantizationFormat>,
    /// Maximum supported tensor rank (number of dimensions), if bounded by
    /// hardware/compiler.
    pub max_tensor_rank: Option<usize>,
    /// Maximum supported elements in a single tensor, if bounded by hardware.
    pub max_tensor_elements: Option<u64>,
    /// Static hardware memory capacity ceiling (bytes), if known. Intersected
    /// with live [`MemoryGovernor`] availability and caller budgets via `min`.
    pub memory_capacity_bytes: Option<u64>,
    /// Fixed per-partition dispatch / submission overhead when crossing into
    /// this EP (distinct from per-kernel `device_profile.launch_overhead`).
    pub dispatch_overhead: Option<Duration>,
    /// Whether this EP can share immutable weights across multiple sessions
    /// belonging to the same weight-sharing group.
    pub supports_weight_sharing: bool,
    /// Whether this EP supports asynchronous host<->device transfers.
    pub supports_async_copy: bool,
    /// Default active parallelism level to query on `device_profile.memory_bandwidth`
    /// when no override is supplied (defaults to 1).
    pub default_parallelism: u32,
}

impl EpHardwareProfile {
    /// Construct a hardware profile with unknown rates and permissive defaults
    /// (rates and constraints must be populated explicitly, never guessed).
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            device_profile: DeviceProfile::new(name),
            dynamic_shape_support: DynamicShapeSupport::Full,
            memory_topology: MemoryTopology::UnifiedHost,
            preferred_quantization: Vec::new(),
            supported_quantization: Vec::new(),
            max_tensor_rank: None,
            max_tensor_elements: None,
            memory_capacity_bytes: None,
            dispatch_overhead: None,
            supports_weight_sharing: true,
            supports_async_copy: false,
            default_parallelism: 1,
        }
    }

    /// Wrap an existing calibrated [`DeviceProfile`].
    pub fn from_device_profile(device_profile: DeviceProfile) -> Self {
        Self {
            device_profile,
            dynamic_shape_support: DynamicShapeSupport::Full,
            memory_topology: MemoryTopology::UnifiedHost,
            preferred_quantization: Vec::new(),
            supported_quantization: Vec::new(),
            max_tensor_rank: None,
            max_tensor_elements: None,
            memory_capacity_bytes: None,
            dispatch_overhead: None,
            supports_weight_sharing: true,
            supports_async_copy: false,
            default_parallelism: 1,
        }
    }

    /// Set dynamic-shape capability.
    #[must_use]
    pub fn with_dynamic_shape_support(mut self, support: DynamicShapeSupport) -> Self {
        self.dynamic_shape_support = support;
        self
    }

    /// Set memory topology.
    #[must_use]
    pub fn with_memory_topology(mut self, topology: MemoryTopology) -> Self {
        self.memory_topology = topology;
        self
    }

    /// Set preferred quantization formats (best-first).
    #[must_use]
    pub fn with_preferred_quantization(
        mut self,
        formats: impl IntoIterator<Item = QuantizationFormat>,
    ) -> Self {
        self.preferred_quantization = formats.into_iter().collect();
        self
    }

    /// Set supported quantization formats (empty = defer to `supports_op`).
    #[must_use]
    pub fn with_supported_quantization(
        mut self,
        formats: impl IntoIterator<Item = QuantizationFormat>,
    ) -> Self {
        self.supported_quantization = formats.into_iter().collect();
        self
    }

    /// Set maximum supported tensor rank.
    #[must_use]
    pub fn with_max_tensor_rank(mut self, max_rank: usize) -> Self {
        self.max_tensor_rank = Some(max_rank);
        self
    }

    /// Set maximum supported tensor element count.
    #[must_use]
    pub fn with_max_tensor_elements(mut self, max_elements: u64) -> Self {
        self.max_tensor_elements = Some(max_elements);
        self
    }

    /// Set static hardware memory capacity in bytes.
    #[must_use]
    pub fn with_memory_capacity_bytes(mut self, bytes: u64) -> Self {
        self.memory_capacity_bytes = Some(bytes);
        self
    }

    /// Set per-partition dispatch overhead.
    #[must_use]
    pub fn with_dispatch_overhead(mut self, overhead: Duration) -> Self {
        self.dispatch_overhead = Some(overhead);
        self
    }

    /// Set whether this EP supports cross-session weight sharing.
    #[must_use]
    pub fn with_weight_sharing(mut self, enabled: bool) -> Self {
        self.supports_weight_sharing = enabled;
        self
    }

    /// Set whether this EP supports async DMA copies.
    #[must_use]
    pub fn with_async_copy(mut self, enabled: bool) -> Self {
        self.supports_async_copy = enabled;
        self
    }

    /// Set default parallelism level used to sample `memory_bandwidth`.
    #[must_use]
    pub fn with_default_parallelism(mut self, parallelism: u32) -> Self {
        self.default_parallelism = parallelism.max(1);
        self
    }

    /// Whether this EP can execute nodes with unresolved symbolic dimensions.
    pub fn supports_dynamic_shapes(&self) -> bool {
        !matches!(self.dynamic_shape_support, DynamicShapeSupport::FixedOnly)
    }

    /// Whether this EP accepts `format`. When `supported_quantization` is empty,
    /// format eligibility is deferred to the EP's `supports_op` oracle.
    pub fn supports_quantization(&self, format: &QuantizationFormat) -> bool {
        self.supported_quantization.is_empty() || self.supported_quantization.contains(format)
    }

    /// Rank of `format` in `preferred_quantization` (0 = most preferred), or
    /// `None` if not listed as preferred.
    pub fn quantization_preference_rank(&self, format: &QuantizationFormat) -> Option<usize> {
        self.preferred_quantization
            .iter()
            .position(|candidate| candidate == format)
    }

    /// Validate tensor rank and element count against this EP's hardware limits.
    /// Returns an actionable explanation when a limit is exceeded.
    pub fn check_tensor_limits(&self, rank: usize, elements: Option<u64>) -> Result<(), String> {
        if let Some(max_rank) = self.max_tensor_rank
            && rank > max_rank
        {
            return Err(format!(
                "tensor rank {rank} exceeds EP '{}' hardware limit of {max_rank} dimensions",
                self.device_profile.name
            ));
        }
        if let (Some(max_elems), Some(actual_elems)) = (self.max_tensor_elements, elements)
            && actual_elems > max_elems
        {
            return Err(format!(
                "tensor element count {actual_elems} exceeds EP '{}' hardware limit of {max_elems} elements",
                self.device_profile.name
            ));
        }
        Ok(())
    }

    /// Compute the roofline ridge point (FLOPs/byte) for `dtype` at `parallelism`,
    /// or `None` if either compute throughput or memory bandwidth is unknown.
    pub fn ridge_point_flops_per_byte(&self, dtype: DataType, parallelism: u32) -> Option<f64> {
        let bw = self
            .device_profile
            .memory_bandwidth
            .at_parallelism(parallelism.max(1))?;
        let flops_s = self.device_profile.compute_throughput.get(dtype)?;
        if bw > 0.0 && flops_s > 0.0 {
            Some(flops_s / bw)
        } else {
            None
        }
    }

    /// Effective per-partition dispatch overhead (`Duration::ZERO` if unmeasured).
    pub fn effective_dispatch_overhead(&self) -> Duration {
        self.dispatch_overhead.unwrap_or(Duration::ZERO)
    }

    /// Active parallelism to query for bandwidth lookups (always `>= 1`).
    pub fn effective_parallelism(&self) -> u32 {
        self.default_parallelism.max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::MemoryBandwidth;

    #[test]
    fn hardware_profile_checks_limits_and_ridge_point() {
        let mut device = DeviceProfile::new("fixed-accel");
        device.memory_bandwidth = MemoryBandwidth::from_samples([(1, 50.0e9)]);
        device.compute_throughput.set(DataType::Float16, 5.0e12);

        let hw = EpHardwareProfile::from_device_profile(device)
            .with_dynamic_shape_support(DynamicShapeSupport::FixedOnly)
            .with_memory_topology(MemoryTopology::UnifiedHost)
            .with_preferred_quantization([
                QuantizationFormat::Int8Symmetric,
                QuantizationFormat::Int4Block,
            ])
            .with_supported_quantization([
                QuantizationFormat::Int8Symmetric,
                QuantizationFormat::Int4Block,
                QuantizationFormat::Float16,
            ])
            .with_max_tensor_rank(5)
            .with_max_tensor_elements(16_777_216);

        assert!(!hw.supports_dynamic_shapes());
        assert!(hw.supports_quantization(&QuantizationFormat::Int8Symmetric));
        assert!(!hw.supports_quantization(&QuantizationFormat::Float32));
        assert_eq!(
            hw.quantization_preference_rank(&QuantizationFormat::Int8Symmetric),
            Some(0)
        );
        assert_eq!(
            hw.quantization_preference_rank(&QuantizationFormat::Int4Block),
            Some(1)
        );

        assert!(hw.check_tensor_limits(4, Some(1024)).is_ok());
        let rank_err = hw.check_tensor_limits(6, Some(1024)).unwrap_err();
        assert!(rank_err.contains("rank 6") && rank_err.contains("limit of 5"));
        let elem_err = hw.check_tensor_limits(2, Some(20_000_000)).unwrap_err();
        assert!(elem_err.contains("20000000") && elem_err.contains("16777216"));

        // 5e12 FLOP/s / 50e9 B/s = 100 FLOP/byte ridge point.
        let ridge = hw.ridge_point_flops_per_byte(DataType::Float16, 1).unwrap();
        assert!((ridge - 100.0).abs() < 1e-6);
    }

    #[test]
    fn hardware_profile_round_trips_through_json() {
        let hw = EpHardwareProfile::new("accel")
            .with_dynamic_shape_support(DynamicShapeSupport::BoundedStatic)
            .with_memory_topology(MemoryTopology::DiscreteDevice)
            .with_preferred_quantization([QuantizationFormat::Int4Block])
            .with_memory_capacity_bytes(8 * 1024 * 1024 * 1024)
            .with_dispatch_overhead(Duration::from_micros(25));

        let json = serde_json::to_string(&hw).unwrap();
        let back: EpHardwareProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(hw, back);
    }
}
