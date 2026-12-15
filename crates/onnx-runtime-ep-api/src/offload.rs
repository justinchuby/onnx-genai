//! Backend-agnostic device weight-offload policy, telemetry structs, and
//! scratch-sizing contracts shared between the runtime/engine and GPU EP plugins.
//!
//! All types in this module are pure data and math with zero GPU driver or
//! C-ABI dependencies, so callers (including `onnx-genai-engine` and
//! `onnx-runtime-session`) can configure and inspect device weight offload
//! without statically linking `onnx-runtime-ep-cuda`.

/// Default VRAM budget (4 GiB) used when weight offload is enabled without an
/// explicit budget or governor ceiling.
pub const DEFAULT_DEVICE_OFFLOAD_BUDGET_BYTES: u64 = 4 << 30;

/// Environment switch enabling device weight offload (`ONNX_GENAI_WEIGHT_OFFLOAD=1`).
pub const WEIGHT_OFFLOAD_ENV: &str = "ONNX_GENAI_WEIGHT_OFFLOAD";

/// VRAM budget (bytes) for the device residency cache.
pub const WEIGHT_OFFLOAD_DEVICE_BYTES_ENV: &str = "ONNX_GENAI_WEIGHT_OFFLOAD_DEVICE_BYTES";

/// Sub-knob (default ON / opt-OUT) selecting asynchronous, fence-ordered page-in.
pub const WEIGHT_OFFLOAD_ASYNC_PAGEIN_ENV: &str = "ONNX_GENAI_WEIGHT_OFFLOAD_ASYNC_PAGEIN";

/// Sub-knob (default ON / opt-OUT) selecting scan-resistant residency for dense
/// per-layer weight walks.
pub const WEIGHT_OFFLOAD_SCAN_RESISTANT_ENV: &str = "ONNX_GENAI_WEIGHT_OFFLOAD_SCAN_RESISTANT";

/// Sub-knob (default OFF / opt-IN) selecting the rejected byte-aware residency
/// experiment (retained so providers fail closed with policy evidence).
pub const WEIGHT_OFFLOAD_BYTE_AWARE_ENV: &str = "ONNX_GENAI_WEIGHT_OFFLOAD_BYTE_AWARE";

/// Sub-knob selecting eviction victim ordering for the size-blind admission path.
pub const WEIGHT_OFFLOAD_EVICT_ORDER_ENV: &str = "ONNX_GENAI_WEIGHT_OFFLOAD_EVICT_ORDER";

/// Sub-knob (default OFF / opt-IN) selecting host-mapped zero-copy hybrid reads
/// for cold over-budget weights.
pub const WEIGHT_OFFLOAD_ZERO_COPY_HYBRID_ENV: &str = "ONNX_GENAI_ZERO_COPY_HYBRID";

/// Eviction victim ordering for the size-blind admission path.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvictOrderProbe {
    /// Front-of-order oldest evictable page (shipped default).
    #[default]
    Lru = 0,
    /// Most-recently-used evictable page (reverse recency).
    Mru = 1,
    /// Smallest evictable page by bytes.
    Smallest = 2,
    /// Largest evictable page by bytes.
    Largest = 3,
}

impl EvictOrderProbe {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lru => "lru",
            Self::Mru => "mru",
            Self::Smallest => "smallest",
            Self::Largest => "largest",
        }
    }
}

/// Parse [`WEIGHT_OFFLOAD_ASYNC_PAGEIN_ENV`]. Unset defaults ON; when set, only
/// `1`/`true`/`yes`/`on` keep async enabled.
#[must_use]
pub fn async_pagein_from_env_value(value: Option<&str>) -> bool {
    match value {
        Some(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        None => true,
    }
}

/// Parse [`WEIGHT_OFFLOAD_SCAN_RESISTANT_ENV`]. Defaults ON; explicit falsey
/// values (`0`/`false`/`no`/`off`) disable it.
#[must_use]
pub fn scan_resistant_from_env_value(value: Option<&str>) -> bool {
    match value {
        Some(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        None => true,
    }
}

/// Parse [`WEIGHT_OFFLOAD_BYTE_AWARE_ENV`] (default OFF / opt-in).
#[must_use]
pub fn byte_aware_from_env_value(value: Option<&str>) -> bool {
    match value {
        Some(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        None => false,
    }
}

/// Read [`WEIGHT_OFFLOAD_BYTE_AWARE_ENV`] from the process environment.
#[must_use]
pub fn byte_aware_residency_from_env() -> bool {
    byte_aware_from_env_value(std::env::var(WEIGHT_OFFLOAD_BYTE_AWARE_ENV).ok().as_deref())
}

/// Parse [`WEIGHT_OFFLOAD_EVICT_ORDER_ENV`]. Unset or unrecognized keeps `Lru`.
#[must_use]
pub fn evict_order_from_env_value(value: Option<&str>) -> EvictOrderProbe {
    match value.map(|value| value.trim().to_ascii_lowercase()) {
        Some(value) => match value.as_str() {
            "mru" | "reverse" => EvictOrderProbe::Mru,
            "smallest" | "small" => EvictOrderProbe::Smallest,
            "largest" | "large" => EvictOrderProbe::Largest,
            _ => EvictOrderProbe::Lru,
        },
        None => EvictOrderProbe::Lru,
    }
}

/// Read [`WEIGHT_OFFLOAD_EVICT_ORDER_ENV`] from the process environment.
#[must_use]
pub fn evict_order_probe_from_env() -> EvictOrderProbe {
    evict_order_from_env_value(
        std::env::var(WEIGHT_OFFLOAD_EVICT_ORDER_ENV)
            .ok()
            .as_deref(),
    )
}

/// Parse [`WEIGHT_OFFLOAD_ZERO_COPY_HYBRID_ENV`] (default OFF / opt-in).
#[must_use]
pub fn zero_copy_hybrid_from_env_value(value: Option<&str>) -> bool {
    match value {
        Some(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        None => false,
    }
}

/// Read [`WEIGHT_OFFLOAD_ZERO_COPY_HYBRID_ENV`] from the process environment.
#[must_use]
pub fn zero_copy_hybrid_from_env() -> bool {
    zero_copy_hybrid_from_env_value(
        std::env::var(WEIGHT_OFFLOAD_ZERO_COPY_HYBRID_ENV)
            .ok()
            .as_deref(),
    )
}

/// Parse a positive base-10 VRAM budget string into bytes.
#[must_use]
pub fn parse_budget_bytes(value: &str) -> Option<u64> {
    match value.trim().parse::<u64>() {
        Ok(bytes) if bytes > 0 => Some(bytes),
        _ => None,
    }
}

/// Policy configuring device weight offload and VMM residency behaviour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceOffloadPolicy {
    pub enabled: bool,
    /// An explicit device byte limit selected authority-managed VMM allocation
    /// instead of the WDDM-spill-compatible allocator.
    pub managed_no_spill: bool,
    /// The explicit authority ceiling that selected managed no-spill mode.
    pub managed_limit_bytes: Option<u64>,
    /// Explicit VRAM budget in bytes, if the operator pinned one.
    pub device_budget_bytes: Option<u64>,
    /// Use the asynchronous, fence-ordered page-in (default `true` / opt-out).
    pub async_pagein: bool,
    /// Use scan-resistant stable-subset residency for dense per-layer weights.
    pub scan_resistant_dense: bool,
    /// Request the known-corrupting byte-aware residency experiment (rejected by
    /// provider construction; kept only for policy evidence).
    pub byte_aware_residency: bool,
    /// Eviction victim ordering for the size-blind admission path.
    pub evict_order_probe: EvictOrderProbe,
    /// Enable host-mapped zero-copy hybrid reads for cold over-budget weights.
    pub zero_copy_hybrid: bool,
    /// Enable transactional dynamic KV/weight mapped-allowance lending on the
    /// governed CUDA VMM arena (default `true`).
    pub dynamic_kv_weight_lending: bool,
}

impl Default for DeviceOffloadPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            managed_no_spill: false,
            managed_limit_bytes: None,
            device_budget_bytes: None,
            async_pagein: false,
            scan_resistant_dense: true,
            byte_aware_residency: false,
            evict_order_probe: EvictOrderProbe::Lru,
            zero_copy_hybrid: false,
            dynamic_kv_weight_lending: true,
        }
    }
}

impl DeviceOffloadPolicy {
    /// Read the policy from the process environment.
    #[must_use]
    pub fn from_env() -> Self {
        let enabled = std::env::var_os(WEIGHT_OFFLOAD_ENV).is_some_and(|value| value == "1");
        let device_budget_bytes = std::env::var(WEIGHT_OFFLOAD_DEVICE_BYTES_ENV)
            .ok()
            .and_then(|value| parse_budget_bytes(&value));
        let async_pagein = async_pagein_from_env_value(
            std::env::var(WEIGHT_OFFLOAD_ASYNC_PAGEIN_ENV)
                .ok()
                .as_deref(),
        );
        let scan_resistant_dense = scan_resistant_from_env_value(
            std::env::var(WEIGHT_OFFLOAD_SCAN_RESISTANT_ENV)
                .ok()
                .as_deref(),
        );
        let byte_aware_residency =
            byte_aware_from_env_value(std::env::var(WEIGHT_OFFLOAD_BYTE_AWARE_ENV).ok().as_deref());
        let evict_order_probe = evict_order_from_env_value(
            std::env::var(WEIGHT_OFFLOAD_EVICT_ORDER_ENV)
                .ok()
                .as_deref(),
        );
        let zero_copy_hybrid = zero_copy_hybrid_from_env_value(
            std::env::var(WEIGHT_OFFLOAD_ZERO_COPY_HYBRID_ENV)
                .ok()
                .as_deref(),
        );
        Self {
            enabled,
            managed_no_spill: false,
            managed_limit_bytes: None,
            device_budget_bytes,
            async_pagein,
            scan_resistant_dense,
            byte_aware_residency,
            evict_order_probe,
            zero_copy_hybrid,
            dynamic_kv_weight_lending: true,
        }
    }

    /// Encode this policy into pre-factory key/value pairs accepted by
    /// `nxrt_ep_configure_v1` (without the `nxrt.pre_factory.` host prefix).
    #[must_use]
    pub fn to_configure_pairs(&self) -> Vec<(String, String)> {
        let b = |v: bool| if v { "1" } else { "0" }.to_owned();
        let mut pairs = vec![
            ("cuda.offload.enabled".to_owned(), b(self.enabled)),
            (
                "cuda.offload.managed_no_spill".to_owned(),
                b(self.managed_no_spill),
            ),
            ("cuda.offload.async_pagein".to_owned(), b(self.async_pagein)),
            (
                "cuda.offload.scan_resistant_dense".to_owned(),
                b(self.scan_resistant_dense),
            ),
            (
                "cuda.offload.byte_aware_residency".to_owned(),
                b(self.byte_aware_residency),
            ),
            (
                "cuda.offload.evict_order_probe".to_owned(),
                self.evict_order_probe.as_str().to_owned(),
            ),
            (
                "cuda.offload.zero_copy_hybrid".to_owned(),
                b(self.zero_copy_hybrid),
            ),
            (
                "cuda.offload.dynamic_kv_weight_lending".to_owned(),
                b(self.dynamic_kv_weight_lending),
            ),
        ];
        if let Some(limit) = self.managed_limit_bytes {
            pairs.push((
                "cuda.offload.managed_limit_bytes".to_owned(),
                limit.to_string(),
            ));
        }
        if let Some(budget) = self.device_budget_bytes {
            pairs.push((
                "cuda.offload.device_budget_bytes".to_owned(),
                budget.to_string(),
            ));
        }
        pairs
    }

    /// Apply one `cuda.offload.*` key/value pair from `nxrt_ep_configure_v1`.
    /// Returns `Ok(true)` if the key belonged to `cuda.offload.*` and was valid,
    /// `Ok(false)` if the key is unrelated, or an actionable error for a
    /// malformed value.
    pub fn apply_configure_pair(&mut self, key: &str, value: &str) -> crate::Result<bool> {
        let parse_bool = |v: &str| match v {
            "1" | "true" => Ok(true),
            "0" | "false" => Ok(false),
            _ => Err(crate::EpError::KernelFailed(format!(
                "invalid boolean value '{v}' for pre-factory option '{key}'; pass '1'/'0' or 'true'/'false'"
            ))),
        };
        match key {
            "cuda.offload.enabled" => self.enabled = parse_bool(value)?,
            "cuda.offload.managed_no_spill" => self.managed_no_spill = parse_bool(value)?,
            "cuda.offload.managed_limit_bytes" => {
                self.managed_limit_bytes = Some(value.parse::<u64>().map_err(|_| {
                    crate::EpError::KernelFailed(format!(
                        "invalid byte limit '{value}' for '{key}'; pass a base-10 integer"
                    ))
                })?);
            }
            "cuda.offload.device_budget_bytes" => {
                self.device_budget_bytes = Some(value.parse::<u64>().map_err(|_| {
                    crate::EpError::KernelFailed(format!(
                        "invalid VRAM budget '{value}' for '{key}'; pass a base-10 byte count"
                    ))
                })?);
            }
            "cuda.offload.async_pagein" => self.async_pagein = parse_bool(value)?,
            "cuda.offload.scan_resistant_dense" => self.scan_resistant_dense = parse_bool(value)?,
            "cuda.offload.byte_aware_residency" => self.byte_aware_residency = parse_bool(value)?,
            "cuda.offload.evict_order_probe" => {
                self.evict_order_probe = match value {
                    "lru" => EvictOrderProbe::Lru,
                    "mru" => EvictOrderProbe::Mru,
                    "smallest" => EvictOrderProbe::Smallest,
                    "largest" => EvictOrderProbe::Largest,
                    _ => {
                        return Err(crate::EpError::KernelFailed(format!(
                            "invalid eviction order '{value}' for '{key}'; expected one of lru|mru|smallest|largest"
                        )));
                    }
                };
            }
            "cuda.offload.zero_copy_hybrid" => self.zero_copy_hybrid = parse_bool(value)?,
            "cuda.offload.dynamic_kv_weight_lending" => {
                self.dynamic_kv_weight_lending = parse_bool(value)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// Process-global weight-offload activity and live-residency counters.
///
/// `#[repr(C)]` so EP plugins can populate this struct directly across
/// `nxrt_ep_query_extensions_v1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlobalOffloadStats {
    pub page_ins: u64,
    pub hits: u64,
    pub hit_bytes: u64,
    pub evictions: u64,
    pub bypassed_page_ins: u64,
    pub bypassed_page_in_bytes: u64,
    pub materialize_ns: u64,
    pub htod_ns: u64,
    pub admit_sync_ns: u64,
    pub staging_fill_bytes: u64,
    pub staging_fill_regions: u64,
    pub staging_fill_calls: u64,
    pub materialize_fallback_calls: u64,
    pub htod_bytes: u64,
    pub vram_alloc_ns: u64,
    pub vram_free_ns: u64,
    pub vram_free_sync_ns: u64,
    pub budget_bytes: u64,
    pub peak_resident_bytes: u64,
    pub content_resident_bytes: u64,
    pub physical_owned_bytes: u64,
    pub mapped_physical_bytes: u64,
    pub pinned_alloc_calls: u64,
    pub pinned_reuses: u64,
    pub zero_copy_binds: u64,
    pub zero_copy_reads: u64,
    pub zero_copy_bytes: u64,
    pub host_registered_bytes: u64,
    pub prefetch_issued: u64,
    pub prefetch_issued_bytes: u64,
    pub prefetch_promoted: u64,
    pub prefetch_promote_wait_ns: u64,
    pub prefetch_declined_budget: u64,
    pub prefetch_declined_busy: u64,
    pub prefetch_declined_unsupported: u64,
    pub prefetch_declined_resident: u64,
    pub prefetch_declined_pool_capacity: u64,
}

impl GlobalOffloadStats {
    /// Byte-weighted residency hit rate (`hit_bytes / (hit_bytes + htod_bytes)`).
    #[must_use]
    pub fn byte_hit_rate(&self) -> Option<f64> {
        let requested = self.hit_bytes.checked_add(self.htod_bytes)?;
        (requested > 0).then(|| self.hit_bytes as f64 / requested as f64)
    }

    /// Fraction of streamed weight bytes (`htod_bytes`) attributable to
    /// bypassed page-ins.
    #[must_use]
    pub fn bypassed_byte_share(&self) -> Option<f64> {
        (self.htod_bytes > 0).then(|| self.bypassed_page_in_bytes as f64 / self.htod_bytes as f64)
    }

    /// Byte-weighted fraction of requested weight bytes served from VRAM
    /// residency, counting host-mapped zero-copy reads as not resident.
    #[must_use]
    pub fn zero_copy_byte_hit_rate(&self) -> Option<f64> {
        let requested = self
            .hit_bytes
            .checked_add(self.htod_bytes)?
            .checked_add(self.zero_copy_bytes)?;
        (requested > 0).then(|| self.hit_bytes as f64 / requested as f64)
    }
}

/// Per-key weight-paging activity counters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WeightKeyTrace {
    pub len: u64,
    pub hits: u64,
    pub retained_page_ins: u64,
    pub bypass_page_ins: u64,
}

impl WeightKeyTrace {
    /// Total reads of this key in the window (`hits + retained + bypass`).
    #[must_use]
    pub fn reads(&self) -> u64 {
        self.hits
            .saturating_add(self.retained_page_ins)
            .saturating_add(self.bypass_page_ins)
    }
}

/// One `(key, trace)` entry returned across the C ABI telemetry boundary.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WeightPagingTraceEntry {
    pub key: u64,
    pub trace: WeightKeyTrace,
}

/// Number of additional `u32` words the CUDA device argmax result buffer needs
/// beyond its `2 × batch` header words, for `batch` sequences of `elements`
/// logits each.
#[must_use]
pub fn device_argmax_scratch_words(elements: usize, batch: usize) -> usize {
    const BLOCK: usize = 256;
    const VALUES_PER_THREAD: usize = 4;
    const MAX_PARTIALS: usize = 256;
    let partials = elements
        .div_ceil(BLOCK * VALUES_PER_THREAD)
        .clamp(1, MAX_PARTIALS);
    2 * partials * batch
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offload_policy_roundtrips_through_configure_pairs() {
        let original = DeviceOffloadPolicy {
            enabled: true,
            managed_no_spill: true,
            managed_limit_bytes: Some(8 << 30),
            device_budget_bytes: Some(6 << 30),
            async_pagein: true,
            scan_resistant_dense: false,
            byte_aware_residency: false,
            evict_order_probe: EvictOrderProbe::Smallest,
            zero_copy_hybrid: true,
            dynamic_kv_weight_lending: false,
        };
        let mut decoded = DeviceOffloadPolicy::default();
        for (key, value) in original.to_configure_pairs() {
            assert!(decoded.apply_configure_pair(&key, &value).unwrap());
        }
        assert_eq!(decoded, original);
        assert!(!decoded.apply_configure_pair("unrelated", "1").unwrap());
        assert!(
            decoded
                .apply_configure_pair("cuda.offload.device_budget_bytes", "0")
                .unwrap()
        );
        assert_eq!(decoded.device_budget_bytes, Some(0));
        assert!(
            decoded
                .apply_configure_pair("cuda.offload.device_budget_bytes", "not-a-number")
                .is_err()
        );
    }

    #[test]
    fn device_argmax_scratch_words_matches_kernel_partial_bounds() {
        assert_eq!(device_argmax_scratch_words(0, 1), 2);
        assert_eq!(device_argmax_scratch_words(1024, 1), 2);
        assert_eq!(device_argmax_scratch_words(1025, 2), 8);
        assert_eq!(device_argmax_scratch_words(1_000_000, 3), 2 * 256 * 3);
    }
}
