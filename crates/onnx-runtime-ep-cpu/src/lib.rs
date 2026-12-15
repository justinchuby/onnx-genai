//! # `onnx-runtime-ep-cpu`
//!
//! The CPU execution provider for the ORT 2.0 runtime (see `docs/architecture/ORT2.md` §4.4
//! and §54 Phase 1). It implements [`onnx_runtime_ep_api::ExecutionProvider`]
//! and hosts pure-Rust reference kernels for the Phase-1 op set (`MatMul`,
//! `Add`, `Relu`, `Reshape`, `Transpose`, `Gather`, `LayerNormalization`).
//!
//! ## Backends: correctness baseline + SIMD fast path
//!
//! The GEMM hot spot is served through [`backend::CpuBackend`] (`docs/architecture/ORT2.md`
//! §25.2). The **default** backend is a pure-Rust blocked, register-tiled,
//! rayon-parallelized f32 GEMM — the portable, offline correctness baseline that
//! compiles anywhere with no C++/FFI. On supported x86 hosts, the built-in
//! `SimdX86` implementation provides the default fast path. Every backend lives behind the
//! [`onnx_runtime_ep_api::Kernel`] trait, so neither the EP contract nor the
//! session observes which one ran. See [`kernels::matmul`] for the hot spot.
//!
//! ## Shared weight contracts
//!
//! Weight capabilities, leases and binding contracts belong to the common EP API:
//!
//! ```
//! use onnx_runtime_ep_api::{ExecutionProviderCapabilities, WeightHandle};
//! let _: Option<WeightHandle> = None;
//! let _ = ExecutionProviderCapabilities::default();
//! ```
//!
//! The CPU crate does not provide a second contract surface:
//!
//! ```compile_fail
//! use onnx_runtime_ep_cpu::WeightHandle;
//! ```
//!
//! ```compile_fail
//! use onnx_runtime_ep_cpu::weight_offload::weight_handle::WeightHandle;
//! ```
//!
//! ## `unsafe`
//!
//! The default (Generic) path is `unsafe`-minimal: the only `unsafe` is the raw
//! device-buffer access the ep-api contract forces (aligned host
//! `alloc`/`dealloc`, `memcpy`, and strided element reads/writes), each isolated
//! and `SAFETY`-documented. The blocked rayon GEMM itself contains no `unsafe`;
//! all kernel arithmetic is safe Rust operating on
//! dense `Vec<f32>` buffers produced by the two audited accessors in [`kernels`].

// Kernel entry points mirror ONNX operator schemas, whose independent tensors and
// dimensions often exceed Clippy's generic argument-count threshold.
#![allow(clippy::too_many_arguments)]

pub mod backend;
pub mod core_topology;
pub mod decode_affinity;
pub mod decode_numa;
pub mod decode_spmd;
pub mod dispatch_ledger;
pub mod dtype;
pub mod kernels;
pub mod optimizer;
pub mod packed_fp32_fusion;
pub(crate) mod persistent_pool_width;
pub mod provider;
mod resources;
mod scoped_scratch;
pub mod storage_attention_fusion;
pub mod strided;
pub mod task_runtime;
#[cfg(test)]
pub(crate) mod test_support;
mod trace;
pub mod weight_offload;
pub(crate) mod worker_qos;

pub use backend::CpuBackend;
pub use dispatch_ledger::KernelFamily;
pub use kernels::{CpuOpDescriptor, build_cpu_registry_with_descriptors, supported_dtypes_for_op};
pub use optimizer::{
    ConvBatchNormActivationFusion, MatMulNBitsBiasFusion, ProjectionFusion, SiblingProjectionMerge,
    cpu_optimization_passes,
};
pub use provider::CpuExecutionProvider;
pub use resources::{
    CpuCacheRetention, CpuMemoryResources, CpuWeightCacheLimits, DerivedWeightMemory,
};
pub use weight_offload::placement::{
    GpuLayersOverrideReport, HostFallbackReason, IqFormat, LayerPlacement, LayerWeightRegions,
    Placement, PlacementError, PlacementPlan, QuantTileFormat, RegionPlacement, SnappedTileSize,
    TileSizeError, plan_placement, snap_transfer_tile_bytes,
};
pub use weight_offload::{
    LinuxProcessMemoryStats, WEIGHT_OFFLOAD_ENV, WEIGHT_OFFLOAD_HOST_BYTES_ENV,
    WeightOffloadLayerStats, WeightOffloadStats, weight_offload_stats,
};

#[cfg(feature = "ops-cnn")]
pub use kernels::resize::{ResizeFactory, ResizeKernel, ResizeSamplingTables};
pub use kernels::selection::non_max_suppression;

pub use kernels::group_query_attention::{present_inplace_count, present_inplace_half_count};
pub use kernels::matmul_nbits::bound_process_to_decode_budget;
pub use kernels::matmul_nbits::set_decode_thread_budget;
pub use kernels::matmul_nbits::with_decode_pool_scope;
pub use kernels::matmul_nbits::{
    nbits_decode_f32_retention_candidate, planned_nbits_node_retained_bytes,
    planned_nbits_retained_bytes,
};
// Retention forecasting does not replace actual derived-weight admission.
pub use kernels::matmul::weight_transpose_cache_predicted_bytes;
// #1056: the node-owned `MatMulPrepack::dense` widened-f32 cache is the fourth
// resident, weight-scaled buffer brought under the plan. The plan budgets
// `matmul_dense_cache_predicted_bytes` and, when it does not fit, declines it via
// CpuCacheRetention (kernels then widen per call and retain
// nothing, byte-identical output).
pub use kernels::matmul::matmul_dense_cache_predicted_bytes;

#[cfg(test)]
#[path = "../tests/reference/native_kernel_reference.rs"]
mod native_kernel_reference;

#[cfg(test)]
mod native_dependency_guard {
    const MANIFEST: &str = include_str!("../Cargo.toml");

    fn features(manifest: &str) -> Vec<(&str, Vec<String>)> {
        let section = manifest.split_once("[features]").expect("feature table").1;
        let section = section.split("\n[").next().unwrap();
        section
            .lines()
            .filter_map(|line| {
                let (name, rest) = line.split_once('=')?;
                let name = name.trim();
                if name.starts_with('#') || !rest.trim_start().starts_with('[') {
                    return None;
                }
                let start = section.find(line).unwrap() + line.find('[').unwrap() + 1;
                let close = section[start..].find(']').expect("feature array closes") + start;
                let members = section[start..close]
                    .split(',')
                    .map(|value| value.trim().trim_matches('"').to_string())
                    .filter(|value| !value.is_empty() && !value.starts_with('#'))
                    .collect();
                Some((name, members))
            })
            .collect()
    }
    fn forbidden_features(manifest: &str) -> Vec<String> {
        features(manifest)
            .into_iter()
            .flat_map(|(name, values)| std::iter::once(name.to_string()).chain(values))
            .filter(|value| value.to_ascii_lowercase().contains("mlas"))
            .collect()
    }
    #[test]
    fn no_feature_can_link_the_removed_reference() {
        let parsed = features(MANIFEST);
        assert!(
            parsed
                .iter()
                .any(|(name, values)| *name == "default" && values.iter().any(|v| v == "full"))
        );
        assert!(
            parsed
                .iter()
                .any(|(name, values)| *name == "full" && values.iter().any(|v| v == "ops-core"))
        );
        assert!(forbidden_features(MANIFEST).is_empty());
        assert!(
            !MANIFEST
                .lines()
                .any(|line| line.trim_start().starts_with("mlas-sys ="))
        );
    }
    #[test]
    fn feature_probe_detects_nondefault_and_transitive_reference_edges() {
        for spelling in [
            "reference=[\"dep:mlas-sys\"]",
            "reference = [\"dep:mlas-sys\"]",
            "reference\t= [\"dep:mlas-sys\"]",
        ] {
            let synthetic = format!(
                "[features]\ndefault=[\"full\"]\nfull=[\"ops-core\"]\n{spelling}\n[dependencies]\n"
            );
            assert_eq!(forbidden_features(&synthetic), ["dep:mlas-sys"]);
        }
        let synthetic = "[features]\nmlas=[]\nfull=[\"mlas\"]\n[dependencies]\n";
        assert_eq!(forbidden_features(synthetic), ["mlas", "mlas"]);
    }
}

mod buffer_memory;
pub use buffer_memory::{CpuBufferMemory, CpuOwnedBytes};
