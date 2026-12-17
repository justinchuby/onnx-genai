//! Cold configuration for choosing one device for each complete routed expert
//! group. These are caller-supplied time estimates, not resource credits or an
//! automatic profiler. Selection neither changes routes nor moves tensors.
use crate::{EpError, Result};

/// An explicit linear estimate for one expert group's execution, in nanoseconds.
/// Per-launch means fixed overhead for each nonempty expert/token-tile
/// fragment on either backend (a CPU fragment is not a GPU launch). Include
/// actual gather/binding/transfers and output handling where applicable;
/// per-row cost is the task-count-dependent increment. Callers
/// supply estimates for the actual model shapes, encoding, backend, thread
/// configuration and cold/warm residency regime they intend to compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertCostEstimate {
    per_row_ns: u64,
    per_launch_ns: u64,
}
impl ExpertCostEstimate {
    /// Zero coefficients are meaningful explicit estimates. No timings or
    /// hardware thresholds are invented or measured by this constructor.
    pub const fn new(per_row_ns: u64, per_launch_ns: u64) -> Self {
        Self {
            per_row_ns,
            per_launch_ns,
        }
    }
    fn cost(self, rows: usize, launches: usize, backend: &str) -> Result<u64> {
        let cost = u64::try_from(rows)
            .ok()
            .and_then(|rows| self.per_row_ns.checked_mul(rows))
            .and_then(|row_cost| {
                u64::try_from(launches)
                    .ok()
                    .and_then(|launches| self.per_launch_ns.checked_mul(launches))
                    .and_then(|launch_cost| row_cost.checked_add(launch_cost))
            });
        cost.ok_or_else(|| EpError::KernelFailed(format!(
            "expert placement {backend} time estimate overflows u64 nanoseconds for {rows} routed rows and {launches} actual tile launches; reduce the explicit per-row/per-launch coefficients or operation size"
        )))
    }
}

/// Bounded complete-expert retention and miss placement per compiled routed
/// operator specialization. Explicit shape-rebinding kernels keep their cache
/// across supported token/selection changes in the same compilation context.
/// Other shapes or contexts may retain separate caches.
/// The byte limit
/// counts original expert operands (dense or encoded), not total process/device memory;
/// backend allocations remain governed by their existing resource scopes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertCachePolicy {
    bytes: std::num::NonZeroU64,
    cpu_share_q16: u32,
    max_batch_rows: std::num::NonZeroUsize,
}
impl ExpertCachePolicy {
    /// Cache decode/small-batch experts. Larger batches use the existing target
    /// body without changing the cache. Misses warm the cache before CPU sharing.
    pub fn new(bytes: u64, cpu_miss_share: f64, max_batch_rows: usize) -> Result<Self> {
        let bytes = std::num::NonZeroU64::new(bytes).ok_or_else(|| EpError::KernelFailed(
            "expert cache byte limit must be positive; omit Cached placement to disable caching".into()))?;
        let max_batch_rows = std::num::NonZeroUsize::new(max_batch_rows).ok_or_else(|| EpError::KernelFailed(
            "expert cache max_batch_rows must be positive; specify the largest batch eligible for cached placement".into()))?;
        if !cpu_miss_share.is_finite() || !(0.0..=1.0).contains(&cpu_miss_share) {
            return Err(EpError::KernelFailed(format!(
                "expert cache CPU miss share {cpu_miss_share} must be finite and between 0 and 1"
            )));
        }
        Ok(Self {
            bytes,
            cpu_share_q16: (cpu_miss_share * 65536.0).round() as u32,
            max_batch_rows,
        })
    }
    pub fn bytes(self) -> u64 {
        self.bytes.get()
    }
    pub fn max_batch_rows(self) -> usize {
        self.max_batch_rows.get()
    }
    /// Fixed-point share in units of 1/65536; carry avoids per-call rounding bias.
    pub fn cpu_share_q16(self) -> u32 {
        self.cpu_share_q16
    }
}

/// Eligibility is a separate cold list of global expert IDs. This policy only
/// decides whether an eligible expert's entire current route group uses target
/// or CPU. It never splits a group across devices or changes slot/rank folding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertPlacementPolicy {
    /// Preserve explicit placement: every eligible selected expert uses target.
    StaticEligible,
    /// Hits remain on target; after warm-up a fraction of cold experts runs on
    /// CPU. Only certified immutable operands may enter the bounded cache.
    Cached(ExpertCachePolicy),
    /// Opt in to caller-supplied estimates. Actual tile launches must be counted
    /// from the complete snapshot's stable rows, not ceil(group rows/tile size).
    EstimatedCosts {
        cpu: ExpertCostEstimate,
        target: ExpertCostEstimate,
    },
}
impl ExpertPlacementPolicy {
    /// Evaluate once per complete eligible group. Equal estimates prefer CPU.
    /// Static callers need not scan rows or calculate launch counts at all.
    pub fn select_target(self, rows: usize, actual_tile_launches: usize) -> Result<bool> {
        match self {
            Self::StaticEligible => Ok(true),
            Self::Cached(_) => Err(EpError::KernelFailed("cached expert placement requires the complete routed snapshot and live cache state; use the routed expert dispatcher".into())),
            Self::EstimatedCosts { cpu, target } => {
                Ok(target.cost(rows, actual_tile_launches, "target")?
                    < cpu.cost(rows, actual_tile_launches, "CPU")?)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cached_policy_rejects_invalid_limits_and_shares_before_use() {
        for share in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert!(
                ExpertCachePolicy::new(1024, share, 8)
                    .unwrap_err()
                    .to_string()
                    .contains("share")
            );
        }
        assert!(
            ExpertCachePolicy::new(0, 0.5, 8)
                .unwrap_err()
                .to_string()
                .contains("positive")
        );
        assert!(
            ExpertCachePolicy::new(1024, 0.5, 0)
                .unwrap_err()
                .to_string()
                .contains("max_batch_rows")
        );
        let policy = ExpertCachePolicy::new(1024, 0.5, 8).unwrap();
        assert_eq!(
            (
                policy.bytes(),
                policy.cpu_share_q16(),
                policy.max_batch_rows()
            ),
            (1024, 32768, 8)
        );
        assert!(
            ExpertPlacementPolicy::Cached(policy)
                .select_target(1, 1)
                .unwrap_err()
                .to_string()
                .contains("live cache state")
        );
    }
    #[test]
    fn explicit_estimates_charge_actual_launches_and_ties_prefer_cpu() {
        let policy = ExpertPlacementPolicy::EstimatedCosts {
            cpu: ExpertCostEstimate::new(10, 0),
            target: ExpertCostEstimate::new(1, 20),
        };
        assert!(policy.select_target(4, 1).unwrap());
        assert!(!policy.select_target(4, 2).unwrap());
        let tie = ExpertPlacementPolicy::EstimatedCosts {
            cpu: ExpertCostEstimate::new(0, 0),
            target: ExpertCostEstimate::new(0, 0),
        };
        assert!(!tie.select_target(4, 2).unwrap());
        assert!(
            ExpertPlacementPolicy::StaticEligible
                .select_target(usize::MAX, usize::MAX)
                .unwrap()
        );
    }
    #[test]
    fn overflow_is_actionable_and_does_not_poison_another_selection() {
        let policy = ExpertPlacementPolicy::EstimatedCosts {
            cpu: ExpertCostEstimate::new(u64::MAX, 0),
            target: ExpertCostEstimate::new(0, 0),
        };
        let error = policy.select_target(2, 1).unwrap_err().to_string();
        assert!(
            error.contains("overflows") && error.contains("coefficients"),
            "{error}"
        );
        assert!(policy.select_target(1, 1).unwrap());
    }
}
