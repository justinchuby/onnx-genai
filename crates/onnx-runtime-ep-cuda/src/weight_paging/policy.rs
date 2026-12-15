use super::config::{static_pin_config, static_pin_keys};

use std::collections::{HashMap, HashSet};

use onnx_runtime_ep_api::LazyWeightBoundary;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WeightEvictionPolicy {
    Lru,
    StableResident,
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(super) struct WeightPolicyAccess {
    pub(super) hit: bool,
    pub(super) admitted: bool,
    pub(super) evicted: Vec<u64>,
}

/// Pure bounded-residency eviction/accounting state.
///
/// This owns only keys, byte sizes, recency order, the byte budget, and cache
/// counters. CUDA page ownership and `Arc` liveness checks stay in
/// [`CudaWeightResidency`], which supplies an evictability predicate when it
/// asks this policy state to make room.
#[derive(Debug)]
pub(super) struct WeightResidencyPolicy {
    pub(super) budget: u64,
    pub(super) resident_bytes: u64,
    pub(super) peak_resident_bytes: u64,
    pub(super) page_ins: u64,
    pub(super) hits: u64,
    pub(super) evictions: u64,
    /// LRU order: front = least-recently-used, back = most-recently-used.
    pub(super) order: Vec<u64>,
    pub(super) bytes_by_key: HashMap<u64, u64>,
}

impl WeightResidencyPolicy {
    pub(super) fn new(budget: u64) -> Self {
        Self {
            budget,
            resident_bytes: 0,
            peak_resident_bytes: 0,
            page_ins: 0,
            hits: 0,
            evictions: 0,
            order: Vec::new(),
            bytes_by_key: HashMap::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn access(
        &mut self,
        key: u64,
        bytes: u64,
        eviction: WeightEvictionPolicy,
    ) -> WeightPolicyAccess {
        if self.bytes_by_key.contains_key(&key) {
            self.record_hit(key);
            return WeightPolicyAccess {
                hit: true,
                admitted: false,
                evicted: Vec::new(),
            };
        }
        if eviction == WeightEvictionPolicy::StableResident && !self.can_fit(bytes) {
            self.record_page_in();
            return WeightPolicyAccess {
                hit: false,
                admitted: false,
                evicted: Vec::new(),
            };
        }
        let evicted = self.evict_to_fit(bytes, eviction, |_| true);
        self.insert_page(key, bytes);
        WeightPolicyAccess {
            hit: false,
            admitted: true,
            evicted,
        }
    }

    /// Pure CPU model of the byte-aware `StableResident` admission decision the
    /// GPU VMM path implements in `admit_committed_span` (#837 item 3): a page
    /// that does not fit is *retained* only when room can be made by evicting
    /// **strictly smaller** residents (smallest first); otherwise it bypasses.
    /// Refusing to evict an equal-or-larger peer is what keeps the largest
    /// tensors a *stable* resident set instead of thrashing them against each
    /// other. Lets the convergence-to-largest property be regression-tested
    /// without a GPU. The GPU path's physical-eviction loop differs in mechanism
    /// but shares this decision, which is what governs the byte-weighted hit
    /// rate.
    #[cfg(test)]
    pub(super) fn access_byte_aware(&mut self, key: u64, bytes: u64) -> WeightPolicyAccess {
        if self.bytes_by_key.contains_key(&key) {
            self.record_hit(key);
            return WeightPolicyAccess {
                hit: true,
                admitted: false,
                evicted: Vec::new(),
            };
        }
        if !self.can_fit(bytes) {
            // Room can only be made from residents strictly smaller than the
            // incoming page; equal/larger peers are never displaced.
            let reclaimable: u64 = self
                .bytes_by_key
                .values()
                .filter(|&&resident| resident < bytes)
                .sum();
            let free = self.budget.saturating_sub(self.resident_bytes);
            if free.saturating_add(reclaimable) < bytes {
                self.record_page_in();
                return WeightPolicyAccess {
                    hit: false,
                    admitted: false,
                    evicted: Vec::new(),
                };
            }
        }
        let mut evicted = Vec::new();
        while !self.can_fit(bytes) {
            let Some((&smallest_key, _)) = self
                .bytes_by_key
                .iter()
                .filter(|&(_, &resident)| resident < bytes)
                .min_by_key(|&(_, &resident)| resident)
            else {
                break;
            };
            self.remove_page(smallest_key);
            evicted.push(smallest_key);
        }
        self.insert_page(key, bytes);
        WeightPolicyAccess {
            hit: false,
            admitted: true,
            evicted,
        }
    }

    pub(super) fn can_fit(&self, incoming: u64) -> bool {
        self.resident_bytes.saturating_add(incoming) <= self.budget
    }

    pub(super) fn touch(&mut self, key: u64) {
        if let Some(position) = self.order.iter().position(|&k| k == key) {
            let key = self.order.remove(position);
            self.order.push(key);
        }
    }

    pub(super) fn record_hit(&mut self, key: u64) {
        self.touch(key);
        self.hits += 1;
    }

    pub(super) fn insert_page(&mut self, key: u64, bytes: u64) {
        self.bytes_by_key.insert(key, bytes);
        self.order.push(key);
        self.resident_bytes += bytes;
        self.peak_resident_bytes = self.peak_resident_bytes.max(self.resident_bytes);
        self.record_page_in();
    }

    pub(super) fn remove_page(&mut self, key: u64) -> Option<u64> {
        if let Some(position) = self.order.iter().position(|&candidate| candidate == key) {
            self.order.remove(position);
        }
        let bytes = self.bytes_by_key.remove(&key)?;
        self.resident_bytes = self.resident_bytes.saturating_sub(bytes);
        self.evictions = self.evictions.saturating_add(1);
        Some(bytes)
    }

    pub(super) fn record_page_in(&mut self) {
        self.page_ins += 1;
    }

    pub(super) fn evict_to_fit<F>(
        &mut self,
        incoming: u64,
        eviction: WeightEvictionPolicy,
        mut evictable: F,
    ) -> Vec<u64>
    where
        F: FnMut(u64) -> bool,
    {
        let mut evicted = Vec::new();
        while self.resident_bytes.saturating_add(incoming) > self.budget && !self.order.is_empty() {
            let Some(index) = self.next_evictable_index(eviction, &mut evictable) else {
                break;
            };
            let key = self.order.remove(index);
            if let Some(bytes) = self.bytes_by_key.remove(&key) {
                self.resident_bytes = self.resident_bytes.saturating_sub(bytes);
                self.evictions += 1;
                evicted.push(key);
            }
        }
        evicted
    }

    pub(super) fn next_evictable_index<F>(
        &self,
        eviction: WeightEvictionPolicy,
        evictable: &mut F,
    ) -> Option<usize>
    where
        F: FnMut(u64) -> bool,
    {
        match eviction {
            WeightEvictionPolicy::Lru | WeightEvictionPolicy::StableResident => {
                self.order.iter().position(|&key| evictable(key))
            }
        }
    }
}

impl From<onnx_runtime_ep_api::EvictionClass> for WeightEvictionPolicy {
    fn from(class: onnx_runtime_ep_api::EvictionClass) -> Self {
        match class {
            onnx_runtime_ep_api::EvictionClass::Lru => WeightEvictionPolicy::Lru,
            onnx_runtime_ep_api::EvictionClass::StableResident => {
                WeightEvictionPolicy::StableResident
            }
        }
    }
}

/// The concrete, shipped [`onnx_runtime_ep_api::ResidencyPolicy`] for the CUDA
/// weight-offload cache. This is the *decision* authority migrated out of the
/// two call sites it used to live in directly:
///
///   - `eviction_for_boundary` (now [`Self::eviction_class`]): which churn
///     population (LRU vs. scan-resistant stable-resident) a boundary's spans
///     join.
///   - the `pin_this` computation inside `admit_committed_span` (now
///     [`Self::should_pin`]): whether one admitted span enters the static
///     hot-set pin, given the caller's already-pinned snapshot.
///
/// It never allocates, copies, evicts, or holds VA/pointer state — victim
/// selection (`next_evictable_key`/`smallest_evictable`/
/// `evictable_key_by_probe`), admission bookkeeping (`mark_pinned`), and the
/// byte-aware/eviction-order diagnostic probes stay exclusively in
/// [`CudaWeightResidency`]/[`ResidencyInner`] because they require live
/// `Arc::strong_count`/slot-idle runtime state this pure policy is not given
/// and must not reach for.
///
/// `evict_order_probe` (#888) and `byte_aware` (#837 item 3, rejected) are
/// deliberately NOT part of this policy: both are off-by-default diagnostic
/// experiments, not the shipped decision surface this slice migrates.
#[derive(Clone, Copy, Debug)]
pub(super) struct CudaHotSetResidencyPolicy {
    pub(super) scan_resistant_dense: bool,
    pub(super) static_pin_keys: Option<&'static HashSet<u64>>,
    pub(super) static_pin_config: Option<(u64, u64)>,
}

impl CudaHotSetResidencyPolicy {
    /// Build the policy from the process environment, matching
    /// `DeviceOffloadPolicy::from_env`'s `scan_resistant_dense` plus the two
    /// independent static-pin activation paths (`static_pin_keys` takes
    /// priority over `static_pin_config` when both are set, exactly as the
    /// pre-migration `pin_this` computation did).
    pub(super) fn from_env(scan_resistant_dense: bool) -> Self {
        Self {
            scan_resistant_dense,
            static_pin_keys: static_pin_keys(),
            static_pin_config: static_pin_config(),
        }
    }
}

impl onnx_runtime_ep_api::ResidencyPolicy for CudaHotSetResidencyPolicy {
    fn name(&self) -> &'static str {
        "cuda_hot_set"
    }

    fn decide(
        &self,
        input: &onnx_runtime_ep_api::ResidencyPolicyInput<'_>,
    ) -> onnx_runtime_ep_api::ResidencyDecision {
        // This policy does not yet split per-expert placement; it only
        // migrates eviction-class/pin admission. Delegate to the whole-bank
        // default so its plan-shaped output is unchanged from today.
        onnx_runtime_ep_api::WholeBankResidentPolicy.decide(input)
    }

    fn eviction_class(&self, boundary: LazyWeightBoundary) -> onnx_runtime_ep_api::EvictionClass {
        if self.scan_resistant_dense
            && matches!(
                boundary,
                LazyWeightBoundary::MatMul | LazyWeightBoundary::MatMulNBits
            )
        {
            onnx_runtime_ep_api::EvictionClass::StableResident
        } else {
            onnx_runtime_ep_api::EvictionClass::Lru
        }
    }

    fn should_pin(&self, input: &onnx_runtime_ep_api::AdmissionPolicyInput) -> bool {
        if let Some(keys) = self.static_pin_keys {
            keys.contains(&input.key) && !input.already_pinned
        } else if let Some((threshold, budget)) = self.static_pin_config {
            input.len_bytes >= threshold
                && !input.already_pinned
                && input.pinned_bytes_used.saturating_add(input.len_bytes) <= budget
        } else {
            false
        }
    }
}

pub(super) fn eviction_for_boundary(
    scan_resistant_dense: bool,
    boundary: LazyWeightBoundary,
) -> WeightEvictionPolicy {
    use onnx_runtime_ep_api::ResidencyPolicy as _;
    CudaHotSetResidencyPolicy::from_env(scan_resistant_dense)
        .eviction_class(boundary)
        .into()
}
