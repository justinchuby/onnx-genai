//! Bounded target programs over retained immutable original expert operands.
//! Hits are pinned for the current route snapshot. Capacity pressure sends
//! additional misses to CPU rather than evicting a live hit or over-allocating.
use onnx_runtime_ep_api::{
    EpError, ExecutionProvider, ExpertCachePolicy, ExpertProgramContext, Kernel, Result,
    TensorBodyOutputStorage, TensorBodyRequest, TensorView,
    routed_experts::ExpertRoutes,
    sources::{SourceLease, SourceView},
};
use onnx_runtime_ir::{
    Graph, TensorByteStorage, TensorBytes, TensorData, WeightRef,
    routed_moe::expert_body::ExpertTensorProgram,
};
use smallvec::SmallVec;
use std::sync::Arc;

fn fail(message: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("expert cache: {message}"))
}

#[derive(Clone)]
enum BankOwner {
    Inline(TensorBytes),
    Mapped(SourceLease),
}
impl BankOwner {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Inline(data) => data.as_slice(),
            Self::Mapped(lease) => lease.bytes(),
        }
    }
    fn key(&self) -> (u8, usize, usize, usize) {
        match self {
            Self::Inline(data) => BankView::Inline(data).key(),
            Self::Mapped(lease) => (1, lease.identity(), lease.offset(), lease.bytes().len()),
        }
    }
}
/// Inspect the current call's certified backing without cloning its owner.
/// Only a changed complete source set needs new retained leases.
enum BankView<'a> {
    Inline(&'a TensorBytes),
    Mapped(SourceView<'a>),
}
impl BankView<'_> {
    fn key(&self) -> (u8, usize, usize, usize) {
        match self {
            Self::Inline(data) => (0, data.as_ptr() as usize, 0, data.len()),
            Self::Mapped(view) => (1, view.identity(), view.offset(), view.len()),
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Inline(data) => data.len(),
            Self::Mapped(view) => view.len(),
        }
    }
    fn retain(self) -> BankOwner {
        match self {
            Self::Inline(data) => BankOwner::Inline(data.clone()),
            Self::Mapped(view) => BankOwner::Mapped(view.retain()),
        }
    }
}

struct ExpertBytes {
    owner: BankOwner,
    offset: usize,
    len: usize,
}
impl std::fmt::Debug for ExpertBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertBytes")
            .field("offset", &self.offset)
            .field("bytes", &self.len)
            .finish()
    }
}
impl TensorByteStorage for ExpertBytes {
    fn as_bytes(&self) -> &[u8] {
        &self.owner.bytes()[self.offset..self.offset + self.len]
    }
    fn external_mmap_region(&self) -> Option<onnx_runtime_ir::ExternalMmapRegion> {
        let BankOwner::Mapped(lease) = &self.owner else {
            // Inline bytes are not automatically proof of a live mapped lease.
            return None;
        };
        if self.offset.checked_add(self.len)? > lease.bytes().len() {
            return None;
        }
        let offset = lease.offset().checked_add(self.offset)?;
        offset.checked_add(self.len)?;
        Some(onnx_runtime_ir::ExternalMmapRegion {
            mapping_id: lease.identity(),
            offset,
            len: self.len,
        })
    }
}
struct Entry {
    kernel: Box<dyn Kernel>,
    previous: Option<usize>,
    next: Option<usize>,
}
/// Dense source expert IDs provide direct lookup. Only cold eviction walks
/// recency; a warm hit moves fixed links without scanning or shifting kernels.
struct Programs {
    slots: Vec<Option<Entry>>,
    oldest: Option<usize>,
    newest: Option<usize>,
    len: usize,
}
impl Programs {
    fn new(experts: usize) -> Self {
        Self {
            slots: std::iter::repeat_with(|| None).take(experts).collect(),
            oldest: None,
            newest: None,
            len: 0,
        }
    }
    fn contains(&self, expert: usize) -> bool {
        self.slots[expert].is_some()
    }
    fn remove(&mut self, expert: usize) -> Box<dyn Kernel> {
        let entry = self.slots[expert].take().expect("resident expert program");
        if let Some(previous) = entry.previous {
            self.slots[previous]
                .as_mut()
                .expect("previous resident")
                .next = entry.next;
        } else {
            self.oldest = entry.next;
        }
        if let Some(next) = entry.next {
            self.slots[next].as_mut().expect("next resident").previous = entry.previous;
        } else {
            self.newest = entry.previous;
        }
        self.len -= 1;
        entry.kernel
    }
    fn insert(&mut self, expert: usize, kernel: Box<dyn Kernel>) {
        debug_assert!(!self.contains(expert));
        self.slots[expert] = Some(Entry {
            kernel,
            previous: self.newest,
            next: None,
        });
        if let Some(newest) = self.newest {
            self.slots[newest].as_mut().expect("newest resident").next = Some(expert);
        } else {
            self.oldest = Some(expert);
        }
        self.newest = Some(expert);
        self.len += 1;
    }
    fn touch(&mut self, expert: usize) {
        if self.newest != Some(expert) {
            let kernel = self.remove(expert);
            self.insert(expert, kernel);
        }
    }
    fn victim(&self, protected: &[bool]) -> Option<usize> {
        let mut current = self.oldest;
        while let Some(expert) = current {
            if !protected[expert] {
                return Some(expert);
            }
            current = self.slots[expert].as_ref().expect("resident LRU link").next;
        }
        None
    }
    fn clear(&mut self) {
        while let Some(expert) = self.oldest {
            drop(self.remove(expert));
        }
    }
    fn kernel(&self, expert: usize) -> &dyn Kernel {
        self.slots[expert]
            .as_ref()
            .expect("retained expert program")
            .kernel
            .as_ref()
    }
}
pub(crate) struct ExpertCache {
    policy: ExpertCachePolicy,
    capacity: usize,
    carry: u32,
    cold_sources: Vec<Option<TensorBytes>>,
    banks: Vec<BankOwner>,
    ready: bool,
    protected: Vec<bool>,
    entries: Programs,
}
impl ExpertCache {
    pub(crate) fn new(
        policy: ExpertCachePolicy,
        source: &ExpertTensorProgram,
        cold_sources: Vec<Option<TensorBytes>>,
    ) -> Result<Self> {
        let bytes = source.operands().iter().try_fold(0u64, |total, operand| {
            total.checked_add(operand.expert_bytes() as u64)
        }).filter(|&bytes| bytes > 0).ok_or_else(|| fail("complete expert cache operand extent is zero or overflows u64; use an addressable complete source bank"))?;
        let capacity = (policy.bytes() / bytes).min(source.experts() as u64) as usize;
        Ok(Self {
            policy,
            capacity,
            carry: 0,
            cold_sources,
            banks: Vec::new(),
            ready: false,
            protected: vec![false; source.experts()],
            entries: Programs::new(if capacity == 0 { 0 } else { source.experts() }),
        })
    }
    pub(crate) fn prepare(
        &mut self,
        source: &ExpertTensorProgram,
        inputs: &[TensorView],
        context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
        rows: usize,
    ) -> Result<bool> {
        if rows > self.policy.max_batch_rows() {
            return Ok(false);
        }
        if self.capacity == 0 {
            self.ready = false;
            return Ok(true);
        }
        let mut banks = SmallVec::<[BankView<'_>; 8]>::new();
        for (operand, cold) in source.operands().iter().zip(&self.cold_sources) {
            let input = &inputs[operand.source().get()];
            let pointer = (input.data.0 as usize).checked_add(input.byte_offset);
            let inline = cold.as_ref().filter(|data| {
                pointer == Some(data.as_ptr() as usize) && input.byte_size() == data.len()
            });
            let owner = if let Some(data) = inline {
                BankView::Inline(data)
            } else if let Some(view) = context.input_source(input)? {
                BankView::Mapped(view)
            } else {
                // Mutable/unproven input bytes are never cached. CPU execution
                // consumes the actual current values, and a later valid source
                // can warm the cache normally after this request.
                self.entries.clear();
                self.banks.clear();
                self.ready = false;
                self.carry = 0;
                return Ok(true);
            };
            let expected = operand
                .expert_bytes()
                .checked_mul(source.experts())
                .ok_or_else(|| fail("expert cache source byte extent overflow"))?;
            if owner.len() != expected {
                return Err(fail(format!(
                    "expert cache source input {} owns {} bytes, expected {expected}; preserve complete expert-major source extents",
                    operand.source().get(),
                    owner.len()
                )));
            }
            banks.push(owner);
        }
        if banks.len() != self.cold_sources.len() {
            return Err(fail(
                "expert cache has incomplete source operands; rebuild its source program",
            ));
        }
        if !self.ready
            || !banks
                .iter()
                .map(BankView::key)
                .eq(self.banks.iter().map(BankOwner::key))
        {
            self.entries.clear();
            self.carry = 0;
            self.banks = banks.into_iter().map(BankView::retain).collect();
        }
        self.ready = true;
        Ok(true)
    }
    pub(crate) fn select(
        &mut self,
        eligible: &[bool],
        routes: &ExpertRoutes<'_>,
        targets: &mut [bool],
    ) -> Result<()> {
        if eligible.len() != self.protected.len() || targets.len() != eligible.len() {
            return Err(fail(
                "cached placement workspace does not cover the complete expert bank; reprepare the routed operation",
            ));
        }
        targets.fill(false);
        self.protected.fill(false);
        if !self.ready {
            return Ok(());
        }
        let full = self.entries.len == self.capacity;
        for group in routes.groups() {
            let expert = group.expert();
            if eligible[expert] && self.entries.contains(expert) {
                targets[expert] = true;
                self.protected[expert] = true;
            }
        }
        let mut room = self.capacity - targets.iter().filter(|&&target| target).count();
        for group in routes.groups() {
            let expert = group.expert();
            if !eligible[expert] || targets[expert] {
                continue;
            }
            let cpu = if full {
                self.carry += self.policy.cpu_share_q16();
                let cpu = self.carry >= 65536;
                self.carry %= 65536;
                cpu
            } else {
                false
            };
            if room > 0 && !cpu {
                targets[expert] = true;
                self.protected[expert] = true;
                room -= 1;
            }
        }
        Ok(())
    }
    pub(crate) fn with_program(
        &mut self,
        source: &ExpertTensorProgram,
        expert: usize,
        target: &dyn ExecutionProvider,
        context: &ExpertProgramContext,
        run: impl FnOnce(&dyn Kernel) -> Result<()>,
    ) -> Result<()> {
        if !self.ready || !self.protected.get(expert).copied().unwrap_or(false) {
            return Err(fail(format!(
                "expert {expert} has no complete cached-target placement in this route snapshot; retain its prepared source selection"
            )));
        }
        if self.entries.contains(expert) {
            self.entries.touch(expert);
            run(self.entries.kernel(expert))
        } else {
            if self.entries.len == self.capacity {
                let victim = self.entries.victim(&self.protected).ok_or_else(|| fail("expert cache cannot evict a currently selected target program; prepare a capacity-bounded complete route plan"))?;
                drop(self.entries.remove(victim));
            }
            let graph = self.graph(source, expert)?;
            let nodes = graph.topological_order().map_err(fail)?;
            let kernel = target
                .get_tensor_body_kernel(TensorBodyRequest {
                    initializer_resolver: None,
                    execution_resources: context.resources.as_ref(),
                    output_storage: TensorBodyOutputStorage::CallerProvided,
                    scope: context.scope,
                    graph: &graph,
                    nodes: &nodes,
                    inputs: graph.inputs(),
                    outputs: graph.outputs(),
                })
                .map_err(|source| {
                    fail(format!(
                        "compile cached complete expert {expert} on '{}': {source}",
                        target.name()
                    ))
                })?;
            // Complete actual preparation and synchronous execution before
            // publishing a cold program. Error or unwind drops this local owner;
            // backend completion/quarantine remains the backend's responsibility.
            run(kernel.as_ref())?;
            self.entries.insert(expert, kernel);
            Ok(())
        }
    }

    fn graph(&self, source: &ExpertTensorProgram, expert: usize) -> Result<Graph> {
        let mut graph = source.graph().clone();
        graph.set_inputs(vec![source.activation()]);
        for (operand, owner) in source.operands().iter().zip(&self.banks) {
            let len = operand.expert_bytes();
            let offset = len
                .checked_mul(expert)
                .filter(|&offset| {
                    offset
                        .checked_add(len)
                        .is_some_and(|end| end <= owner.bytes().len())
                })
                .ok_or_else(|| {
                    fail("cached expert slice is outside its retained original source")
                })?;
            let tensor = TensorData {
                name: None,
                dtype: operand.dtype(),
                dims: operand.body_shape().to_vec(),
                data: TensorBytes::from_storage(ExpertBytes {
                    owner: owner.clone(),
                    offset,
                    len,
                }),
                strings: Arc::new(Vec::new()),
            };
            graph.set_initializer(operand.value(), WeightRef::Inline(Arc::new(tensor)));
        }
        Ok(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        collections::VecDeque,
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct Body(Arc<AtomicUsize>);
    impl Drop for Body {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    impl Kernel for Body {
        fn execute(
            &self,
            _: &[TensorView],
            _: &mut [onnx_runtime_ep_api::TensorMut],
        ) -> Result<()> {
            Ok(())
        }
    }
    fn address(kernel: &dyn Kernel) -> usize {
        (kernel as *const dyn Kernel).cast::<()>() as usize
    }
    fn assert_order(programs: &Programs, expected: &VecDeque<(usize, usize)>) {
        let mut forward = Vec::new();
        let mut current = programs.oldest;
        while let Some(expert) = current {
            assert!(forward.len() < programs.slots.len(), "LRU cycle");
            forward.push((expert, address(programs.kernel(expert))));
            current = programs.slots[expert].as_ref().unwrap().next;
        }
        assert_eq!(forward, expected.iter().copied().collect::<Vec<_>>());
        let mut reverse = Vec::new();
        current = programs.newest;
        while let Some(expert) = current {
            assert!(reverse.len() < programs.slots.len(), "reverse LRU cycle");
            reverse.push(expert);
            current = programs.slots[expert].as_ref().unwrap().previous;
        }
        assert_eq!(
            reverse,
            expected
                .iter()
                .rev()
                .map(|entry| entry.0)
                .collect::<Vec<_>>()
        );
        assert_eq!(programs.len, expected.len());
        for expert in 0..programs.slots.len() {
            assert_eq!(
                programs.contains(expert),
                expected.iter().any(|entry| entry.0 == expert)
            );
        }
    }
    #[test]
    fn mapped_expert_bytes_preserve_absolute_source_range_and_owner() {
        use onnx_runtime_ep_api::{
            DevicePtr, ExternalMmapRegion, TensorBacking,
            resources::{ExecutionResources, KernelExecutionContext, ResourceDomain},
            sources::ResourceMappingAdmission,
        };
        use onnx_runtime_ir::{DataType, DeviceId};
        use onnx_runtime_loader::WeightStore;
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
        };
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024,
            0,
        )));
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "original source",
                Arc::new(()),
                books.clone(),
            )
            .unwrap();
        let domain = ResourceDomain::new(&manager);
        let funding = domain
            .register_funding(authority, "mapped expert fixture")
            .unwrap();
        let path = std::env::temp_dir().join(format!(
            "nxrt-expert-subrange-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        std::fs::write(&path, (0u8..64).collect::<Vec<_>>()).unwrap();
        let mut store = WeightStore::with_mapping_admission(Arc::new(
            ResourceMappingAdmission::new(funding).unwrap(),
        ));
        store.map_external(&path).unwrap();
        let mapping = store.retained_external_mappings().next().unwrap();
        let id = mapping.identity();
        let base = mapping.bytes().as_ptr();
        drop(mapping);
        let resources = ExecutionResources::new(domain, vec![])
            .unwrap()
            .with_initializer_sources(store.retained_external_mappings())
            .unwrap();
        let shape = [24];
        let strides = [1];
        let input = TensorView::new(
            DevicePtr(base.wrapping_add(7).cast()),
            DataType::Uint8,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(3)
        .with_backing(TensorBacking::ExternalMmap(ExternalMmapRegion {
            mapping_id: id,
            offset: 7,
            len: 27,
        }));
        let lease = KernelExecutionContext::new(None, Some(&resources))
            .input_source(&input)
            .unwrap()
            .unwrap()
            .retain();
        let bytes = TensorBytes::from_storage(ExpertBytes {
            owner: BankOwner::Mapped(lease.clone()),
            offset: 8,
            len: 8,
        });
        assert_eq!(
            bytes.external_mmap_region(),
            Some(ExternalMmapRegion {
                mapping_id: id,
                offset: 18,
                len: 8,
            })
        );
        assert_eq!(bytes.as_ptr(), base.wrapping_add(18));
        assert_eq!(bytes.as_slice(), &[18, 19, 20, 21, 22, 23, 24, 25]);
        let invalid = ExpertBytes {
            owner: BankOwner::Mapped(lease.clone()),
            offset: usize::MAX,
            len: 8,
        };
        assert_eq!(invalid.external_mmap_region(), None);
        assert_eq!(
            ExpertBytes {
                owner: BankOwner::Inline(vec![1u8; 8].into()),
                offset: 0,
                len: 8,
            }
            .external_mmap_region(),
            None
        );
        drop(invalid);
        drop(lease);
        drop(resources);
        drop(store);
        #[cfg(unix)]
        std::fs::remove_file(&path).unwrap();
        assert_eq!(bytes.as_slice(), &[18, 19, 20, 21, 22, 23, 24, 25]);
        assert_eq!(
            books.used(Tier::Host),
            64,
            "original mapping admission stays owned"
        );
        drop(bytes);
        assert_eq!(books.used(Tier::Host), 0);
        #[cfg(not(unix))]
        std::fs::remove_file(&path).unwrap();
    }
    #[test]
    fn empty_program_index_needs_no_slots_and_single_entry_reuses_its_kernel() {
        let mut empty = Programs::new(0);
        assert_eq!(empty.slots.capacity(), 0);
        assert_eq!(empty.victim(&[]), None);
        empty.clear();
        let drops = Arc::new(AtomicUsize::new(0));
        let mut one = Programs::new(1);
        one.insert(0, Box::new(Body(drops.clone())));
        let original = address(one.kernel(0));
        for _ in 0..100 {
            one.touch(0);
            assert_eq!(address(one.kernel(0)), original);
        }
        assert_eq!(one.victim(&[true]), None);
        assert_eq!(one.victim(&[false]), Some(0));
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        one.clear();
        assert_eq!(drops.load(Ordering::Relaxed), 1);
        assert_eq!(one.oldest, None);
        assert_eq!(one.newest, None);
    }
    #[test]
    fn indexed_lru_matches_deque_and_drops_only_removed_programs() {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut programs = Programs::new(31);
        let mut reference = VecDeque::new();
        let mut created = 0;
        let mut state = 12345u64;
        for step in 0usize..4096 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let expert = (state >> 32) as usize % 31;
            if step.is_multiple_of(127) {
                programs.clear();
                reference.clear();
            } else if step.is_multiple_of(5) {
                if let Some(index) = reference
                    .iter()
                    .position(|entry: &(usize, usize)| entry.0 == expert)
                {
                    drop(programs.remove(expert));
                    reference.remove(index);
                }
            } else if let Some(index) = reference.iter().position(|entry| entry.0 == expert) {
                programs.touch(expert);
                let entry = reference.remove(index).unwrap();
                reference.push_back(entry);
                // Repeated MRU visits must leave the same kernel and links.
                programs.touch(expert);
            } else {
                if reference.len() == 7 {
                    let protected: Vec<_> =
                        (0..31).map(|id| (id + step).is_multiple_of(3)).collect();
                    let victim = reference
                        .iter()
                        .find(|entry| !protected[entry.0])
                        .map(|entry| entry.0);
                    assert_eq!(programs.victim(&protected), victim);
                    let Some(victim) = victim else {
                        continue;
                    };
                    drop(programs.remove(victim));
                    reference.retain(|entry| entry.0 != victim);
                }
                programs.insert(expert, Box::new(Body(drops.clone())));
                created += 1;
                reference.push_back((expert, address(programs.kernel(expert))));
            }
            assert_order(&programs, &reference);
            assert_eq!(drops.load(Ordering::Relaxed), created - reference.len());
            assert_eq!(programs.victim(&[true; 31]), None);
        }
        programs.clear();
        reference.clear();
        assert_order(&programs, &reference);
        assert_eq!(drops.load(Ordering::Relaxed), created);
        programs.insert(30, Box::new(Body(drops.clone())));
        assert_eq!(programs.oldest, Some(30));
        assert_eq!(programs.newest, Some(30));
        drop(programs);
        assert_eq!(drops.load(Ordering::Relaxed), created + 1);
    }
}
