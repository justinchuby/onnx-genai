//! Bounded target programs over retained immutable original expert operands.
//! Hits are pinned for the current route snapshot. Capacity pressure sends
//! additional misses to CPU rather than evicting a live hit or over-allocating.
use onnx_runtime_ep_api::{
    EpError, ExecutionProvider, ExpertCachePolicy, ExpertProgramContext, Kernel, Result,
    TensorBodyOutputStorage, TensorBodyRequest, TensorView, routed_experts::ExpertRoutes,
    sources::SourceLease,
};
use onnx_runtime_ir::{
    Graph, TensorByteStorage, TensorBytes, TensorData, WeightRef,
    routed_moe::expert_body::ExpertTensorProgram,
};
use std::{collections::VecDeque, sync::Arc};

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
            Self::Inline(data) => (0, data.as_ptr() as usize, 0, data.len()),
            Self::Mapped(lease) => (1, lease.identity(), lease.offset(), lease.bytes().len()),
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
}
struct Entry {
    expert: usize,
    kernel: Box<dyn Kernel>,
}
pub(crate) struct ExpertCache {
    policy: ExpertCachePolicy,
    capacity: usize,
    carry: u32,
    cold_sources: Vec<Option<TensorBytes>>,
    banks: Vec<BankOwner>,
    ready: bool,
    protected: Vec<bool>,
    entries: VecDeque<Entry>,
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
            entries: VecDeque::new(),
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
        let mut banks = Vec::with_capacity(source.operands().len());
        for (operand, cold) in source.operands().iter().zip(&self.cold_sources) {
            let input = &inputs[operand.source().get()];
            let pointer = (input.data.0 as usize).checked_add(input.byte_offset);
            let inline = cold.as_ref().filter(|data| {
                pointer == Some(data.as_ptr() as usize) && input.byte_size() == data.len()
            });
            let owner = if let Some(data) = inline {
                BankOwner::Inline(data.clone())
            } else if let Some(view) = context.input_source(input)? {
                BankOwner::Mapped(view.retain())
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
            if owner.bytes().len() != expected {
                return Err(fail(format!(
                    "expert cache source input {} owns {} bytes, expected {expected}; preserve complete expert-major source extents",
                    operand.source().get(),
                    owner.bytes().len()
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
                .map(BankOwner::key)
                .eq(self.banks.iter().map(BankOwner::key))
        {
            self.entries.clear();
            self.carry = 0;
        }
        self.banks = banks;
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
        let full = self.entries.len() == self.capacity;
        for group in routes.groups() {
            let expert = group.expert();
            if eligible[expert] && self.entries.iter().any(|entry| entry.expert == expert) {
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
    pub(crate) fn program(
        &mut self,
        source: &ExpertTensorProgram,
        expert: usize,
        target: &dyn ExecutionProvider,
        context: &ExpertProgramContext,
    ) -> Result<&dyn Kernel> {
        if !self.ready || !self.protected.get(expert).copied().unwrap_or(false) {
            return Err(fail(format!(
                "expert {expert} has no complete cached-target placement in this route snapshot; retain its prepared source selection"
            )));
        }
        if let Some(index) = self.entries.iter().position(|entry| entry.expert == expert) {
            let entry = self.entries.remove(index).expect("located cache entry");
            self.entries.push_back(entry);
        } else {
            if self.entries.len() == self.capacity {
                let index = self.entries.iter().position(|entry| !self.protected[entry.expert]).ok_or_else(|| fail("expert cache cannot evict a currently selected target program; prepare a capacity-bounded complete route plan"))?;
                self.entries.remove(index);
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
                    inputs: &graph.inputs,
                    outputs: &graph.outputs,
                })
                .map_err(|source| {
                    fail(format!(
                        "compile cached complete expert {expert} on '{}': {source}",
                        target.name()
                    ))
                })?;
            self.entries.push_back(Entry { expert, kernel });
        }
        Ok(self
            .entries
            .back()
            .expect("retained expert program")
            .kernel
            .as_ref())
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
