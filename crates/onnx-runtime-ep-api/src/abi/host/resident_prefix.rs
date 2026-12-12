use std::{
    ffi::c_void,
    mem::{ManuallyDrop, size_of},
    ptr,
    rc::Rc,
    sync::Arc,
};

use onnx_runtime_ir::{DataType, Graph, ValueId, as_static_shape, checked_expected_bytes};
use onnx_runtime_memory_api::{DeviceKey, Tier};

use super::{
    ort_api,
    resident_append_fixture::{AppendPlan, recognize},
};
use crate::abi::{
    PluginCompiledKernel, PluginExecutionPlan, PluginLibrary,
    device::{
        IntervalFixtureInput, IntervalFixtureUnbind, fixture_is_quarantined,
        fp16_fixture_same_device, fp16_prefix_reader_layout, kernel_error,
        prepare_fp16_prefix_producer, read_interval_fixture_inputs,
    },
    resident_kv::{self, Api, Binding, Reader},
};
use crate::{
    error::Result,
    provider::ExecutionProvider,
    resources::{ResourceClass, ResourceGrant},
};

#[cfg(feature = "resident-kv-diagnostics")]
mod owned_schedule;
#[cfg(feature = "resident-kv-diagnostics")]
pub use owned_schedule::{DiagnosticResidentImage, DiagnosticResidentPair};

// Cold compilation is proportional to admitted steps, never to cache capacity.
const MAX_STATIC_READERS: usize = 16;

#[derive(Clone, Copy)]
struct PrefixSchedule {
    steps: usize,
    append_rows: usize,
}

impl PrefixSchedule {
    fn admit(
        capacity: usize,
        append_rows: usize,
        through_rows: usize,
        supplied: usize,
    ) -> Result<Option<Self>> {
        if through_rows == 0 || through_rows > capacity {
            return Err(kernel_error(format!(
                "resident KV run requests {through_rows} rows; choose a positive whole-run limit within cache capacity {capacity}"
            )));
        }
        let steps = through_rows / append_rows;
        if !through_rows.is_multiple_of(append_rows)
            || steps > MAX_STATIC_READERS
            || supplied < steps
        {
            return Ok(None);
        }
        if supplied != steps {
            return Err(kernel_error(format!(
                "resident KV run requires exactly {steps} reader graphs through row {through_rows}; got {supplied}"
            )));
        }
        Ok(Some(Self { steps, append_rows }))
    }

    fn covers(self, rows: &[i32]) -> Result<bool> {
        if rows.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(kernel_error(
                "resident KV reader graph prefix lengths must be unique and in increasing order",
            ));
        }
        Ok(rows
            .iter()
            .copied()
            .map(|n| n as usize)
            .eq((1..=self.steps).map(|step| step * self.append_rows)))
    }
}

/// An opt-in, thread-confined FP16 K/V pair bound to exact compiled graphs.
pub struct PluginResidentKv {
    pair: *mut c_void,
    api: Api,
    graph: GraphUpdates,
    readers: Vec<PluginCompiledKernel>,
    physical: [i32; 3],
    committed: Option<i32>,
    funding: Option<ResourceGrant>,
    uncertain: bool,
}

/// Visibility for the next single-query reader, in logical slot order.
pub enum ResidentVisibility<'a> {
    /// One numeric byte per committed slot after the append. Nonzero is visible.
    Prefix(&'a [u8]),
    /// The canonical ONNX Bool bytes from a full-capacity visibility row.
    /// Slots outside the committed prefix must all be false.
    FullCapacityBool(&'a [u8]),
}

impl<'a> ResidentVisibility<'a> {
    fn prefix(self, rows: usize, capacity: usize) -> Result<&'a [u8]> {
        match self {
            Self::Prefix(mask) if mask.len() == rows => Ok(mask),
            Self::Prefix(mask) => Err(kernel_error(format!(
                "resident KV reader at prefix {rows} expects {rows} visibility bytes; got {}",
                mask.len(),
            ))),
            Self::FullCapacityBool(mask) => {
                if mask.len() != capacity {
                    return Err(kernel_error(format!(
                        "resident KV full visibility row expects {capacity} Bool bytes; got {}",
                        mask.len(),
                    )));
                }
                let (prefix, unused) = mask.split_at_checked(rows).ok_or_else(|| {
                    kernel_error(format!(
                        "resident KV reader prefix {rows} exceeds visibility capacity {capacity}"
                    ))
                })?;
                if prefix.iter().any(|&byte| byte > 1) || unused.iter().any(|&byte| byte != 0) {
                    return Err(kernel_error(format!(
                        "resident KV full visibility row requires canonical Bool bytes and no visible slots at or beyond prefix {rows}; supply a mask for the exact next append"
                    )));
                }
                Ok(prefix)
            }
        }
    }
}

#[derive(Clone)]
struct GraphUpdates {
    plan: AppendPlan,
    producers: [PluginCompiledKernel; 2],
}

impl GraphUpdates {
    fn compile(
        plan: AppendPlan,
        library: &PluginLibrary,
        host: Arc<dyn ExecutionProvider>,
    ) -> Result<Option<Self>> {
        let compile = |update: &Graph| {
            PluginExecutionPlan::compile_resident_body(update, library, Arc::clone(&host))
        };
        let Some((_, key)) = compile(&plan.updates[0])? else {
            return Ok(None);
        };
        let Some((_, value)) = compile(&plan.updates[1])? else {
            return Ok(None);
        };
        Ok(Some(Self {
            plan,
            producers: [key, value],
        }))
    }
}

impl Drop for PluginResidentKv {
    fn drop(&mut self) {
        if self.uncertain {
            // Neither the native handle nor its funding or callback code may
            // be released while device work can still reference the pair.
            let _ = ManuallyDrop::new((
                self.funding.take(),
                std::mem::take(&mut self.readers),
                self.graph.producers.clone(),
            ));
            return;
        }
        unsafe { (self.api.close)(self.pair) };
    }
}

struct Lease {
    ptr: *mut c_void,
    release: unsafe extern "C" fn(*mut c_void),
    _reader: PluginCompiledKernel,
}

impl Drop for Lease {
    fn drop(&mut self) {
        unsafe { (self.release)(self.ptr) };
    }
}

impl PluginResidentKv {
    /// Binds a canonical terminal paired append and exact readers for the
    /// entire requested run, through `through_rows` inclusive. Pass the
    /// whole decoder run's limit, not an optimistic prefix of that limit.
    /// At most 16 reader graphs are compiled. On `Ok(None)` select ordinary
    /// execution for the whole run before any resident mutation.
    pub fn compile(
        append: &Graph,
        readers: &[&Graph],
        through_rows: usize,
        library: &PluginLibrary,
        host: Arc<dyn ExecutionProvider>,
    ) -> Result<Option<Self>> {
        append.validate().map_err(|errors| {
            kernel_error(format!(
                "resident KV append graph is invalid: {errors:?}; repair its graph metadata before choosing an execution route"
            ))
        })?;
        let Some(plan) = recognize(append, DataType::Float16) else {
            return Ok(None);
        };
        let [_, heads, capacity, width] = plan.shape;
        let Some(schedule) =
            PrefixSchedule::admit(capacity, plan.rows, through_rows, readers.len())?
        else {
            return Ok(None);
        };
        if !library.device_execution {
            return Ok(None);
        }
        let Some(api) = resident_kv::load(&library.image)? else {
            return Ok(None);
        };
        let physical = [heads, capacity, width].map(i32::try_from);
        let [Ok(heads), Ok(capacity), Ok(width)] = physical else {
            return Err(kernel_error(
                "resident KV geometry exceeds the v1 descriptor limits; use ordinary buffers",
            ));
        };
        let physical = [heads, capacity, width];
        let mut compiled_readers = Vec::with_capacity(schedule.steps);
        let mut lengths = Vec::with_capacity(schedule.steps);
        for (index, reader) in readers.iter().enumerate() {
            reader.validate().map_err(|errors| {
                kernel_error(format!(
                    "resident KV reader graph {index} is invalid: {errors:?}; repair its graph metadata before choosing an execution route"
                ))
            })?;
            if reader.inputs.iter().chain(&reader.outputs).any(|&id| {
                !reader.value_shape_is_known(id)
                    || reader
                        .value(id)
                        .tensor_shape()
                        .and_then(|dims| as_static_shape(dims))
                        .is_none()
            }) {
                return Ok(None);
            }
            let Some((_, kernel)) = PluginExecutionPlan::compile_resident_reader(
                reader,
                library,
                Arc::clone(&host),
                api,
            )?
            else {
                return Ok(None);
            };
            lengths.push(fp16_prefix_reader_layout(&kernel.shared, physical)?.0);
            compiled_readers.push(kernel);
        }
        if !schedule.covers(&lengths)? {
            return Ok(None);
        }
        let Some(graph) = GraphUpdates::compile(plan, library, Arc::clone(&host))? else {
            return Ok(None);
        };
        Self::open(
            &graph,
            &compiled_readers.iter().collect::<Vec<_>>(),
            physical,
        )
    }

    /// Preflights the exact next reader before submitting either write. A
    /// declined submission returns an error with the existing prefix intact;
    /// it does not switch execution modes. After an unproven submission,
    /// neither this pair nor its cache may be reused.
    pub fn step(
        &mut self,
        position: (ValueId, &[i64]),
        sources: [(ValueId, &[u8]); 2],
        visibility: ResidentVisibility<'_>,
        query: &[u8],
    ) -> Result<Vec<u8>> {
        let current = self.committed_rows()?;
        let index = current as usize / self.graph.plan.rows;
        let reader = self.readers.get(index).cloned().ok_or_else(|| {
            kernel_error("resident KV run exhausted its admitted prefix lengths; start a new run using ordinary execution for a longer horizon")
        })?;
        let (rows, query_bytes) = fp16_prefix_reader_layout(&reader.shared, self.physical)?;
        let mask = visibility.prefix(rows as usize, self.physical[1] as usize)?;
        if query.len() != query_bytes {
            return Err(kernel_error(format!(
                "resident KV step at prefix {rows} expects {query_bytes} query bytes; got {}",
                query.len()
            )));
        }
        if !self.append(position, sources)? {
            return Err(kernel_error(
                "resident KV provider declined before submitting the append; retry the same step after addressing the provider diagnostic",
            ));
        }
        let result = self.attend(&reader, mask, query);
        if result.is_err() {
            // The write committed. Do not skip this failed read and advance
            // the decoder again, even if the read failed before dispatch.
            self.committed = None;
        }
        result
    }

    fn committed_rows(&self) -> Result<i32> {
        self.committed.ok_or_else(|| {
            kernel_error("resident KV pair is unavailable; restart the run rather than reusing either backing cache")
        })
    }

    fn append(
        &mut self,
        position: (ValueId, &[i64]),
        sources: [(ValueId, &[u8]); 2],
    ) -> Result<bool> {
        self.append_with(position, sources, || Ok(()))
    }

    #[cfg(test)]
    fn read(&mut self, reader_index: usize, mask: &[u8], query: &[u8]) -> Result<Vec<u8>> {
        let reader = self.readers.get(reader_index).cloned().ok_or_else(|| {
            kernel_error(format!(
                "resident KV reader index {reader_index} is not registered"
            ))
        })?;
        self.attend(&reader, mask, query)
    }

    fn open(
        graph: &GraphUpdates,
        readers: &[&PluginCompiledKernel],
        physical: [i32; 3],
    ) -> Result<Option<Self>> {
        let Some(attention) = readers.first() else {
            return Ok(None);
        };
        let runtime = &attention.shared.runtime;
        let Some(device) = &runtime.device else {
            return Ok(None);
        };
        let Some(api) = resident_kv::load(&runtime.lib)? else {
            return Ok(None);
        };
        let [heads, capacity, width] = physical;
        if graph.plan.shape != [1, heads as usize, capacity as usize, width as usize] {
            return Err(kernel_error(
                "resident KV producer geometry must match the requested physical pair",
            ));
        }
        if graph
            .producers
            .iter()
            .chain(readers.iter().copied())
            .any(|kernel| !fp16_fixture_same_device(&attention.shared, &kernel.shared))
        {
            return Ok(None);
        }
        let specs = readers
            .iter()
            .map(|reader| {
                fp16_prefix_reader_layout(&reader.shared, physical)
                    .map(|(rows, _)| Reader::prefix(reader.shared.info, rows))
            })
            .collect::<Result<Vec<_>>>()?;
        let binding = Binding {
            struct_size: size_of::<Binding>() as u32,
            memory: device.info,
            key_producer: graph.producers[0].shared.info,
            value_producer: graph.producers[1].shared.info,
            key_output: 0,
            value_output: 0,
            heads,
            capacity,
            width,
            append_rows: i32::try_from(graph.plan.rows)
                .map_err(|_| kernel_error("append exceeds supported row count"))?,
            readers: specs.as_ptr(),
            reader_count: specs.len(),
        };
        let Some(domain) = &attention.shared.resource_domain else {
            return Ok(None);
        };
        let mut tier = u32::MAX;
        let mut index = u32::MAX;
        match unsafe { (api.funding_source)(&binding, &mut tier, &mut index) } {
            0 => return Ok(None),
            1 => {}
            status => {
                return Err(kernel_error(format!(
                    "resident KV SDK funding proof returned status {status}; use ordinary buffers or update the plugin"
                )));
            }
        }
        let tier = match tier {
            0 => Tier::Device,
            1 => Tier::Host,
            _ => {
                return Err(kernel_error(format!(
                    "resident KV SDK reported invalid physical funding tier {tier}; update the plugin"
                )));
            }
        };
        let source = DeviceKey { tier, index };
        if !domain.has_funding(source)? {
            return Ok(None);
        }
        let bytes = checked_expected_bytes(DataType::Float16, &graph.plan.shape)
            .and_then(|bytes| bytes.checked_mul(2))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| {
                kernel_error(
                    "resident KV pair capacity overflows byte accounting; reduce cache capacity",
                )
            })?;
        let Some(funding) = domain
            .funding(source)?
            .try_reserve(ResourceClass::KvCache, bytes)?
        else {
            return Ok(None);
        };
        let mut pair = ptr::null_mut();
        match unsafe { (api.open)(&binding, &mut pair) } {
            0 if pair.is_null() => Ok(None),
            1 if !pair.is_null() => Ok(Some(Self {
                pair,
                api,
                graph: graph.clone(),
                readers: readers.iter().map(|r| (*r).clone()).collect(),
                physical,
                committed: Some(0),
                funding: Some(funding),
                uncertain: false,
            })),
            status => {
                if !pair.is_null() {
                    // Bad provider contract: a live handle might own the
                    // allocation. Unknown ownership cannot refund its grant.
                    let _ = ManuallyDrop::new((
                        funding,
                        readers.iter().map(|r| (*r).clone()).collect::<Vec<_>>(),
                        graph.producers.clone(),
                    ));
                }
                Err(kernel_error(format!(
                    "resident KV SDK rejected allocation or returned an invalid pair (status {status}); update the plugin before enabling resident KV"
                )))
            }
        }
    }

    fn append_with(
        &mut self,
        position: (ValueId, &[i64]),
        sources: [(ValueId, &[u8]); 2],
        before_append: impl FnOnce() -> Result<()>,
    ) -> Result<bool> {
        let committed = self.committed_rows()?;
        let [heads, capacity, width] = self.physical;
        let plan = &self.graph.plan;
        if sources.each_ref().map(|source| source.0) != plan.sources {
            return Err(kernel_error(
                "bind the exact compiled FP16 update ports and the prefix owner's registered device geometry",
            ));
        }
        let rows = i32::try_from(plan.rows)
            .ok()
            .filter(|&rows| rows > 0 && rows <= capacity - committed)
            .ok_or_else(|| kernel_error("the FP16 append exceeds the reserved prefix capacity"))?;
        let end = committed + rows;
        if position.0 != plan.position
            || position.1.len() != plan.rows
            || !position
                .1
                .iter()
                .copied()
                .eq((committed..end).map(i64::from))
        {
            return Err(kernel_error(
                "bind the shared graph position port with every contiguous position at the committed cursor",
            ));
        }
        let shape = [1, heads as usize, plan.rows, width as usize];
        let prepare = |index: usize| {
            let (port, bytes) = sources[index];
            let source_dtype = plan.updates[index]
                .value(port)
                .tensor_dtype()
                .ok_or_else(|| {
                    kernel_error(format!(
                        "producer source {port:?} has no proven input dtype"
                    ))
                })?;
            prepare_fp16_prefix_producer(
                &self.graph.producers[index].shared,
                port,
                source_dtype,
                shape,
                bytes,
            )
        };
        let key = prepare(0)?;
        let value = prepare(1)?;
        let mut status = None;
        let produced = key.run(|key| {
            value.run(|value| {
                before_append()?;
                let result = unsafe {
                    (self.api.append)(
                        self.pair,
                        committed,
                        ort_api(),
                        ptr::from_ref(key).cast(),
                        ptr::from_ref(value).cast(),
                    )
                };
                status = Some(result);
                match result {
                    0 | 1 => Ok(()),
                    _ => Err(kernel_error(format!(
                        "FP16 paired commit status {result} cannot prove the append; both owners are quarantined"
                    ))),
                }
            })
        });
        if status.is_some_and(|result| !matches!(result, 0 | 1)) {
            self.committed = None;
            self.uncertain = true;
        }
        produced?;
        match status {
            Some(0) => Ok(false),
            Some(1) => {
                self.committed = Some(end);
                Ok(true)
            }
            _ => Err(kernel_error(
                "the compiled FP16 producers did not finish the paired append",
            )),
        }
    }

    fn acquire(&self, reader: &PluginCompiledKernel, rows: i32) -> Result<[Lease; 2]> {
        if self.committed != Some(rows) || rows <= 0 {
            return Err(kernel_error("bind exactly the committed whole FP16 prefix"));
        }
        let mut handles = [ptr::null_mut(); 2];
        let status = unsafe {
            (self.api.acquire)(self.pair, reader.shared.info, rows, handles.as_mut_ptr())
        };
        if status != 0 || handles[0] == handles[1] || handles.iter().any(|handle| handle.is_null())
        {
            if !handles[0].is_null() {
                unsafe { (self.api.release)(handles[0]) };
            }
            if !handles[1].is_null() && handles[1] != handles[0] {
                unsafe { (self.api.release)(handles[1]) };
            }
            return Err(kernel_error(
                "provider refused the committed FP16 K/V leases",
            ));
        }
        Ok(handles.map(|ptr| Lease {
            ptr,
            release: self.api.release,
            _reader: reader.clone(),
        }))
    }

    fn attend(
        &mut self,
        attention: &PluginCompiledKernel,
        mask: &[u8],
        query: &[u8],
    ) -> Result<Vec<u8>> {
        let rows = i32::try_from(mask.len())
            .map_err(|_| kernel_error("bind a visibility mask fitting the committed prefix"))?;
        let leases = self.acquire(attention, rows)?.map(Rc::new);
        self.read_leased(attention, (mask, query), leases, false)
    }

    fn read_leased(
        &mut self,
        attention: &PluginCompiledKernel,
        (mask, query): (&[u8], &[u8]),
        leases: [Rc<Lease>; 2],
        lose_readback: bool,
    ) -> Result<Vec<u8>> {
        if !self
            .readers
            .iter()
            .any(|reader| std::sync::Arc::ptr_eq(&reader.shared, &attention.shared))
            || usize::try_from(fp16_prefix_reader_layout(&attention.shared, self.physical)?.0)
                != Ok(mask.len())
        {
            return Err(kernel_error(format!(
                "bind a compiled Attention reader for {} visible positions on the prefix owner's registered device",
                mask.len(),
            )));
        }
        let bind = self.api.bind;
        let unbind = self.api.unbind;
        let info = attention.shared.info;
        let make_binding = |lease: Rc<Lease>, index| {
            IntervalFixtureInput::Device(Box::new(move |token| {
                if unsafe { bind(lease.ptr, info, index, token) } != 0 {
                    return Err(kernel_error(
                        "could not bind the FP16 prefix to the compiled K/V port",
                    ));
                }
                Ok(IntervalFixtureUnbind(
                    Box::new(move || unsafe { unbind() }),
                    Some(Box::new(lease)),
                ))
            }))
        };
        let [key, value] = leases;
        let inputs = vec![
            make_binding(key, 0),
            make_binding(value, 1),
            IntervalFixtureInput::Host(mask),
            IntervalFixtureInput::Host(query),
        ];
        let result = read_interval_fixture_inputs(&attention.shared, inputs, || {
            if lose_readback {
                return Err(kernel_error("injected FP16 reader failure before readback"));
            }
            Ok(())
        });
        if result.is_err() && fixture_is_quarantined(&attention.shared) {
            self.committed = None;
            self.uncertain = true;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    type Prefix = PluginResidentKv;
    use crate::abi::host::{
        resident_append_fixture::{mixed_paired_scatter_graph, paired_scatter_graph},
        tests::{funded_interval_fixture_provider, interval_fixture_provider},
    };
    use onnx_runtime_ir::{Attribute, Node, NodeId, static_shape};
    use onnx_runtime_memory_governor::MemoryGovernor;
    use std::path::Path;

    struct PublicationStage {
        pair: Prefix,
        scope: Arc<crate::resources::ExecutionResources>,
        reader: PluginCompiledKernel,
    }

    struct PublicationBarrier {
        committed: i64,
        stages: Option<[PublicationStage; 2]>,
    }

    #[derive(Debug, PartialEq, Eq)]
    enum PublicationError {
        Disabled,
        InvalidInput(usize),
        Append(usize),
        Read(usize),
    }

    type ScopedRead<'a, const N: usize> = dyn Fn(
            &mut Prefix,
            &PluginCompiledKernel,
            &Arc<crate::resources::ExecutionResources>,
            &[f32; N],
            &[u8],
            &mut [f32; N],
            bool,
        ) -> i32
        + 'a;

    impl PublicationBarrier {
        fn step<const N: usize, const CAP: usize>(
            &mut self,
            read: &ScopedRead<'_, N>,
            query: &[f32; N],
            masks: [&[u8; CAP]; 2],
            sources: [(&[u8], &[u8]); 2],
            lost_join: Option<usize>,
            output: &mut [[f32; N]; 2],
        ) -> std::result::Result<(), PublicationError> {
            let Some(stages) = &mut self.stages else {
                return Err(PublicationError::Disabled);
            };
            let validate_query = |query: &[f32; N]| {
                // The synthetic profile uses bounded Q and V, so both the external
                // Q and the dependent query are far inside the provider's FP32 bound.
                query.iter().all(|&lane| lane.abs() <= 16.0)
            };
            for (index, mask) in masks.iter().enumerate() {
                if mask.iter().any(|&byte| byte > 1) || (index == 0 && !validate_query(query)) {
                    return Err(PublicationError::InvalidInput(index));
                }
            }
            let mut staged = [[f32::NAN; N]; 2];
            let mut advanced = false;
            let result = (|| {
                for (index, stage) in stages.iter_mut().enumerate() {
                    let (before, tail) = staged.split_at_mut(index);
                    let q = before.last().unwrap_or(query);
                    if !validate_query(q) {
                        return Err(PublicationError::InvalidInput(index));
                    }
                    assert_eq!(stage.pair.committed_rows().unwrap() as i64, self.committed);
                    let position = stage.pair.graph.plan.position;
                    let [k, v] = stage.pair.graph.plan.sources;
                    let (key, value) = sources[index];
                    let result = stage
                        .pair
                        .append((position, &[self.committed]), [(k, key), (v, value)]);
                    if stage.pair.uncertain {
                        let _ = ManuallyDrop::new((stage.scope.clone(), stage.reader.clone()));
                    }
                    advanced |=
                        stage.pair.uncertain || stage.pair.committed != Some(self.committed as i32);
                    if !matches!(result, Ok(true)) {
                        return Err(PublicationError::Append(index));
                    }
                    if read(
                        &mut stage.pair,
                        &stage.reader,
                        &stage.scope,
                        q,
                        masks[index],
                        &mut tail[0],
                        lost_join == Some(index),
                    ) != 1
                    {
                        return Err(PublicationError::Read(index));
                    }
                }
                Ok(())
            })();
            if result.is_ok() {
                *output = staged;
                self.committed += 1;
            } else if advanced {
                // A logical rollback cannot undo a joined append. Drop the known-complete
                // owners and let each uncertain stage's existing fence retain its own grants.
                self.stages = None;
            }
            result
        }
    }

    fn check_publication_barrier<const D: usize, const N: usize, const CAP: usize>(
        make_stage: impl Fn() -> PublicationStage,
        read: impl Fn(
            &mut Prefix,
            &PluginCompiledKernel,
            &Arc<crate::resources::ExecutionResources>,
            &[f32; N],
            &[u8],
            &mut [f32; N],
            bool,
        ) -> i32,
        books: &onnx_runtime_memory_governor::LedgerGovernor,
        stage_bytes: u64,
    ) {
        use PublicationError::{Append, Disabled, InvalidInput, Read};
        let baseline = books.used(Tier::Host);
        let mut mask = [0u8; CAP];
        mask[0] = 1;
        let mut invalid_mask = mask;
        invalid_mask[CAP - 1] = 2;
        let key = 0.0f32.to_ne_bytes().repeat(2 * D);
        let overflow = 70_000f32.to_ne_bytes().repeat(2 * D);
        let v0 = 0x3c00u16.to_ne_bytes().repeat(2 * D);
        let v1 = 0x4200u16.to_ne_bytes().repeat(2 * D);
        let good = [(&key[..], &v0[..]), (&key[..], &v1[..])];
        let query = [0.25; N];
        let sentinel = [[91.0; N], [92.0; N]];
        for lost_join in [None, Some(1)] {
            let mut run = PublicationBarrier {
                committed: 0,
                stages: Some([make_stage(), make_stage()]),
            };
            assert_eq!(books.used(Tier::Host), baseline + 2 * stage_bytes);
            let mut output = sentinel;
            assert_eq!(
                run.step(
                    &read,
                    &query,
                    [&mask, &invalid_mask],
                    good,
                    None,
                    &mut output
                ),
                Err(InvalidInput(1))
            );
            assert_eq!(run.committed, 0);
            assert_eq!(output, sentinel);
            assert!(
                run.stages
                    .as_ref()
                    .unwrap()
                    .iter()
                    .all(|stage| stage.pair.committed == Some(0))
            );
            run.step(&read, &query, [&mask, &mask], good, None, &mut output)
                .unwrap();
            assert_eq!(run.committed, 1);
            let published = [[2.0; N], [6.0; N]];
            assert_eq!(output, published);

            // Stage one joins a different output, but stage two either refuses its paired
            // write before enqueue (post-Cast overflow) or loses its read join after enqueue.
            mask[0] = 0;
            mask[1] = 1;
            let (sources, error, pinned) = if lost_join.is_none() {
                (
                    [(&key[..], &v1[..]), (&overflow[..], &v1[..])],
                    Append(1),
                    0,
                )
            } else {
                (
                    [(&key[..], &v1[..]), (&key[..], &v0[..])],
                    Read(1),
                    stage_bytes,
                )
            };
            assert_eq!(
                run.step(
                    &read,
                    &query,
                    [&mask, &mask],
                    sources,
                    lost_join,
                    &mut output
                ),
                Err(error)
            );
            assert_eq!(run.committed, 1);
            assert_eq!(output, published);
            assert_eq!(books.used(Tier::Host), baseline + pinned);
            assert_eq!(
                run.step(&read, &query, [&mask, &mask], good, None, &mut output),
                Err(Disabled)
            );
            assert_eq!(output, published);
            drop(run);
            assert_eq!(books.used(Tier::Host), baseline + pinned);
            mask[0] = 1;
            mask[1] = 0;
        }
    }

    #[test]
    #[ignore = "requires the MLX completion-test-probe image and real Metal"]
    fn mlx_runtime_prefix_profile_reuses_one_host_boundary_kernel() {
        check_runtime_prefix_profile(false, false, None);
    }

    #[test]
    #[ignore = "requires a resource-enabled MLX resident-kv,completion-test-probe image and real Metal"]
    fn mlx_direct_prefix_reader_matches_independent_scaled_gqa() {
        assert_eq!(
            std::env::var("ONNXRUNTIME_EP_MLX_DEVICE_TENSORS").as_deref(),
            Ok("1"),
            "enable the real device allocator for the registered append producers"
        );
        check_runtime_prefix_profile(true, false, None);
    }

    #[test]
    #[ignore = "requires the MLX completion-test-probe image and real Metal; run once per Device mode"]
    fn mlx_prefix_reader_exceptional_profile() {
        let mode = std::env::var("ONNXRUNTIME_EP_MLX_DEVICE_TENSORS").unwrap();
        assert!(matches!(mode.as_str(), "0" | "1"));
        check_runtime_prefix_profile(mode == "1", true, None);
    }

    #[test]
    #[ignore = "requires the resource-enabled MLX probe and real Metal; geometry-matched synthetic data"]
    fn mlx_direct_prefix_matches_eager_qwen4_geometry() {
        for flag in [
            "ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE",
            "ONNXRUNTIME_EP_MLX_NO_COMPILE",
            "ONNXRUNTIME_EP_MLX_NO_PREFILL_COMPILE",
        ] {
            assert_eq!(
                std::env::var(flag).as_deref(),
                Ok("1"),
                "{flag} must force eager execution"
            );
        }
        let mode = std::env::var("ONNXRUNTIME_EP_MLX_DEVICE_TENSORS").unwrap();
        assert!(matches!(mode.as_str(), "0" | "1"));
        check_runtime_prefix_profile(mode == "1", false, Some(QwenGeometry::EagerComparison));
    }

    #[derive(Clone, Copy)]
    enum QwenGeometry {
        EagerComparison,
        PublicationBarrier,
        RealStage,
    }

    #[test]
    #[ignore = "requires a real Qwen stage-zero capture and the resource-enabled MLX probe"]
    fn mlx_direct_prefix_replays_real_stage_zero() {
        assert_eq!(
            std::env::var("ONNXRUNTIME_EP_MLX_DEVICE_TENSORS").as_deref(),
            Ok("1")
        );
        check_runtime_prefix_profile(true, false, Some(QwenGeometry::RealStage));
    }

    #[test]
    #[ignore = "requires the resource-enabled MLX probe and real Metal; synthetic two-pair publication"]
    fn mlx_two_pair_decoder_publication_barrier() {
        assert_eq!(
            std::env::var("ONNXRUNTIME_EP_MLX_DEVICE_TENSORS").as_deref(),
            Ok("1")
        );
        assert_eq!(
            std::env::var("ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE").as_deref(),
            Ok("1")
        );
        check_runtime_prefix_profile(true, false, Some(QwenGeometry::PublicationBarrier));
    }

    fn check_runtime_prefix_profile(
        run_owned: bool,
        exceptional: bool,
        geometry: Option<QwenGeometry>,
    ) {
        use crate::{DevicePtr, DevicePtrMut, Kernel, TensorMut, TensorView};
        use onnx_runtime_ir::{DeviceId, Dim, TensorData, WeightRef};

        const WIDTH: usize = 128;
        const CAPACITY: usize = 4;
        const DIRECT_CAPACITY: usize = 5;
        const DIRECT_SCALE: f32 = 0.375;
        const QWEN_CAPACITY: usize = 4096;
        const QWEN_WIDTH: usize = 256;
        const QWEN_Q_HEADS: usize = 16;
        const QWEN_SCALE: f32 = 0.0625;
        let qwen_geometry = geometry.is_some();
        const PATTERNS: [[u8; 5]; 4] = [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 0, 1, 1, 1],
            [0, 0, 0, 0, 1],
        ];
        fn finite_query<const D: usize, const N: usize>() -> [f32; N] {
            std::array::from_fn(|i| {
                if matches!(i % D, 0 | 1 | 33 | 127 | 255) {
                    (i / D + 1) as f32 * if i % D == 33 { -0.5 } else { 0.25 }
                } else {
                    0.0
                }
            })
        }
        fn finite_key<const D: usize>(row: usize, i: usize) -> f32 {
            ((row * 7 + i / D * 3 + i % D * 11) % 17) as f32 * 0.25 - 2.0
        }
        fn finite_value<const D: usize>(row: usize, i: usize) -> (u16, f64) {
            // Exact input encodings and independently decoded result of doubling.
            const TABLE: [(u16, f64); 7] = [
                (0x3c00, 2.0),
                (0x4000, 4.0),
                (0x4200, 6.0),
                (0xbc00, -2.0),
                (0xc000, -4.0),
                (0x3800, 1.0),
                (0x0000, 0.0),
            ];
            TABLE[(row * 3 + i / D * 2 + i % D) % TABLE.len()]
        }
        fn update_bytes<const D: usize>(row: usize) -> (Vec<u8>, Vec<u8>) {
            (
                (0..2 * D)
                    .flat_map(|i| finite_key::<D>(row, i).to_ne_bytes())
                    .collect(),
                (0..2 * D)
                    .flat_map(|i| finite_value::<D>(row, i).0.to_ne_bytes())
                    .collect(),
            )
        }
        type Case = (
            &'static str,
            f32,
            u16,
            (u16, u16),
            [u8; DIRECT_CAPACITY],
            f32,
        );
        fn cases() -> impl Iterator<Item = Case> {
            const INF: f32 = f32::INFINITY;
            const NAN: f32 = f32::NAN;
            [
                ("K +Inf", INF, 0x7c00, (0x4000, 0x4400), [NAN, NAN]),
                ("K -Inf", -INF, 0xfc00, (0x4000, 0x4400), [2.0, 0.0]),
                ("K NaN", NAN, 0x7e00, (0x4000, 0x4400), [NAN, NAN]),
                ("V +Inf", 0.0, 0, (0x7c00, 0x7c00), [INF, INF]),
                ("V -Inf", 0.0, 0, (0xfc00, 0xfc00), [-INF, -INF]),
                ("V NaN", 0.0, 0, (0x7e00, 0x7e00), [NAN, NAN]),
                ("K -Inf + V NaN", -INF, 0xfc00, (0x7e00, 0x7e00), [NAN, NAN]),
                (
                    "K -Inf + V +Inf",
                    -INF,
                    0xfc00,
                    (0x7c00, 0x7c00),
                    [NAN, NAN],
                ),
                ("K overflow", 70_000.0, 0x7c00, (0x4000, 0x4400), [NAN, NAN]),
            ]
            .into_iter()
            .flat_map(|(name, key, key_bits, value, [both, only_special])| {
                [
                    ([1, 1, 0, 0, 0], both),
                    ([1, 0, 0, 0, 0], 2.0),
                    ([0, 1, 0, 0, 0], only_special),
                    ([0, 0, 0, 0, 0], 0.0),
                ]
                .into_iter()
                .map(move |(mask, expected)| (name, key, key_bits, value, mask, expected))
            })
        }
        let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set the proof image path");
        if qwen_geometry && !run_owned {
            use std::fmt::Write;
            let query = finite_query::<QWEN_WIDTH, { QWEN_Q_HEADS * QWEN_WIDTH }>();
            let mut eager = eager_scatter_attention::<
                QWEN_WIDTH,
                { QWEN_Q_HEADS * QWEN_WIDTH },
                QWEN_CAPACITY,
            >(
                &path,
                mixed_paired_scatter_graph([2, QWEN_CAPACITY, QWEN_WIDTH]),
                &query,
            );
            for (row, pattern) in PATTERNS.into_iter().enumerate() {
                let mut visibility = [0u8; QWEN_CAPACITY];
                visibility[..=row].copy_from_slice(&pattern[..=row]);
                let (k, v) = update_bytes::<QWEN_WIDTH>(row);
                let mut line = String::from("NXRT_EAGER_F32 ");
                for lane in eager(row as i64, &k, &v, &visibility) {
                    write!(line, "{:08x}", lane.to_bits()).unwrap();
                }
                println!("{line}");
            }
            return;
        }
        let library = unsafe { PluginLibrary::open(Path::new(&path)).unwrap() };
        let mut graph = Graph::new();
        let opset = if matches!(geometry, Some(QwenGeometry::RealStage)) {
            29
        } else {
            25
        };
        graph.opset_imports.insert(String::new(), opset);
        let heads = if run_owned || exceptional { 2 } else { 1 };
        let capacity = if qwen_geometry {
            QWEN_CAPACITY
        } else if run_owned || exceptional {
            DIRECT_CAPACITY
        } else {
            CAPACITY
        };
        let width = if qwen_geometry { QWEN_WIDTH } else { WIDTH };
        let query_heads = if qwen_geometry {
            QWEN_Q_HEADS
        } else {
            2 * heads
        };
        let q_shape = [1, query_heads, 1, width];
        let kv_shape = [1, heads, capacity, width];
        let mask_shape = [1, 1, 1, capacity];
        let q = graph.create_named_value("q", DataType::Float32, static_shape(q_shape));
        let end = graph.create_named_value("live_rows", DataType::Int64, static_shape([1]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(q_shape));
        let mut literal = |name, value: i64| {
            let id = graph.create_named_value(name, DataType::Int64, static_shape([1]));
            graph.set_initializer(
                id,
                WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    value.to_le_bytes().to_vec(),
                ))),
            );
            id
        };
        let start = literal("start", 0);
        let kv_axis = literal("kv_axis", 2);
        let mask_axis = literal("mask_axis", 3);
        let live = Dim::Symbolic(graph.create_symbol(None));
        let mut runtime_inputs = vec![q, end];
        let mut attention_inputs = vec![Some(q)];
        for (name, source_dtype, cast_dtype, shape, axis, axis_value) in [
            (
                "k",
                DataType::Float16,
                DataType::Float32,
                kv_shape,
                2,
                kv_axis,
            ),
            (
                "v",
                DataType::Float16,
                DataType::Float32,
                kv_shape,
                2,
                kv_axis,
            ),
            (
                "visibility",
                DataType::Bool,
                DataType::Bool,
                mask_shape,
                3,
                mask_axis,
            ),
        ] {
            let source = graph.create_named_value(name, source_dtype, static_shape(shape));
            let mut prefix_shape = static_shape(shape);
            prefix_shape[axis] = live;
            let slice = graph.create_value(source_dtype, prefix_shape.clone());
            let cast = graph.create_value(cast_dtype, prefix_shape);
            graph.insert_node(Node::new(
                NodeId(0),
                "Slice",
                [source, start, end, axis_value].map(Some).to_vec(),
                vec![slice],
            ));
            let mut cast_node = Node::new(NodeId(0), "Cast", vec![Some(slice)], vec![cast]);
            cast_node
                .attributes
                .insert("to".into(), Attribute::Int(i64::from(cast_dtype.to_onnx())));
            graph.insert_node(cast_node);
            runtime_inputs.push(source);
            attention_inputs.push(Some(cast));
        }
        graph.set_inputs(runtime_inputs.clone());
        graph.set_outputs(vec![y]);
        let mut attention = Node::new(NodeId(0), "Attention", attention_inputs, vec![y]);
        if !qwen_geometry {
            attention
                .attributes
                .insert("softmax_precision".into(), Attribute::Int(1));
        }
        attention.attributes.insert(
            "scale".into(),
            Attribute::Float(if qwen_geometry {
                QWEN_SCALE
            } else if run_owned || exceptional {
                DIRECT_SCALE
            } else {
                1.0
            }),
        );
        graph.insert_node(attention);
        graph.validate().unwrap();
        let mut uint8 = graph.clone();
        let mask_slice = NodeId(4);
        let mask_source = runtime_inputs[4];
        let mask_prefix = uint8.node(mask_slice).outputs[0].unwrap();
        uint8.value_mut(mask_source).dtype = DataType::Uint8;
        uint8.value_mut(mask_prefix).dtype = DataType::Uint8;
        uint8.validate().unwrap();
        let mut split_uint8 = uint8.clone();
        let split_end =
            split_uint8.create_named_value("other_live_rows", DataType::Int64, static_shape([1]));
        split_uint8.add_input(split_end);
        split_uint8.replace_input(mask_slice, 2, Some(split_end));
        if run_owned {
            let [q, end, k, v, visibility] = runtime_inputs[..] else {
                unreachable!("owned fixture has five runtime inputs")
            };
            // Device compilation requires the declared order to be the
            // complete claim's first-use order, not the Host control's order.
            uint8.set_inputs(vec![k, end, v, visibility, q]);
            split_uint8.set_inputs(vec![k, end, v, visibility, split_end, q]);
            if qwen_geometry {
                check_scoped_owned_read::<QWEN_WIDTH, { QWEN_Q_HEADS * QWEN_WIDTH }, QWEN_CAPACITY>(
                    &path,
                    &uint8,
                    &split_uint8,
                    false,
                    matches!(geometry, Some(QwenGeometry::PublicationBarrier)),
                    matches!(geometry, Some(QwenGeometry::RealStage)),
                );
            } else {
                check_scoped_owned_read::<WIDTH, { 4 * WIDTH }, DIRECT_CAPACITY>(
                    &path,
                    &uint8,
                    &split_uint8,
                    exceptional,
                    false,
                    false,
                );
            }
            return;
        }

        let compile = |graph: &Graph| {
            PluginExecutionPlan::compile_tensor_body(
                graph,
                None,
                &library,
                None,
                "metal",
                interval_fixture_provider(),
            )
            .unwrap()
        };
        if exceptional {
            let (claim, kernel) = compile(&uint8);
            assert_eq!(claim.node_ids.len(), 7);
            let [_, _, k, v, visibility] = runtime_inputs[..] else {
                unreachable!()
            };
            let output_strides = [4 * WIDTH as i64, WIDTH as i64, WIDTH as i64, 1];
            let kv_stride = (DIRECT_CAPACITY * WIDTH) as i64;
            let kv_strides = [2 * kv_stride, kv_stride, WIDTH as i64, 1];
            let q_data = [0.25f32; 4 * WIDTH];
            let live = 2i64;
            for (name, _, key_bits, val, mask, expected) in cases() {
                let mut kb = [0u16; 2 * DIRECT_CAPACITY * WIDTH];
                let mut vb = kb;
                for head in 0..2 {
                    let offset = head * DIRECT_CAPACITY * WIDTH;
                    kb[offset + WIDTH..offset + 2 * WIDTH].fill(key_bits);
                    vb[offset..offset + WIDTH].fill(0x4000);
                    vb[offset + WIDTH..offset + 2 * WIDTH].fill(val.1);
                }
                let views = [
                    view(&uint8, q, q_data.as_ptr().cast(), &q_shape, &output_strides),
                    view(&uint8, end, (&raw const live).cast(), &[1], &[1]),
                    view(&uint8, k, kb.as_ptr().cast(), &kv_shape, &kv_strides),
                    view(&uint8, v, vb.as_ptr().cast(), &kv_shape, &kv_strides),
                    view(
                        &uint8,
                        visibility,
                        mask.as_ptr().cast(),
                        &mask_shape,
                        &[5, 5, 5, 1],
                    ),
                ];
                let inputs = claim
                    .input_values
                    .iter()
                    .map(|id| views.iter().find(|(port, _)| port == id).unwrap().1)
                    .collect::<Vec<_>>();
                let mut result = [91.0f32; 4 * WIDTH];
                kernel
                    .execute(
                        &inputs,
                        &mut [TensorMut::new(
                            DevicePtrMut(result.as_mut_ptr().cast()),
                            DataType::Float32,
                            &q_shape,
                            &output_strides,
                            DeviceId::cpu(),
                        )],
                    )
                    .unwrap();
                assert!(
                    result
                        .iter()
                        .all(|&lane| lane == expected || (lane.is_nan() && expected.is_nan())),
                    "eager {name} mask {:?}: expected {expected}, got {:?}",
                    &mask[..2],
                    &result[..4]
                );
            }
            return;
        }
        let (claim, kernel) = compile(&graph);
        assert_eq!(claim.node_ids.len(), 7);
        let check = |kernel: &PluginCompiledKernel| {
            let symbol = unsafe {
                kernel.shared.runtime.lib.library()
                .get::<unsafe extern "C" fn(*const onnx_genai_ort_sys::OrtNodeComputeInfo) -> i32>(
                    b"nxrt_mlx_probe_runtime_prefix_reader_v1\0",
                )
            }
            .unwrap();
            unsafe { symbol(kernel.shared.info) }
        };
        assert_eq!(check(&kernel), 1);
        assert!(kernel.shared.semantic_state.require_stateless().is_err());

        let owned_profile = |kernel: &PluginCompiledKernel| {
            let symbol = unsafe {
                kernel.shared.runtime.lib.library()
                    .get::<unsafe extern "C" fn(*const onnx_genai_ort_sys::OrtNodeComputeInfo) -> i32>(
                        b"nxrt_mlx_probe_owned_prefix_reader_v1\0",
                    )
            }
            .unwrap();
            unsafe { symbol(kernel.shared.info) }
        };
        assert_eq!(owned_profile(&kernel), 0, "Bool remains a Host control");
        let (_, owned) = compile(&uint8);
        assert_eq!(owned_profile(&owned), 1);
        assert!(owned.shared.semantic_state.require_stateless().is_err());

        let mut wrong_start = graph.clone();
        wrong_start.set_initializer(
            start,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                1i64.to_le_bytes().to_vec(),
            ))),
        );
        let (_, invalid) = compile(&wrong_start);
        assert_eq!(check(&invalid), 0);
        let mut split_bounds = graph.clone();
        let split_end =
            split_bounds.create_named_value("other_live_rows", DataType::Int64, static_shape([1]));
        split_bounds.add_input(split_end);
        split_bounds.replace_input(NodeId(2), 2, Some(split_end));
        let (_, invalid) = compile(&split_bounds);
        assert_eq!(check(&invalid), 0);
        let (_, invalid) = compile(&split_uint8);
        assert_eq!(owned_profile(&invalid), 0);

        let [k, v, visibility] = runtime_inputs[2..] else {
            unreachable!()
        };
        let keys = [0u16; CAPACITY * WIDTH];
        let values: [u16; CAPACITY * WIDTH] =
            std::array::from_fn(|i| [0x4000, 0x4600, 0x4900, 0x5640][i / WIDTH]);
        let q_bytes = [0.0f32; 2 * WIDTH];
        let device = DeviceId::cpu();
        fn view<'a>(
            graph: &Graph,
            id: ValueId,
            ptr: *const c_void,
            shape: &'a [usize],
            strides: &'a [i64],
        ) -> (ValueId, TensorView<'a>) {
            (
                id,
                TensorView::new(
                    DevicePtr(ptr),
                    graph.value(id).dtype,
                    shape,
                    strides,
                    DeviceId::cpu(),
                ),
            )
        }

        fn eager_scatter_attention<'q, const D: usize, const N: usize, const C: usize>(
            path: &std::ffi::OsStr,
            mut graph: Graph,
            query: &'q [f32; N],
        ) -> impl FnMut(i64, &[u8], &[u8], &[u8; C]) -> [f32; N] + 'q {
            let library = unsafe { PluginLibrary::open(Path::new(path)).unwrap() };
            graph.opset_imports.insert(String::new(), 25);
            let [position, kh, k_update, vh, v_update] = graph.inputs[..] else {
                unreachable!()
            };
            let [kp, vp] = graph.outputs[..] else {
                unreachable!()
            };
            let q_shape = [1, N / D, 1, D];
            let kv_shape = [1, 2, C, D];
            let mask_shape = [1, 1, 1, C];
            let q = graph.create_named_value("q", DataType::Float32, static_shape(q_shape));
            let mask =
                graph.create_named_value("visibility", DataType::Bool, static_shape(mask_shape));
            let y = graph.create_named_value("y", DataType::Float32, static_shape(q_shape));
            graph.add_input(q);
            graph.add_input(mask);
            graph.add_output(y);
            let mut casts = Vec::new();
            for present in [kp, vp] {
                let f32_present = graph.create_value(DataType::Float32, static_shape(kv_shape));
                let mut cast = Node::new(NodeId(0), "Cast", vec![Some(present)], vec![f32_present]);
                cast.attributes.insert("to".into(), Attribute::Int(1));
                graph.insert_node(cast);
                casts.push(Some(f32_present));
            }
            let mut attention = Node::new(
                NodeId(0),
                "Attention",
                vec![Some(q), casts[0], casts[1], Some(mask)],
                vec![y],
            );
            attention
                .attributes
                .insert("scale".into(), Attribute::Float(QWEN_SCALE));
            graph.insert_node(attention);
            graph.validate().unwrap();
            let (claim, kernel) = PluginExecutionPlan::compile_tensor_body(
                &graph,
                None,
                &library,
                None,
                "metal",
                interval_fixture_provider(),
            )
            .unwrap();
            assert_eq!(
                claim.node_ids.len(),
                12,
                "no fallback for the original Scatter/Cast/Attention body"
            );
            assert_eq!(claim.output_values, [kp, vp, y]);
            let mut history = [vec![0x4000u16; 2 * C * D], vec![0x5400u16; 2 * C * D]];
            let mut present = [vec![0u16; 2 * C * D], vec![0u16; 2 * C * D]];
            move |row, k, v, visibility| {
                let kv_strides = [(2 * C * D) as i64, (C * D) as i64, D as i64, 1];
                let query_strides = [N as i64, D as i64, D as i64, 1];
                let update_shape = [1, 2, 1, D];
                let update_strides = [(2 * D) as i64, D as i64, D as i64, 1];
                let mask_strides = [C as i64, C as i64, C as i64, 1];
                let views = [
                    view(&graph, position, (&raw const row).cast(), &[1, 1], &[1, 1]),
                    view(
                        &graph,
                        kh,
                        history[0].as_ptr().cast(),
                        &kv_shape,
                        &kv_strides,
                    ),
                    view(
                        &graph,
                        vh,
                        history[1].as_ptr().cast(),
                        &kv_shape,
                        &kv_strides,
                    ),
                    view(
                        &graph,
                        k_update,
                        k.as_ptr().cast(),
                        &update_shape,
                        &update_strides,
                    ),
                    view(
                        &graph,
                        v_update,
                        v.as_ptr().cast(),
                        &update_shape,
                        &update_strides,
                    ),
                    view(&graph, q, query.as_ptr().cast(), &q_shape, &query_strides),
                    view(
                        &graph,
                        mask,
                        visibility.as_ptr().cast(),
                        &mask_shape,
                        &mask_strides,
                    ),
                ];
                let inputs = claim
                    .input_values
                    .iter()
                    .map(|id| views.iter().find(|(port, _)| port == id).unwrap().1)
                    .collect::<Vec<_>>();
                let mut y = [f32::NAN; N];
                let [kp, vp] = &mut present;
                let mut outputs = [
                    TensorMut::new(
                        DevicePtrMut(kp.as_mut_ptr().cast()),
                        DataType::Float16,
                        &kv_shape,
                        &kv_strides,
                        DeviceId::cpu(),
                    ),
                    TensorMut::new(
                        DevicePtrMut(vp.as_mut_ptr().cast()),
                        DataType::Float16,
                        &kv_shape,
                        &kv_strides,
                        DeviceId::cpu(),
                    ),
                    TensorMut::new(
                        DevicePtrMut(y.as_mut_ptr().cast()),
                        DataType::Float32,
                        &q_shape,
                        &query_strides,
                        DeviceId::cpu(),
                    ),
                ];
                kernel.execute(&inputs, &mut outputs).unwrap();
                std::mem::swap(&mut history, &mut present);
                y
            }
        }

        fn check_scoped_owned_read<const WIDTH: usize, const OUTPUT: usize, const CAP: usize>(
            path: &std::ffi::OsStr,
            reader_graph: &Graph,
            split_bounds: &Graph,
            exceptional: bool,
            barrier: bool,
            real_stage: bool,
        ) {
            use crate::{CapacityRange, resources::ExecutionResources};
            use onnx_genai_ort_sys::{OrtKernelContext, OrtNodeComputeInfo};
            use std::ffi::c_void;

            const HEADS: usize = 2;

            #[repr(C)]
            struct Request {
                query: *const u8,
                query_bytes: usize,
                mask: *const u8,
                mask_bytes: usize,
                output: *mut u8,
                output_bytes: usize,
                lose_join: bool,
            }
            type Seal = unsafe extern "C" fn(*mut c_void, *const OrtNodeComputeInfo) -> i32;
            type Read = unsafe extern "C" fn(
                *mut c_void,
                *const OrtNodeComputeInfo,
                *mut OrtKernelContext,
                *const Request,
            ) -> i32;
            let library = unsafe {
                PluginLibrary::open(Path::new(path))
                    .unwrap()
                    .with_device_execution()
            };
            let (host, books) = funded_interval_fixture_provider(24 * 1024 * 1024);
            let compile = |graph: &Graph| {
                PluginExecutionPlan::compile_resident_body(graph, &library, Arc::clone(&host))
                    .unwrap()
                    .expect("compile the Uint8 eager reader on the registered device")
                    .1
            };
            let reader = compile(reader_graph);
            let foreign = compile(reader_graph);
            let invalid = compile(split_bounds);
            assert_ne!(foreign.shared.info, reader.shared.info);
            assert!(reader.shared.semantic_state.require_stateless().is_err());
            let module = reader.shared.runtime.lib.library();
            let seal =
                unsafe { module.get::<Seal>(b"nxrt_mlx_probe_seal_owned_prefix_v1\0") }.unwrap();
            let read =
                unsafe { module.get::<Read>(b"nxrt_mlx_probe_read_owned_prefix_v1\0") }.unwrap();
            let capture = real_stage.then(|| {
                std::path::PathBuf::from(
                    std::env::var_os("NXRT_RESIDENT_STAGE_CAPTURE")
                        .expect("set NXRT_RESIDENT_STAGE_CAPTURE to a completed Host capture"),
                )
            });
            let append = if let Some(capture) = &capture {
                onnx_runtime_loader::load_model_ir(
                    capture.join("append.onnx"),
                    &onnx_runtime_loader::OnnxLoadLimits::default(),
                )
                .expect("reload the original extracted append; do not substitute fixture producers")
            } else {
                mixed_paired_scatter_graph([HEADS, CAP, WIDTH])
            };
            let domain = host.resource_domain().unwrap().clone();
            let funding = domain.funding(DeviceKey::HOST).unwrap();
            const STEP_BYTES: u64 = 1024 * 1024;
            let arena =
                crate::abi::native_arena::NativeArenaFactory::load(Path::new(path)).unwrap();
            let make_resources = || {
                let scope = arena
                    .prepare_scope(
                        &funding,
                        ResourceClass::StepWorkspace,
                        CapacityRange::exact(STEP_BYTES),
                    )
                    .unwrap();
                Arc::new(ExecutionResources::new(domain.clone(), vec![scope]).unwrap())
            };
            let (static_reader, _) = attention_reader(&library, [HEADS, 1, WIDTH]);
            let open = || {
                Prefix::compile(&append, &[&static_reader], 1, &library, Arc::clone(&host))
                    .unwrap()
                    .expect("open the funded mixed producer pair")
            };
            let invoke_scoped = |pair: &mut Prefix,
                                 kernel: &PluginCompiledKernel,
                                 resources: &Arc<ExecutionResources>,
                                 query: &[f32; OUTPUT],
                                 mask: &[u8],
                                 output: &mut [f32; OUTPUT],
                                 lose_join| {
                let mut context = super::super::HostKernelContext::resource_only(
                    resources,
                    &kernel.shared.runtime.lib,
                );
                let request = Request {
                    query: query.as_ptr().cast(),
                    query_bytes: size_of_val(query),
                    mask: mask.as_ptr(),
                    mask_bytes: mask.len(),
                    output: output.as_mut_ptr().cast(),
                    output_bytes: size_of_val(output),
                    lose_join,
                };
                let status = unsafe {
                    read(
                        pair.pair,
                        kernel.shared.info,
                        (&raw mut context).cast(),
                        &request,
                    )
                };
                if !matches!(status, 0 | 1) && !pair.uncertain {
                    pair.uncertain = true;
                    pair.committed = None;
                    // Keep the resource grants and compiled reader, not the
                    // borrowed call context or any request descriptors.
                    let _ = ManuallyDrop::new((Arc::clone(resources), kernel.clone()));
                }
                status
            };
            let pair_bytes = (2 * HEADS * CAP * WIDTH * 2) as u64;
            if barrier {
                let make_stage = || {
                    let (pair, scope, reader) = (open(), make_resources(), compile(reader_graph));
                    assert!(fp16_fixture_same_device(
                        &pair.readers[0].shared,
                        &reader.shared
                    ));
                    assert_eq!(unsafe { seal(pair.pair, reader.shared.info) }, 1);
                    PublicationStage {
                        pair,
                        scope,
                        reader,
                    }
                };
                check_publication_barrier::<WIDTH, OUTPUT, CAP>(
                    make_stage,
                    invoke_scoped,
                    &books,
                    pair_bytes + STEP_BYTES,
                );
                return;
            }
            let resources = make_resources();
            let baseline = books.used(Tier::Host);
            let mut pair = open();
            assert!(fp16_fixture_same_device(
                &pair.readers[0].shared,
                &reader.shared
            ));
            assert_eq!(books.used(Tier::Host), baseline + pair_bytes);
            assert_eq!(unsafe { seal(pair.pair, invalid.shared.info) }, 0);
            if CAP == QWEN_CAPACITY {
                let mut fp16_precision = reader_graph.clone();
                fp16_precision
                    .node_mut(NodeId(6))
                    .attributes
                    .insert("softmax_precision".into(), Attribute::Int(10));
                let candidate = compile(&fp16_precision);
                assert_eq!(unsafe { seal(pair.pair, candidate.shared.info) }, 0);
            }
            if real_stage {
                let mut unaudited_import = reader_graph.clone();
                unaudited_import.node_mut(NodeId(6)).version = Some(28);
                let candidate = compile(&unaudited_import);
                assert_eq!(
                    unsafe { seal(pair.pair, candidate.shared.info) },
                    0,
                    "another import selecting schema 25 is not independently attested"
                );
            }
            assert_eq!(unsafe { seal(pair.pair, reader.shared.info) }, 1);
            if let Some(capture) = capture {
                let raw = |name| std::fs::read(capture.join(name)).unwrap();
                let floats = |name| -> [f32; OUTPUT] {
                    let bytes = raw(name);
                    assert_eq!(bytes.len(), OUTPUT * size_of::<f32>());
                    std::array::from_fn(|i| {
                        f32::from_ne_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
                    })
                };
                let query = floats("query.bin");
                let eager = floats("eager.bin");
                let visibility = raw("visibility.bin");
                assert_eq!(visibility.len(), CAP);
                assert_eq!(visibility[0], 1);
                assert!(visibility[1..].iter().all(|&lane| lane == 0));
                let [key, value] = pair.graph.plan.sources;
                let position = pair.graph.plan.position;
                let key_bytes = raw("key.bin");
                let value_bytes = raw("value.bin");
                assert_eq!(pair.committed_rows().unwrap(), 0);
                assert!(
                    pair.append((position, &[0]), [(key, &key_bytes), (value, &value_bytes)])
                        .expect(
                            "run both original compiled update producers and join the paired write"
                        )
                );
                assert_eq!(pair.committed_rows().unwrap(), 1);
                let mut out = [f32::NAN; OUTPUT];
                assert_eq!(
                    invoke_scoped(
                        &mut pair,
                        &reader,
                        &resources,
                        &query,
                        &visibility,
                        &mut out,
                        false
                    ),
                    1,
                    "real query and visibility must complete on the pair's original FP16 backing"
                );
                let mut max_abs = 0.0f32;
                for (index, (resident, eager)) in out.into_iter().zip(eager).enumerate() {
                    let delta = (resident - eager).abs();
                    assert!(
                        resident.is_finite()
                            && eager.is_finite()
                            && delta <= 1e-5 + 1e-5 * resident.abs().max(eager.abs()),
                        "real stage-zero output lane {index}: direct={resident}, eager={eager}, absolute delta={delta}"
                    );
                    max_abs = max_abs.max(delta);
                }
                println!(
                    "real stage-zero: compared {OUTPUT} lanes, max_abs={max_abs:e}, pair_bytes={pair_bytes}, committed=1"
                );
                drop(pair);
                assert_eq!(books.used(Tier::Host), baseline);
                return;
            }
            let query = if exceptional {
                [0.25; OUTPUT]
            } else {
                finite_query::<WIDTH, OUTPUT>()
            };
            let mut output = [91.0f32; OUTPUT];
            let invoke_query = |pair: &mut Prefix,
                                kernel: &PluginCompiledKernel,
                                query: &[f32; OUTPUT],
                                mask: &[u8],
                                output: &mut [f32; OUTPUT],
                                lose_join| {
                invoke_scoped(pair, kernel, &resources, query, mask, output, lose_join)
            };
            let invoke = |pair: &mut Prefix,
                          kernel: &PluginCompiledKernel,
                          mask: &[u8],
                          output: &mut [f32; OUTPUT],
                          lose_join| {
                invoke_query(pair, kernel, &query, mask, output, lose_join)
            };
            if exceptional {
                assert!(pair.committed_rows().is_ok());
                drop(pair);
                for (name, special_key, _, special_value, mask, _) in cases() {
                    let mut pair = open();
                    assert_eq!(unsafe { seal(pair.pair, reader.shared.info) }, 1);
                    let position = pair.graph.plan.position;
                    let [key, value] = pair.graph.plan.sources;
                    let key_bytes = 0.0f32.to_ne_bytes().repeat(HEADS * WIDTH);
                    let value_bytes = 0x3c00u16.to_ne_bytes().repeat(HEADS * WIDTH);
                    assert!(
                        pair.append((position, &[0]), [(key, &key_bytes), (value, &value_bytes)])
                            .unwrap()
                    );
                    assert_eq!(
                        invoke(&mut pair, &reader, &[1, 0, 0, 0, 0], &mut output, false),
                        1
                    );
                    let bad_key = special_key.to_ne_bytes().repeat(HEADS * WIDTH);
                    let bad_value = special_value.0.to_ne_bytes().repeat(HEADS * WIDTH);
                    assert!(
                        !pair
                            .append((position, &[1]), [(key, &bad_key), (value, &bad_value)])
                            .unwrap(),
                        "{name} must be declined before committing FP16 history"
                    );
                    assert_eq!(pair.committed_rows().unwrap(), 1);
                    output.fill(91.0);
                    assert_eq!(invoke(&mut pair, &reader, &mask, &mut output, false), 0);
                    assert_eq!(output, [91.0; OUTPUT]);
                    assert!(
                        pair.append((position, &[1]), [(key, &key_bytes), (value, &value_bytes)])
                            .unwrap()
                    );
                    for rejected in [f32::MAX, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
                        let mut bad_query = query;
                        bad_query[0] = rejected;
                        assert_eq!(
                            invoke_query(&mut pair, &reader, &bad_query, &mask, &mut output, false),
                            0
                        );
                        assert_eq!(output, [91.0; OUTPUT]);
                    }
                    assert_eq!(invoke(&mut pair, &reader, &mask, &mut output, false), 1);
                    assert_eq!(
                        output,
                        [if mask[..2].contains(&1) { 2.0 } else { 0.0 }; OUTPUT]
                    );
                }
                return;
            }
            assert_eq!(invoke(&mut pair, &reader, &[1; CAP], &mut output, false), 0);
            assert_eq!(output, [91.0; OUTPUT]);
            let position = pair.graph.plan.position;
            let [key, value] = pair.graph.plan.sources;
            let eager = (CAP == QWEN_CAPACITY).then(|| {
                // The plugin caches its device mode per process. The oracle needs an
                // actual Bool Host port, not an ordinary Device boundary change.
                let reference = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["abi::host::resident_prefix::tests::mlx_direct_prefix_matches_eager_qwen4_geometry",
                        "--exact", "--ignored", "--nocapture"])
                    .env("ONNXRUNTIME_EP_MLX_DEVICE_TENSORS", "0")
                    .output().unwrap();
                let stdout = String::from_utf8(reference.stdout).unwrap();
                assert!(reference.status.success(), "eager Metal child failed: {}\n{stdout}",
                    String::from_utf8_lossy(&reference.stderr));
                let vectors: Vec<_> = stdout.lines().filter_map(|line| line.strip_prefix("NXRT_EAGER_F32 "))
                    .map(|line| {
                        assert_eq!(line.len(), OUTPUT * 8);
                        (0..OUTPUT).map(|i| f32::from_bits(u32::from_str_radix(&line[i * 8..i * 8 + 8], 16).unwrap()))
                            .collect::<Vec<_>>()
                    }).collect();
                assert_eq!(vectors.len(), PATTERNS.len(), "one captured eager result per append");
                vectors
            });
            for (start, pattern) in PATTERNS.into_iter().enumerate() {
                let mut mask = [0u8; CAP];
                mask[..=start].copy_from_slice(&pattern[..=start]);
                if eager.is_none() {
                    mask[start + 1..DIRECT_CAPACITY].copy_from_slice(&pattern[start + 1..]);
                }
                let (key_bytes, value_bytes) = update_bytes::<WIDTH>(start);
                assert!(
                    pair.append(
                        (position, &[start as i64]),
                        [(key, &key_bytes), (value, &value_bytes)]
                    )
                    .unwrap()
                );
                assert!(
                    !pair
                        .append(
                            (position, &[(start + 1) as i64]),
                            [(key, &key_bytes), (value, &value_bytes)]
                        )
                        .unwrap(),
                    "the sealed read must be joined before the next write"
                );
                let unchanged = output;
                assert_eq!(
                    invoke(&mut pair, &foreign, &[1; CAP], &mut output, false),
                    0
                );
                assert_eq!(
                    invoke(&mut pair, &reader, &mask[..CAP - 1], &mut output, false),
                    0
                );
                assert_eq!(
                    {
                        let mut invalid_mask = mask;
                        invalid_mask[CAP - 1] = 2;
                        invoke(&mut pair, &reader, &invalid_mask, &mut output, false)
                    },
                    0
                );
                assert_eq!(output, unchanged);
                if eager.is_some() {
                    let mut invalid_query = query;
                    invalid_query[OUTPUT - 1] = f32::MAX;
                    assert_eq!(
                        invoke_query(
                            &mut pair,
                            &reader,
                            &invalid_query,
                            &mask,
                            &mut output,
                            false
                        ),
                        0
                    );
                    assert_eq!(output, unchanged);
                }
                assert_eq!(invoke(&mut pair, &reader, &mask, &mut output, false), 1);
                if let Some(reference) = &eager {
                    let reference = &reference[start];
                    let all_masked = !mask.contains(&1);
                    let mut max_abs = 0.0f32;
                    for (i, (&actual, &want)) in output.iter().zip(reference.iter()).enumerate() {
                        let delta = (actual - want).abs();
                        assert!(
                            if all_masked {
                                actual == 0.0 && want == 0.0
                            } else {
                                delta < 3e-5
                            },
                            "eager Scatter/Cast/Attention prefix {}, lane {i}: {actual} vs {want}",
                            start + 1,
                        );
                        max_abs = max_abs.max(delta);
                    }
                    eprintln!(
                        "full-capacity eager vs direct prefix {}: max absolute delta {max_abs:e}",
                        start + 1
                    );
                }
                for (head, observed) in output.chunks_exact(WIDTH).enumerate() {
                    let group = head / (OUTPUT / WIDTH / HEADS);
                    let scores = (0..=start)
                        .filter(|&row| mask[row] != 0)
                        .map(|row| {
                            let dot = (0..WIDTH)
                                .map(|i| {
                                    f64::from(query[head * WIDTH + i])
                                        * f64::from(finite_key::<WIDTH>(row, group * WIDTH + i))
                                })
                                .sum::<f64>();
                            (
                                row,
                                dot * f64::from(if eager.is_some() {
                                    QWEN_SCALE
                                } else {
                                    DIRECT_SCALE
                                }),
                            )
                        })
                        .collect::<Vec<_>>();
                    let max = scores
                        .iter()
                        .map(|&(_, score)| score)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let weights = scores
                        .iter()
                        .map(|&(row, score)| (row, (score - max).exp()))
                        .collect::<Vec<_>>();
                    let total = weights.iter().map(|&(_, weight)| weight).sum::<f64>();
                    for (i, &actual) in observed.iter().enumerate() {
                        let want = if weights.is_empty() {
                            0.0
                        } else {
                            weights
                                .iter()
                                .map(|&(row, weight)| {
                                    weight * finite_value::<WIDTH>(row, group * WIDTH + i).1
                                })
                                .sum::<f64>()
                                / total
                        };
                        assert!(
                            (f64::from(actual) - want).abs() < 2e-5,
                            "prefix {}, query head {head} lane {i}: {actual} vs {want}",
                            start + 1
                        );
                    }
                }
                assert_eq!(books.used(Tier::Host), baseline + pair_bytes);
            }
            let (key_bytes, value_bytes) = update_bytes::<WIDTH>(4);
            if eager.is_some() {
                let overflowed = 70_000f32.to_ne_bytes().repeat(HEADS * WIDTH);
                assert!(
                    !pair
                        .append(
                            (position, &[4]),
                            [(key, &overflowed), (value, &value_bytes)]
                        )
                        .unwrap()
                );
                assert_eq!(pair.committed_rows().unwrap(), 4);
            }
            assert!(
                pair.append((position, &[4]), [(key, &key_bytes), (value, &value_bytes)])
                    .unwrap()
            );
            output.fill(91.0);
            assert_eq!(invoke(&mut pair, &reader, &[1; CAP], &mut output, true), 2);
            assert_eq!(output, [91.0; OUTPUT]);
            assert_eq!(invoke(&mut pair, &reader, &[1; CAP], &mut output, false), 0);
            assert!(pair.committed_rows().is_err());
            assert_eq!(
                unsafe { (pair.api.append)(pair.pair, 5, ort_api(), ptr::null(), ptr::null(),) },
                2,
                "a lost read join also forbids further producer submissions"
            );
            drop(pair);
            drop(resources);
            assert_eq!(books.used(Tier::Host), baseline + pair_bytes);
        }
        for (live, mask, expected) in [
            (1i64, [1u8, 1, 1, 1], 2.0),
            (2, [1, 1, 1, 1], 4.0),
            (3, [1, 0, 1, 1], 6.0),
            (2, [0, 0, 1, 1], 0.0),
            (1, [1, 1, 1, 1], 2.0),
        ] {
            let views = [
                view(
                    &graph,
                    q,
                    q_bytes.as_ptr().cast(),
                    &q_shape,
                    &[2 * WIDTH as i64, WIDTH as i64, WIDTH as i64, 1],
                ),
                view(&graph, end, (&live as *const i64).cast(), &[1], &[1]),
                view(
                    &graph,
                    k,
                    keys.as_ptr().cast(),
                    &kv_shape,
                    &[
                        (CAPACITY * WIDTH) as i64,
                        (CAPACITY * WIDTH) as i64,
                        WIDTH as i64,
                        1,
                    ],
                ),
                view(
                    &graph,
                    v,
                    values.as_ptr().cast(),
                    &kv_shape,
                    &[
                        (CAPACITY * WIDTH) as i64,
                        (CAPACITY * WIDTH) as i64,
                        WIDTH as i64,
                        1,
                    ],
                ),
                view(
                    &graph,
                    visibility,
                    mask.as_ptr().cast(),
                    &mask_shape,
                    &[CAPACITY as i64, CAPACITY as i64, CAPACITY as i64, 1],
                ),
            ];
            let inputs: Vec<_> = claim
                .input_values
                .iter()
                .map(|id| views.iter().find(|(port, _)| port == id).unwrap().1)
                .collect();
            let mut result = [f32::NAN; 2 * WIDTH];
            let mut output = [TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                DataType::Float32,
                &q_shape,
                &[2 * WIDTH as i64, WIDTH as i64, WIDTH as i64, 1],
                device,
            )];
            kernel.execute(&inputs, &mut output).unwrap();
            assert!(
                result.iter().all(|&n| (n - expected).abs() < 1e-5),
                "{live}: {}",
                result[0]
            );
        }
    }

    #[test]
    fn resident_schedule_declines_uncovered_runs_and_rejects_invalid_metadata() {
        assert!(
            PrefixSchedule::admit(4096, 1, 4096, 4096)
                .unwrap()
                .is_none()
        );
        assert!(PrefixSchedule::admit(4096, 2, 3, 2).unwrap().is_none());
        assert!(PrefixSchedule::admit(4096, 2, 6, 2).unwrap().is_none());
        assert!(PrefixSchedule::admit(4, 1, 5, 5).is_err());
        assert!(PrefixSchedule::admit(4, 1, 2, 3).is_err());
        let schedule = PrefixSchedule::admit(4096, 2, 6, 3).unwrap().unwrap();
        assert!(schedule.covers(&[2, 4, 6]).unwrap());
        assert!(!schedule.covers(&[2, 5, 6]).unwrap());
        assert!(schedule.covers(&[2, 2, 6]).is_err());
    }

    #[test]
    fn full_capacity_bool_visibility_requires_an_invisible_suffix() {
        let source = [0, 1, 0, 0];
        let prefix = ResidentVisibility::FullCapacityBool(&source)
            .prefix(2, 4)
            .unwrap();
        assert_eq!(prefix, &[0, 1]);
        assert_eq!(prefix.as_ptr(), source.as_ptr());
        assert!(
            ResidentVisibility::FullCapacityBool(&source[..2])
                .prefix(2, 4)
                .is_err()
        );
        assert!(
            ResidentVisibility::FullCapacityBool(&[0, 2, 0, 0])
                .prefix(2, 4)
                .is_err()
        );
        assert!(
            ResidentVisibility::FullCapacityBool(&[0, 1, 1, 0])
                .prefix(2, 4)
                .is_err()
        );
        assert_eq!(
            ResidentVisibility::Prefix(&[0, 2]).prefix(2, 4).unwrap(),
            &[0, 2]
        );
    }

    #[test]
    #[ignore = "requires NXRT_MLX_PLUGIN_PATH, device tensors and real Metal"]
    fn mlx_native_fp16_whole_prefix_attention() {
        registered_metal_lifecycle(false);
    }

    #[test]
    #[ignore = "requires NXRT_MLX_PLUGIN_PATH built with completion-test-probe and real Metal"]
    fn mlx_native_fp16_whole_prefix_quarantine() {
        registered_metal_lifecycle(true);
    }

    #[test]
    #[ignore = "requires NXRT_MLX_PLUGIN_PATH, device tensors and real Metal"]
    fn mlx_native_runtime_prefix_reader_requires_semantic_audit() {
        use onnx_runtime_ir::{Dim, TensorData, WeightRef};

        const WIDTH: usize = 128;
        const CAPACITY: usize = 4;
        let path =
            std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set the FP16 prefix MLX fixture path");
        let library = unsafe {
            PluginLibrary::open(Path::new(&path))
                .unwrap()
                .with_device_execution()
        };
        let (mut graph, _) = attention_reader(&library, [1, CAPACITY, WIDTH]);
        let end = graph.create_named_value("live_rows", DataType::Int64, static_shape([1]));
        graph.add_input(end);
        let live = Dim::Symbolic(graph.create_symbol(None));
        let original_ports = graph.inputs.clone();
        let initial_value = |g: &mut Graph, number: i64| {
            let port = g.create_value(DataType::Int64, static_shape([1]));
            g.set_initializer(
                port,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Int64, vec![1], number.to_le_bytes().to_vec())
                        .into(),
                ),
            );
            port
        };
        let start = initial_value(&mut graph, 0);
        let kv_axis = initial_value(&mut graph, 2);
        let mask_axis = initial_value(&mut graph, 3);
        let mut varying = Vec::new();
        for (source_index, axis, axis_input) in
            [(0, 2, kv_axis), (1, 2, kv_axis), (2, 3, mask_axis)]
        {
            let input = graph.inputs[source_index];
            let mut shape = graph.value(input).shape.clone();
            shape[axis] = live;
            let slice = graph.create_value(graph.value(input).dtype, shape.clone());
            graph.insert_node(Node::new(
                NodeId(0),
                "Slice",
                [input, start, end, axis_input].map(Some).to_vec(),
                vec![slice],
            ));
            let cast = NodeId(source_index as u32);
            let output = graph.node(cast).outputs[0].unwrap();
            let dtype = graph.value(output).dtype;
            graph.replace_input(cast, 0, Some(slice));
            graph.value_mut(output).set_tensor_facts(dtype, shape);
            varying.extend([(slice, axis), (output, axis)]);
        }
        graph.validate().unwrap();
        let describe_claims = |graph: Graph| {
            let frozen = onnx_runtime_ir::FrozenGraph::build(graph).unwrap();
            let view = frozen.view();
            super::super::super::OrtGraphView::new(&view)
                .query_plugin_capabilities(&library, None, None)
                .unwrap()
        };
        let mut fixed = graph.clone();
        fixed.set_inputs(
            fixed
                .inputs
                .iter()
                .copied()
                .filter(|&id| id != end)
                .collect(),
        );
        fixed.set_initializer(
            end,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], 2i64.to_le_bytes().to_vec()).into(),
            ),
        );
        for (port, axis) in varying {
            let value = fixed.value_mut(port);
            let mut shape = value.shape.clone();
            shape[axis] = Dim::Static(2);
            value.set_tensor_facts(value.dtype, shape);
        }
        fixed.validate().unwrap();
        let runtime = describe_claims(graph.clone());
        let [claim] = runtime.as_slice() else {
            panic!("provider must claim the complete body");
        };
        assert_eq!(claim.node_ids.len(), graph.nodes.len());
        assert_eq!(describe_claims(fixed)[0].node_ids, claim.node_ids);
        let order: Vec<_> = claim
            .input_values
            .iter()
            .copied()
            .filter(|id| !graph.initializers.contains_key(id))
            .collect();
        assert_eq!(order.len(), original_ports.len());
        assert!(original_ports.iter().all(|id| order.contains(id)));
        graph.set_inputs(order.clone());
        let refusal = PluginExecutionPlan::compile_tensor_body(
            &graph,
            None,
            &library,
            None,
            "runtime prefix probe",
            interval_fixture_provider(),
        )
        .err()
        .expect("the pinned provider does not audit a Slice-fed Attention reader");
        assert!(
            refusal
                .to_string()
                .contains("Attention at opset 25 has no stateless semantic audit"),
            "{refusal}"
        );
    }

    #[test]
    #[ignore = "requires NXRT_MLX_PLUGIN_PATH for an older plugin without the SDK"]
    fn mlx_native_fp16_absent_capability_declines() {
        let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set the older plugin path");
        let library = unsafe {
            PluginLibrary::open(Path::new(&path))
                .unwrap()
                .with_device_execution()
        };
        assert!(resident_kv::load(&library.image).unwrap().is_none());
        let graph = paired_scatter_graph(DataType::Float16, [2, 4, 128]);
        assert!(
            Prefix::compile(&graph, &[&graph], 1, &library, interval_fixture_provider())
                .unwrap()
                .is_none()
        );
    }

    fn registered_metal_lifecycle(inject_faults: bool) {
        const HEADS: usize = 2;
        const QUERY_HEADS: usize = 4;
        const WIDTH: usize = 128;
        const PHYSICAL: [i32; 3] = [HEADS as i32, 4, WIDTH as i32];
        const PAIR_BYTES: u64 = 2 * HEADS as u64 * 4 * WIDTH as u64 * 2;
        const ORDINARY_BYTES: u64 = 1024;
        let path =
            std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set the FP16 prefix MLX fixture path");
        let library = unsafe {
            PluginLibrary::open(Path::new(&path))
                .unwrap()
                .with_device_execution()
        };
        let (reader_one, _) = attention_reader(&library, [HEADS, 1, WIDTH]);
        let (reader_two, _) = attention_reader(&library, [HEADS, 2, WIDTH]);
        let readers = [&reader_one, &reader_two];
        let mut graph = mixed_paired_scatter_graph([HEADS, 4, WIDTH]);
        let (host, books) = funded_interval_fixture_provider(2 * PAIR_BYTES + ORDINARY_BYTES);
        let funding = host
            .resource_domain()
            .unwrap()
            .funding(DeviceKey::HOST)
            .unwrap();
        let ordinary_grant = funding
            .reserve(ResourceClass::KvCache, ORDINARY_BYTES)
            .unwrap();
        let ordinary = vec![0u8; ORDINARY_BYTES as usize].into_boxed_slice();
        {
            let competing = funding
                .reserve(ResourceClass::KvCache, PAIR_BYTES + 1)
                .unwrap();
            assert!(
                Prefix::compile(&graph, &readers, 2, &library, Arc::clone(&host))
                    .unwrap()
                    .is_none()
            );
            assert_eq!(books.used(Tier::Host), ORDINARY_BYTES + PAIR_BYTES + 1);
            drop(competing);
        }
        assert!(
            Prefix::compile(&graph, &readers, 2, &library, interval_fixture_provider())
                .unwrap()
                .is_none()
        );
        let mut prefix = Prefix::compile(&graph, &readers, 2, &library, Arc::clone(&host))
            .unwrap()
            .expect("use an opt-in registered FP16 pair");
        assert_eq!(books.used(Tier::Host), ORDINARY_BYTES + PAIR_BYTES);
        let complete = prefix.graph.clone();
        let first_reader = prefix.readers[0].clone();
        let second_reader = prefix.readers[1].clone();
        let long = paired_scatter_graph(DataType::Float16, [HEADS, 4096, WIDTH]);
        assert!(
            Prefix::compile(
                &long,
                &vec![&reader_one; 4096],
                4096,
                &library,
                interval_fixture_provider()
            )
            .unwrap()
            .is_none()
        );
        let (reader_three, _) = attention_reader(&library, [HEADS, 3, WIDTH]);
        let mut dynamic = reader_two.clone();
        dynamic.mark_value_shape_unknown(dynamic.inputs[0]);
        assert!(
            Prefix::compile(
                &graph,
                &[&reader_one, &dynamic],
                2,
                &library,
                interval_fixture_provider()
            )
            .unwrap()
            .is_none()
        );
        let mut malformed = reader_two.clone();
        malformed.remove_node(NodeId(3));
        assert!(matches!(Prefix::compile(
            &graph, &[&reader_one, &malformed], 2, &library, interval_fixture_provider()
        ), Err(error) if error.to_string().contains("reader graph 1 is invalid")));
        assert!(
            Prefix::compile(
                &graph,
                &[&reader_one, &reader_three],
                2,
                &library,
                interval_fixture_provider()
            )
            .unwrap()
            .is_none()
        );
        assert!(
            Prefix::compile(
                &graph,
                &[&reader_one, &reader_one],
                2,
                &library,
                interval_fixture_provider()
            )
            .is_err()
        );
        graph
            .node_mut(NodeId(6))
            .attributes
            .insert("start".into(), Attribute::Int(1));
        assert!(
            Prefix::compile(&graph, &readers, 2, &library, Arc::clone(&host))
                .unwrap()
                .is_none()
        );
        let (position, ports) = (complete.plan.position, complete.plan.sources);
        let compiled_readers = [&first_reader, &second_reader];
        assert!(
            Prefix::open(
                &complete,
                &compiled_readers,
                [PHYSICAL[0], 4, PHYSICAL[2] - 1]
            )
            .is_err()
        );
        assert!(Prefix::open(&complete, &compiled_readers, [1, 4, PHYSICAL[2]]).is_err());
        assert!(Prefix::open(&complete, &compiled_readers, [PHYSICAL[0], 1, PHYSICAL[2]]).is_err());
        let fp16_heads = |words: [u16; 2]| {
            words
                .into_iter()
                .flat_map(|bits| std::iter::repeat_n(bits.to_ne_bytes(), WIDTH))
                .flatten()
                .collect::<Vec<_>>()
        };
        let zero = vec![0; HEADS * WIDTH * size_of::<f32>()];
        let query = [1.0_f32; QUERY_HEADS * WIDTH]
            .map(f32::to_ne_bytes)
            .concat();
        let mut second_key = zero.clone();
        second_key[..4].copy_from_slice(&0.5001_f32.to_ne_bytes());
        second_key[WIDTH * 4..WIDTH * 4 + 4].copy_from_slice(&(-0.5001_f32).to_ne_bytes());
        let first = fp16_heads([0x3c00, 0x4500]); // 1, 5 before Add
        let second = fp16_heads([0x4200, 0x4700]); // 3, 7 before Add
        assert!(
            prepare_fp16_prefix_producer(
                &complete.producers[0].shared,
                ports[0],
                DataType::Float16,
                [1, HEADS, 1, WIDTH],
                &zero
            )
            .is_err(),
            "a compiled FP32 port must not accept an FP16 source contract"
        );
        let first_sources = [(ports[0], zero.as_slice()), (ports[1], first.as_slice())];
        let second_sources = [
            (ports[0], second_key.as_slice()),
            (ports[1], second.as_slice()),
        ];
        let reject_provider_scope = |prefix: &Prefix, rows| {
            let mut handles = [ptr::null_mut(); 2];
            assert_ne!(
                unsafe {
                    (prefix.api.acquire)(
                        prefix.pair,
                        second_reader.shared.info,
                        rows,
                        handles.as_mut_ptr(),
                    )
                },
                0
            );
            assert!(handles.iter().all(|handle| handle.is_null()));
        };
        let check_replay = |bytes: Vec<u8>, mask: &[u8]| {
            assert_eq!(bytes.len(), QUERY_HEADS * WIDTH * 4);
            let read_f32 = |bytes: &[u8], lane: usize| {
                f32::from_ne_bytes(bytes[4 * lane..4 * lane + 4].try_into().unwrap())
            };
            let decode = |bytes: &[u8], lane: usize| {
                let bits = u16::from_ne_bytes(bytes[2 * lane..2 * lane + 2].try_into().unwrap());
                let exponent = i32::from((bits >> 10) & 31);
                assert_ne!(exponent, 31, "nonfinite FP16 at lane {lane}");
                let fraction = f64::from(bits & 1023) / 1024.0;
                let magnitude = if exponent == 0 {
                    fraction * 2.0_f64.powi(-14)
                } else {
                    (1.0 + fraction) * 2.0_f64.powi(exponent - 15)
                };
                if bits >> 15 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            };
            let rows = mask.len();
            // Independently replay the Cast and Add updates, then attend over
            // the live rows. FP16 rounds +/-0.5001 to +/-0.5.
            let mut dense = [[[[0.0; WIDTH]; 4]; HEADS]; 2];
            for (row, sources) in [first_sources, second_sources]
                .iter()
                .take(rows)
                .enumerate()
            {
                for (index, (plane, source)) in dense.iter_mut().zip(sources).enumerate() {
                    for (head, history) in plane.iter_mut().enumerate() {
                        for (lane, dst) in history[row].iter_mut().enumerate() {
                            *dst = if index == 0 {
                                if row == 1 && lane == 0 {
                                    [0.5, -0.5][head]
                                } else {
                                    0.0
                                }
                            } else {
                                2.0 * decode(source.1, head * WIDTH + lane)
                            };
                        }
                    }
                }
            }
            let [keys, values] = dense;
            for head in 0..QUERY_HEADS {
                let kv_head = head / (QUERY_HEADS / HEADS);
                let weights = keys[kv_head][..rows]
                    .iter()
                    .zip(mask)
                    .map(|(key, &visible)| {
                        if visible == 0 {
                            return 0.0;
                        }
                        key.iter()
                            .enumerate()
                            .map(|(lane, key)| {
                                f64::from(read_f32(&query, head * WIDTH + lane)) * key
                            })
                            .sum::<f64>()
                            .exp()
                    })
                    .collect::<Vec<_>>();
                let normalizer = weights.iter().sum::<f64>();
                for lane in 0..WIDTH {
                    let expected = if normalizer == 0.0 {
                        0.0
                    } else {
                        weights
                            .iter()
                            .zip(&values[kv_head])
                            .map(|(weight, value)| weight * value[lane] / normalizer)
                            .sum::<f64>()
                    };
                    let actual = f64::from(read_f32(&bytes, head * WIDTH + lane));
                    assert!(
                        (actual - expected).abs() <= 2e-5,
                        "FP32 head {head} lane {lane} with visibility {mask:?}: {actual}, replay {expected}"
                    );
                }
            }
        };

        assert!(prefix.acquire(&first_reader, 0).is_err());
        assert!(prefix.append((position, &[1]), first_sources).is_err());
        assert!(
            prefix
                .append((position, &[0]), [first_sources[1], first_sources[0]])
                .is_err()
        );
        assert!(
            prefix
                .step(
                    (position, &[0]),
                    first_sources,
                    ResidentVisibility::Prefix(&[1]),
                    &query[..4]
                )
                .is_err()
        );
        assert_eq!(prefix.committed, Some(0));
        check_replay(
            prefix
                .step(
                    (position, &[0]),
                    first_sources,
                    ResidentVisibility::FullCapacityBool(&[1, 0, 0, 0]),
                    &query,
                )
                .unwrap(),
            &[1],
        );
        reject_provider_scope(&prefix, 2);
        {
            let pinned = prefix.acquire(&first_reader, 1).unwrap();
            let unrelated_token = std::ptr::dangling::<u8>().cast();
            assert_ne!(
                unsafe {
                    (prefix.api.bind)(pinned[0].ptr, first_reader.shared.info, 1, unrelated_token)
                },
                0
            );
            assert!(!prefix.append((position, &[1]), second_sources).unwrap());
            assert_eq!(prefix.committed, Some(1));
        }
        for (input, wrong) in [(0, second.as_slice()), (1, second_key.as_slice())] {
            let mut wrong_sources = second_sources;
            wrong_sources[input].1 = wrong;
            let error = prefix.append((position, &[1]), wrong_sources).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("producer source {:?}", ports[input]))
            );
        }
        check_replay(prefix.read(0, &[1], &query).unwrap(), &[1]);
        assert!(
            prefix
                .step(
                    (position, &[1]),
                    second_sources,
                    ResidentVisibility::Prefix(&[1]),
                    &query
                )
                .is_err()
        );
        assert!(
            prefix
                .step(
                    (position, &[1]),
                    second_sources,
                    ResidentVisibility::FullCapacityBool(&[1, 1, 0, 1]),
                    &query
                )
                .is_err()
        );
        assert_eq!(prefix.committed, Some(1));
        check_replay(
            prefix
                .step(
                    (position, &[1]),
                    second_sources,
                    ResidentVisibility::FullCapacityBool(&[1, 1, 0, 0]),
                    &query,
                )
                .unwrap(),
            &[1, 1],
        );
        reject_provider_scope(&prefix, 1);
        reject_provider_scope(&prefix, 4);
        for mask in [[1, 1], [1, 0], [0, 1], [0, 0], [1, 1]] {
            check_replay(prefix.read(1, &mask, &query).unwrap(), &mask);
        }
        assert!(
            prefix
                .step(
                    (position, &[2]),
                    second_sources,
                    ResidentVisibility::Prefix(&[1, 1, 1]),
                    &query
                )
                .unwrap_err()
                .to_string()
                .contains("exhausted")
        );
        assert_eq!(prefix.committed, Some(2));

        let (_, foreign_reader) = attention_reader(&library, [HEADS, 2, WIDTH]);
        assert!(prefix.acquire(&foreign_reader, 2).is_err());
        if !inject_faults {
            drop(prefix);
            assert_eq!(books.used(Tier::Host), ORDINARY_BYTES);
            drop(ordinary);
            drop(ordinary_grant);
            assert_eq!(books.used(Tier::Host), 0);
            return;
        }
        let (_, failed_reader) = attention_reader(&library, [HEADS, 1, WIDTH]);
        let fault_readers = [&first_reader, &failed_reader];
        let mut read_fault_pair = Prefix::open(&complete, &fault_readers, PHYSICAL)
            .unwrap()
            .unwrap();
        assert_eq!(books.used(Tier::Host), ORDINARY_BYTES + 2 * PAIR_BYTES);
        assert!(
            read_fault_pair
                .append((position, &[0]), first_sources)
                .unwrap()
        );
        let leases = read_fault_pair
            .acquire(&failed_reader, 1)
            .unwrap()
            .map(Rc::new);
        let pinned = leases.each_ref().map(Rc::downgrade);
        assert!(
            read_fault_pair
                .read_leased(&failed_reader, (&[1], &query), leases, true)
                .unwrap_err()
                .to_string()
                .contains("before readback")
        );
        assert!(pinned.iter().all(|lease| lease.strong_count() == 1));
        assert!(read_fault_pair.attend(&first_reader, &[1], &query).is_err());
        assert!(
            read_fault_pair
                .append((position, &[1]), second_sources)
                .is_err()
        );
        drop(read_fault_pair);
        assert!(pinned.iter().all(|lease| lease.strong_count() == 1));
        assert_eq!(books.used(Tier::Host), ORDINARY_BYTES + 2 * PAIR_BYTES);
        assert!(
            prefix
                .append_with((position, &[2]), second_sources, || {
                    let lose = unsafe {
                        library.image.library().get::<extern "C" fn()>(
                            b"nxrt_mlx_lose_next_registered_resident_commit_for_test\0",
                        )
                    }
                    .expect("build the registered plugin with completion-test-probe");
                    lose();
                    Ok(())
                })
                .unwrap_err()
                .to_string()
                .contains("quarantined")
        );
        assert!(prefix.acquire(&second_reader, 2).is_err());
        reject_provider_scope(&prefix, 2);
        assert!(prefix.append((position, &[2]), second_sources).is_err());
        drop(prefix);
        drop(ordinary);
        drop(ordinary_grant);
        assert_eq!(books.used(Tier::Host), 2 * PAIR_BYTES);
        assert!(
            funding
                .try_reserve(ResourceClass::KvCache, ORDINARY_BYTES + 1)
                .unwrap()
                .is_none()
        );
    }

    fn attention_reader(
        library: &PluginLibrary,
        [heads, rows, width]: [usize; 3],
    ) -> (Graph, PluginCompiledKernel) {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 25);
        let kv_shape = static_shape([1, heads, rows, width]);
        let query_shape = static_shape([1, 2 * heads, 1, width]);
        let mask_shape = static_shape([1, 1, 1, rows]);
        let k = graph.create_named_value("k", DataType::Float16, kv_shape.clone());
        let v = graph.create_named_value("v", DataType::Float16, kv_shape.clone());
        let raw_mask = graph.create_named_value("visibility", DataType::Uint8, mask_shape.clone());
        let q = graph.create_named_value("q", DataType::Float32, query_shape.clone());
        let y = graph.create_named_value("y", DataType::Float32, query_shape);
        for port in [k, v, raw_mask, q] {
            graph.add_input(port);
        }
        graph.add_output(y);
        let k32 = graph.create_named_value("k32", DataType::Float32, kv_shape.clone());
        let v32 = graph.create_named_value("v32", DataType::Float32, kv_shape);
        let mask = graph.create_named_value("mask", DataType::Bool, mask_shape);
        // Native's numeric device boundary carries the visibility bytes; the
        // ONNX Attention input is Bool, not an additive numeric mask.
        for (id, input, output, to) in [(0, k, k32, 1), (1, v, v32, 1), (2, raw_mask, mask, 9)] {
            let mut cast = Node::new(NodeId(id), "Cast", vec![Some(input)], vec![output]);
            cast.attributes.insert("to".into(), Attribute::Int(to));
            graph.insert_node(cast);
        }
        let mut attention = Node::new(
            NodeId(3),
            "Attention",
            vec![Some(q), Some(k32), Some(v32), Some(mask)],
            vec![y],
        );
        attention
            .attributes
            .insert("scale".into(), Attribute::Float(1.0));
        attention
            .attributes
            .insert("softmax_precision".into(), Attribute::Int(1));
        graph.insert_node(attention);
        let compile = |graph: &Graph| {
            PluginExecutionPlan::compile_resident_reader(
                graph,
                library,
                interval_fixture_provider(),
                resident_kv::load(&library.image).unwrap().unwrap(),
            )
        };
        if rows == 2 {
            let mut causal = graph.clone();
            causal
                .node_mut(NodeId(3))
                .attributes
                .insert("is_causal".into(), Attribute::Int(1));
            assert!(compile(&causal).unwrap().is_none());

            let mut diagnostic = graph.clone();
            let logits = diagnostic.create_named_value(
                "logits",
                DataType::Float32,
                static_shape([1, 2 * heads, 1, rows]),
            );
            let mut node = diagnostic.node(NodeId(3)).clone();
            node.outputs.extend([None, None, Some(logits)]);
            diagnostic.remove_node(NodeId(3));
            diagnostic.insert_node(node);
            diagnostic.add_output(logits);
            assert!(!matches!(compile(&diagnostic), Ok(Some(_))));

            let mut with_past = graph.clone();
            let past = ["past_k", "past_v"].map(|name| {
                let port = with_past.create_named_value(
                    name,
                    DataType::Float32,
                    static_shape([1, heads, 1, width]),
                );
                with_past.add_input(port);
                Some(port)
            });
            let mut node = with_past.node(NodeId(3)).clone();
            node.inputs.extend(past);
            with_past.remove_node(NodeId(3));
            with_past.insert_node(node);
            assert!(!matches!(compile(&with_past), Ok(Some(_))));

            let mut wrong_k_dtype = graph.clone();
            wrong_k_dtype.remove_node(NodeId(0));
            wrong_k_dtype.replace_input(NodeId(3), 1, Some(k));
            assert!(!matches!(compile(&wrong_k_dtype), Ok(Some(_))));
        }
        let (claim, attention) = compile(&graph).unwrap().unwrap();
        assert_eq!(claim.node_ids, [NodeId(0), NodeId(1), NodeId(2), NodeId(3)]);
        assert_eq!(claim.input_values, [k, v, raw_mask, q]);
        (graph, attention)
    }
}
