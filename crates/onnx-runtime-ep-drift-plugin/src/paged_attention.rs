use std::{
    collections::HashSet,
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape, as_static_shape};

use super::{Backend, DeviceGraph, checked_dims, diagnostic, word_buffer::WordInput};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, *const i32, *const i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "com.microsoft" && node.op_type == "PagedAttention" && opset == 1
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift PagedAttention: {reason}"))
}

struct Attributes {
    heads: usize,
    kv_heads: usize,
    value_head: usize,
    scale: f32,
    slot_mapping: bool,
}

impl Attributes {
    fn parse(node: &Node) -> Result<Self> {
        if !(8..=17).contains(&node.inputs.len())
            || node.inputs[..8].iter().any(Option::is_none)
            || !matches!(node.outputs.as_slice(), [Some(_), Some(_), Some(_)])
        {
            return Err(failure(
                "SEPARATE cache requires Q/K/V, both caches, position metadata, and all three outputs",
            ));
        }
        if node
            .inputs
            .iter()
            .enumerate()
            .skip(8)
            .any(|(i, v)| i != 10 && v.is_some())
        {
            return Err(failure(
                "only slot_mapping is supported beyond the eight required inputs",
            ));
        }
        let mut heads = 0;
        let mut kv_heads = 0;
        let mut value_head = 0;
        let mut scale = 0.0;
        for (name, attribute) in &node.attributes {
            let valid_size = || attribute.as_int().and_then(|v| usize::try_from(v).ok());
            match name.as_str() {
                "num_heads" => heads = valid_size().unwrap_or(0),
                "kv_num_heads" => kv_heads = valid_size().unwrap_or(0),
                "v_head_size" => {
                    value_head =
                        valid_size().ok_or_else(|| failure("v_head_size must be nonnegative"))?
                }
                "scale" => {
                    scale = attribute
                        .as_float()
                        .filter(|v| v.is_finite() && *v >= 0.0)
                        .ok_or_else(|| failure("scale must be finite and nonnegative"))?
                }
                "kv_cache_layout" if attribute.as_str() == Some("SEPARATE") => {}
                "do_rotary" | "rotary_interleaved" | "rotary_offset"
                    if attribute.as_int() == Some(0) => {}
                "local_window_size" if attribute.as_int() == Some(-1) => {}
                "softcap" if attribute.as_float() == Some(0.0) => {}
                "k_quant_type" | "v_quant_type" if attribute.as_str() == Some("NONE") => {}
                "k_cache_dtype" | "v_cache_dtype" if attribute.as_str() == Some("") => {}
                _ => {
                    return Err(failure(format_args!(
                        "unsupported or malformed attribute {name}"
                    )));
                }
            }
        }
        if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
            return Err(failure(
                "num_heads must be a positive multiple of kv_num_heads",
            ));
        }
        Ok(Self {
            heads,
            kv_heads,
            value_head,
            scale,
            slot_mapping: node.inputs.get(10).is_some_and(Option::is_some),
        })
    }

    fn storage(&self, types: &[DataType]) -> Result<i32> {
        if !cfg!(target_endian = "little") {
            return Err(failure("packed caches require little-endian storage"));
        }
        let kind = match types.first() {
            Some(DataType::Float16) => 1,
            Some(DataType::BFloat16) => 2,
            _ => return Err(failure("activations and caches must share FP16 or BF16")),
        };
        if types
            .get(..5)
            .is_none_or(|values| values.iter().any(|v| v != &types[0]))
            || types.get(5..8) != Some(&[DataType::Int32; 3])
            || (self.slot_mapping && types.get(10) != Some(&DataType::Int32))
        {
            return Err(failure(
                "activations and caches must share FP16/BF16 and position metadata must be INT32",
            ));
        }
        Ok(kind)
    }

    fn geometry(&self, shapes: &[Vec<usize>], storage: i32) -> Result<Geometry> {
        if shapes.len() < 8 || (self.slot_mapping && shapes.len() <= 10) {
            return Err(failure("required inputs are missing"));
        }
        let [tokens, hidden] = *shapes[0] else {
            return Err(failure(
                "query must have shape [tokens,num_heads × head_size]",
            ));
        };
        let [blocks, block_size, kv_heads, depth] = *shapes[3] else {
            return Err(failure(
                "key_cache must have shape [blocks,block_size,kv_num_heads,head_size]",
            ));
        };
        let [batch, table_width] = *shapes[7] else {
            return Err(failure("block_table must have shape [batch,max_blocks]"));
        };
        let Some(kv_width) = kv_heads.checked_mul(depth) else {
            return Err(failure("cache width overflows"));
        };
        if kv_heads != self.kv_heads
            || self.heads.checked_mul(depth) != Some(hidden)
            || (self.value_head != 0 && self.value_head != depth)
            || shapes[1] != [tokens, kv_width]
            || shapes[2] != [tokens, kv_width]
            || shapes[4] != shapes[3]
        {
            return Err(failure(
                "incompatible head dimensions; SEPARATE cache requires equal key and value widths",
            ));
        }
        if block_size < 16
            || !block_size.is_power_of_two()
            || blocks == 0
            || depth == 0
            || checked_dims(&shapes[3]).is_none()
        {
            return Err(failure(
                "cache requires positive representable dimensions and power-of-two block_size of at least 16",
            ));
        }
        if batch == 0
            || table_width == 0
            || checked_dims(&shapes[7]).is_none()
            || shapes[5] != [batch + 1]
            || shapes[6] != [batch]
            || (self.slot_mapping && shapes[10] != [tokens])
            || (tokens != 0 && checked_dims(&shapes[0]).is_none())
        {
            return Err(failure(
                "packing metadata and activation shapes do not match the batch",
            ));
        }
        let scale = if self.scale == 0.0 {
            1.0 / (depth as f32).sqrt()
        } else {
            self.scale
        };
        Ok(Geometry {
            descriptor: [
                tokens as i32,
                batch as i32,
                self.heads as i32,
                kv_heads as i32,
                depth as i32,
                depth as i32,
                blocks as i32,
                block_size as i32,
                storage,
                scale.to_bits() as i32,
            ],
            table_width,
            output_shape: [tokens, hidden],
        })
    }
}

#[derive(PartialEq, Eq)]
struct Geometry {
    descriptor: [i32; 10],
    table_width: usize,
    output_shape: [usize; 2],
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let attrs = Attributes::parse(node)?;
    let storage = attrs.storage(dtypes)?;
    if shapes.len() < 8
        || shapes[..8]
            .iter()
            .map(Vec::len)
            .ne([2, 2, 2, 4, 4, 1, 1, 2])
        || (attrs.slot_mapping && shapes.get(10).is_none_or(|s| s.len() != 1))
    {
        return Err(failure(
            "Q/K/V, caches, or position metadata have invalid ranks",
        ));
    }
    if let Some(concrete) = shapes
        .iter()
        .map(|shape| as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
    {
        attrs.geometry(&concrete, storage)?;
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let attrs = Attributes::parse(node)?;
    Ok(Box::new(PagedAttention {
        attrs,
        backend,
        compiled: Mutex::new(None),
    }))
}

type CachePlan = (Geometry, Vec<i32>, Vec<i32>, DeviceGraph);

pub(super) struct PagedAttention {
    attrs: Attributes,
    backend: Arc<Backend>,
    compiled: Mutex<Option<CachePlan>>,
}

fn metadata<'a>(input: &'a TensorView<'_>) -> Result<&'a [i32]> {
    if input.byte_size() == 0 {
        return Ok(&[]);
    }
    let ptr = input.data_ptr::<i32>();
    if ptr.is_null() || !ptr.is_aligned() {
        return Err(failure("position metadata must have aligned INT32 storage"));
    }
    // SAFETY: caller validated the input as dense, host-visible INT32.
    Ok(unsafe { std::slice::from_raw_parts(ptr, input.byte_size() / size_of::<i32>()) })
}

struct Schedule {
    queries: Vec<i32>,
    history: Vec<i32>,
    read: Vec<i32>,
    write: Vec<i32>,
}

impl Schedule {
    fn plan(attrs: &Attributes, geometry: &Geometry, views: &[TensorView<'_>]) -> Result<Self> {
        let [tokens, batch, _, _, _, _, blocks, block_size, _, _] = geometry.descriptor;
        let slots = blocks * block_size;
        let cumulative = metadata(&views[5])?;
        let history = metadata(&views[6])?;
        let blocks_by_seq = metadata(&views[7])?;
        let explicit = if attrs.slot_mapping {
            Some(metadata(&views[10])?)
        } else {
            None
        };
        if cumulative.first() != Some(&0) || cumulative.last() != Some(&tokens) {
            return Err(failure(format_args!(
                "cumulative_sequence_length must start at zero and end at {tokens}"
            )));
        }

        let block_size = block_size as usize;
        let mut schedule = Self {
            queries: Vec::with_capacity(batch as usize),
            history: Vec::with_capacity(batch as usize),
            read: Vec::new(),
            write: Vec::new(),
        };
        schedule
            .write
            .try_reserve_exact(slots as usize)
            .map_err(|error| {
                failure(format_args!(
                    "cannot allocate cache update schedule: {error}"
                ))
            })?;
        schedule.write.resize(slots as usize, -1);
        let mut retained = HashSet::new();
        for (seq, range) in cumulative.windows(2).enumerate() {
            let start = range[0];
            let end = range[1];
            let past = history[seq];
            if start < 0 || end < start || end > tokens || past < 0 {
                return Err(failure(format_args!(
                    "batch row {seq} has invalid query offsets {start}..{end} or past length {past}"
                )));
            }
            let query = end - start;
            let total = (past as usize)
                .checked_add(query as usize)
                .filter(|n| *n <= slots as usize)
                .ok_or_else(|| {
                    failure(format_args!(
                        "batch row {seq} needs more cache rows than available"
                    ))
                })?;
            if total.div_ceil(block_size) > geometry.table_width {
                return Err(failure(format_args!(
                    "block_table row {seq} does not cover {total} positions"
                )));
            }
            if query != 0 {
                if schedule
                    .read
                    .len()
                    .checked_add(total)
                    .is_none_or(|size| size > (i32::MAX - 3) as usize)
                {
                    return Err(failure(
                        "combined attention read schedule exceeds GPU indexing limits",
                    ));
                }
                schedule.read.try_reserve(total).map_err(|error| {
                    failure(format_args!("cannot allocate cache read schedule: {error}"))
                })?;
            }
            retained.try_reserve(past as usize).map_err(|error| {
                failure(format_args!("cannot track retained cache slots: {error}"))
            })?;
            for logical in 0..total {
                let block = blocks_by_seq[seq * geometry.table_width + logical / block_size];
                if !(0..blocks).contains(&block) {
                    return Err(failure(format_args!(
                        "block_table row {seq} contains invalid physical block {block}"
                    )));
                }
                let physical = block as usize * block_size + logical % block_size;
                if query != 0 {
                    schedule.read.push(physical as i32);
                }
                if logical < past as usize {
                    // Even an inactive query row may share a retained prefix.
                    retained.insert(physical);
                } else {
                    let query_index = start as usize + logical - past as usize;
                    let slot = explicit.map_or(physical as i32, |map| map[query_index]);
                    if slot == -1 {
                        continue;
                    }
                    if !(0..slots).contains(&slot) {
                        return Err(failure(format_args!(
                            "slot_mapping[{query_index}]={slot} is outside cache slots 0..{slots} or the skip value -1"
                        )));
                    }
                    if schedule.write[slot as usize] >= 0 {
                        return Err(failure(format_args!(
                            "multiple query tokens target cache slot {slot}"
                        )));
                    }
                    schedule.write[slot as usize] = query_index as i32;
                }
            }
            schedule.queries.push(query);
            schedule.history.push(if query == 0 { 0 } else { past });
        }
        if let Some(slot) = retained.into_iter().find(|&slot| schedule.write[slot] >= 0) {
            return Err(failure(format_args!(
                "cache update overlaps retained prefix slot {slot}"
            )));
        }
        Ok(schedule)
    }
}

impl Kernel for PagedAttention {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [context, next_k, next_v] = outputs else {
            return Err(failure("context and both cache outputs are required"));
        };
        let types = inputs.iter().map(|view| view.dtype).collect::<Vec<_>>();
        let storage = self.attrs.storage(&types)?;
        let shapes = inputs
            .iter()
            .map(|view| view.shape.to_vec())
            .collect::<Vec<_>>();
        let geometry = self.attrs.geometry(&shapes, storage)?;
        for slot in (0..8).chain(self.attrs.slot_mapping.then_some(10)) {
            let input = &inputs[slot];
            if input.is_absent() || !input.is_contiguous() || !input.device.is_host_accessible() {
                return Err(failure(format_args!(
                    "input {slot} must be dense host-visible storage"
                )));
            }
            input.validate()?;
        }
        let dtype = types[0];
        for (output, expected) in [
            (&mut *context, geometry.output_shape.as_slice()),
            (&mut *next_k, shapes[3].as_slice()),
            (&mut *next_v, shapes[4].as_slice()),
        ] {
            if output.is_absent()
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
                || output.dtype != dtype
                || output.shape != expected
            {
                return Err(failure(format_args!(
                    "output must be dense host-visible {dtype:?} {expected:?}"
                )));
            }
            output.validate()?;
        }
        let k_dst = next_k.data_ptr_mut::<u8>();
        let v_dst = next_v.data_ptr_mut::<u8>();
        if !std::ptr::eq(k_dst.cast_const(), inputs[3].data_ptr::<u8>())
            || !std::ptr::eq(v_dst.cast_const(), inputs[4].data_ptr::<u8>())
        {
            return Err(failure(
                "key_cache_out and value_cache_out must alias their respective inputs; allocate both cache bindings with Session::allocate_device_binding and execute with run_with_device_bindings",
            ));
        }
        let check_range = |ptr: *const u8, len: usize| -> Result<std::ops::Range<usize>> {
            let begin = ptr.addr();
            let end = begin
                .checked_add(len)
                .ok_or_else(|| failure("tensor pointer range overflow"))?;
            Ok(begin..end)
        };
        let overlaps = |a: &std::ops::Range<usize>, b: &std::ops::Range<usize>| {
            a.start < b.end && b.start < a.end
        };
        let y_dst = context.data_ptr_mut::<u8>();
        let output_ranges = [
            check_range(y_dst, context.byte_size())?,
            check_range(k_dst, next_k.byte_size())?,
            check_range(v_dst, next_v.byte_size())?,
        ];
        for (slot, output) in output_ranges.iter().enumerate() {
            if output_ranges[..slot]
                .iter()
                .any(|other| overlaps(output, other))
            {
                return Err(failure("context and cache output buffers overlap"));
            }
            for (index, input) in inputs.iter().enumerate() {
                if input.is_absent() || input.byte_size() == 0 || (slot != 0 && index == slot + 2) {
                    continue;
                }
                let range = check_range(input.data_ptr::<u8>(), input.byte_size())?;
                if overlaps(output, &range) {
                    return Err(failure(format_args!(
                        "output {slot} unexpectedly aliases input {index}"
                    )));
                }
            }
        }
        let schedule = Schedule::plan(&self.attrs, &geometry, inputs)?;
        if geometry.output_shape[0] == 0 {
            return Ok(());
        }

        // Download all outputs to private memory: a failed backend transfer
        // can leave a prefix of its destinations written. Publish none until
        // every staged result is complete.
        let bytes = [context.byte_size(), next_k.byte_size(), next_v.byte_size()];
        let mut staged = [Vec::<u32>::new(), Vec::new(), Vec::new()];
        for (buffer, count) in staged.iter_mut().zip(bytes) {
            let count = count.div_ceil(4);
            buffer.try_reserve_exact(count).map_err(|error| {
                failure(format_args!(
                    "cannot allocate transactional cache output: {error}"
                ))
            })?;
            buffer.resize(count, 0);
        }
        let native_outputs = staged.each_mut().map(|buffer| buffer.as_mut_ptr().cast());
        let mut error = [0; 1024];
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph cache lock was poisoned"))?;
        let graph = match compiled.as_ref() {
            Some((cached, q, past, graph))
                if cached == &geometry && q == &schedule.queries && past == &schedule.history =>
            {
                graph
            }
            _ => {
                // SAFETY: the geometry and both segment arrays live throughout compilation.
                let handle = unsafe {
                    (self.backend.compile_paged_attention)(
                        geometry.descriptor.as_ptr(),
                        schedule.queries.as_ptr(),
                        schedule.history.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &compiled
                    .insert((
                        geometry,
                        schedule.queries,
                        schedule.history,
                        DeviceGraph {
                            backend: Arc::clone(&self.backend),
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile PagedAttention", &error))?,
                        },
                    ))
                    .3
            }
        };
        let input_storage = inputs[..5]
            .iter()
            .map(|input| {
                // SAFETY: the checked views are nonempty dense host buffers.
                let bytes = unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                };
                WordInput::new(bytes)
            })
            .collect::<Vec<_>>();
        let mut sources = input_storage
            .iter()
            .map(|storage| storage.as_ptr().cast())
            .collect::<Vec<_>>();
        sources.push(schedule.write.as_ptr().cast());
        sources.push(schedule.read.as_ptr().cast());
        // SAFETY: every source and private destination spans its compiled port.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                native_outputs.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute PagedAttention cache stage", &error));
        }
        drop(input_storage);
        for ((destination, source), bytes) in
            [y_dst, k_dst, v_dst].into_iter().zip(staged).zip(bytes)
        {
            // SAFETY: each range was preflighted, and private staged outputs
            // cannot alias any public destination. All fallible work is done.
            unsafe {
                std::ptr::copy_nonoverlapping(source.as_ptr().cast::<u8>(), destination, bytes)
            };
        }
        Ok(())
    }
}
