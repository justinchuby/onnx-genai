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

const CORE_SLOTS: [usize; 6] = [0, 1, 3, 5, 6, 7];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Separate,
    Latent,
}

struct Attributes {
    layout: Layout,
    heads: usize,
    kv_heads: usize,
    value_head: usize,
    scale: Option<f32>,
    slot_mapping: bool,
    rotary: Option<Rotary>,
    rotary_inputs: bool,
    sink: bool,
    norm: Option<f32>,
    metadata: bool,
    window: i32,
    softcap: f32,
}

struct Rotary {
    offset: usize,
    interleaved: bool,
}

impl Attributes {
    fn parse(node: &Node) -> Result<Self> {
        let layout = match node.attr("kv_cache_layout") {
            None => Layout::Separate,
            Some(value) => match value.as_str() {
                Some("SEPARATE") => Layout::Separate,
                Some("LATENT") => Layout::Latent,
                _ => return Err(failure("kv_cache_layout must be SEPARATE or LATENT")),
            },
        };
        if !(8..=17).contains(&node.inputs.len())
            || CORE_SLOTS.iter().any(|&slot| node.inputs[slot].is_none())
        {
            return Err(failure(
                "query, key, key cache and three position inputs are required",
            ));
        }
        let separate = layout == Layout::Separate;
        if [2, 4]
            .iter()
            .any(|&slot| node.inputs[slot].is_some() != separate)
            || if separate {
                !matches!(node.outputs.as_slice(), [Some(_), Some(_), Some(_)])
            } else {
                !matches!(
                    node.outputs.as_slice(),
                    [Some(_), Some(_)] | [Some(_), Some(_), None]
                )
            }
        {
            return Err(failure(if separate {
                "SEPARATE requires value, value_cache, and both writable cache outputs"
            } else {
                "LATENT requires a writable key cache output and absent value, value_cache, and value_cache_out"
            }));
        }
        let mut heads = 0;
        let mut kv_heads = 0;
        let mut value_head = 0;
        let mut scale = None;
        let mut do_rotary = false;
        let mut rotary_offset = 0;
        let mut interleaved = false;
        let mut norm_epsilon = 1e-6;
        let mut window = -1;
        let mut softcap = 0.0;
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
                    scale = Some(
                        attribute
                            .as_float()
                            .filter(|v| v.is_finite() && *v >= 0.0)
                            .ok_or_else(|| failure("scale must be finite and nonnegative"))?,
                    );
                }
                "kv_cache_layout" => {}
                "do_rotary" | "rotary_interleaved" => {
                    let enabled = match attribute.as_int() {
                        Some(0) => false,
                        Some(1) => true,
                        _ => return Err(failure(format_args!("{name} must be 0 or 1"))),
                    };
                    if name == "do_rotary" {
                        do_rotary = enabled;
                    } else {
                        interleaved = enabled;
                    }
                }
                "rotary_offset" => {
                    rotary_offset =
                        valid_size().ok_or_else(|| failure("rotary_offset must be nonnegative"))?;
                }
                "qk_norm_epsilon" => {
                    norm_epsilon = attribute
                        .as_float()
                        .filter(|&epsilon| epsilon > 0.0 && epsilon.is_finite())
                        .ok_or_else(|| failure("qk_norm_epsilon must be positive and finite"))?;
                }
                "local_window_size" => {
                    let preceding = attribute
                        .as_int()
                        .filter(|&size| size >= -1)
                        .ok_or_else(|| failure("local_window_size must be -1 or nonnegative"))?;
                    // PagedAttention counts preceding tokens. The generic score
                    // kernel's window also counts the current token.
                    if preceding >= 0 {
                        window = preceding.min(i64::from(i32::MAX - 1)) as i32 + 1;
                    }
                }
                "softcap" => {
                    softcap = attribute
                        .as_float()
                        .filter(|&cap| cap.is_finite() && cap >= 0.0)
                        .ok_or_else(|| failure("softcap must be finite and nonnegative"))?;
                }
                "k_quant_type" | "v_quant_type" if attribute.as_str() == Some("NONE") => {}
                "k_cache_dtype" | "v_cache_dtype" if attribute.as_str() == Some("") => {}
                _ => {
                    return Err(failure(format_args!(
                        "unsupported or malformed attribute {name}"
                    )));
                }
            }
        }
        let has_input = |slot: usize| node.inputs.get(slot).is_some_and(Option::is_some);
        if has_input(8) != has_input(9) || (do_rotary && !has_input(8)) {
            return Err(failure(
                "cos_cache and sin_cache must be supplied together and are required when do_rotary=1",
            ));
        }
        if rotary_offset % 8 != 0 {
            return Err(failure("rotary_offset must be a multiple of eight"));
        }
        if has_input(12) != has_input(13) {
            return Err(failure(
                "q_norm_weight and k_norm_weight must be supplied together",
            ));
        }
        if has_input(14) || has_input(15) {
            return Err(failure("cache quantization inputs are unsupported"));
        }
        if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
            return Err(failure(
                "num_heads must be a positive multiple of kv_num_heads",
            ));
        }
        if layout == Layout::Latent && kv_heads != 1 {
            return Err(failure("LATENT requires kv_num_heads=1"));
        }
        Ok(Self {
            layout,
            heads,
            kv_heads,
            value_head,
            scale,
            slot_mapping: has_input(10),
            rotary: do_rotary.then_some(Rotary {
                offset: rotary_offset,
                interleaved,
            }),
            rotary_inputs: has_input(8),
            sink: has_input(11),
            norm: has_input(12).then_some(norm_epsilon),
            metadata: has_input(16),
            window,
            softcap,
        })
    }

    fn data_slots(&self) -> impl Iterator<Item = usize> + '_ {
        (0..5).filter(|&slot| self.layout == Layout::Separate || !matches!(slot, 2 | 4))
    }

    fn float_options(&self) -> impl Iterator<Item = usize> + '_ {
        (8..10)
            .filter(|_| self.rotary_inputs)
            .chain(self.sink.then_some(11))
            .chain((12..14).filter(|_| self.norm.is_some()))
    }

    fn active_float_options(&self) -> impl Iterator<Item = usize> + '_ {
        self.float_options()
            .filter(|&slot| slot >= 11 || self.rotary.is_some())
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
        if self
            .data_slots()
            .chain(self.float_options())
            .any(|slot| types.get(slot) != types.first())
            || types.get(5..8) != Some(&[DataType::Int32; 3])
            || ((self.slot_mapping && types.get(10) != Some(&DataType::Int32))
                || (self.metadata && types.get(16) != Some(&DataType::Int32)))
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
        let value_depth = if self.value_head == 0 {
            depth
        } else {
            self.value_head
        };
        if kv_heads != self.kv_heads
            || self.heads.checked_mul(depth) != Some(hidden)
            || shapes[1] != [tokens, kv_width]
        {
            return Err(failure(
                "query, key, and key cache head dimensions disagree",
            ));
        }
        match self.layout {
            Layout::Separate => {
                let Some(value_width) = kv_heads.checked_mul(value_depth) else {
                    return Err(failure("value width overflows"));
                };
                if shapes[2] != [tokens, value_width]
                    || shapes[4] != [blocks, block_size, kv_heads, value_depth]
                {
                    return Err(failure("value and value cache do not match v_head_size"));
                }
                if checked_dims(&shapes[4]).is_none()
                    || (tokens != 0
                        && (checked_dims(&shapes[2]).is_none()
                            || checked_dims(&[tokens, self.heads, value_depth]).is_none()))
                {
                    return Err(failure(
                        "value cache or context dimensions exceed GPU indexing limits",
                    ));
                }
            }
            Layout::Latent => {
                if value_depth > depth {
                    return Err(failure("LATENT v_head_size must not exceed head_size"));
                }
                if value_depth != depth && self.scale.is_none_or(|scale| scale <= 0.0) {
                    return Err(failure(
                        "LATENT with a narrower value head requires explicit positive scale",
                    ));
                }
            }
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
        if self.sink && shapes.get(11).is_none_or(|shape| shape != &[self.heads]) {
            return Err(failure("head_sink must have shape [num_heads]"));
        }
        if self.norm.is_some()
            && (12..14).any(|slot| shapes.get(slot).is_none_or(|shape| shape != &[depth]))
        {
            return Err(failure(
                "Q/K normalization weights must have shape [head_size]",
            ));
        }
        if self.metadata && shapes.get(16).is_none_or(|shape| shape != &[2]) {
            return Err(failure("attention_metadata must have shape [2]"));
        }
        let (rotary_rows, rotary_half, rotary_offset, interleaved) = if self.rotary_inputs {
            let offset = self.rotary.as_ref().map_or(0, |rotary| rotary.offset);
            let [rows, half] = *shapes
                .get(8)
                .ok_or_else(|| failure("missing cos_cache shape"))?
                .as_slice()
            else {
                return Err(failure(
                    "cos_cache must have shape [positions,rotary_dim/2]",
                ));
            };
            if checked_dims(&[rows, half]).is_none()
                || shapes.get(9).is_none_or(|sin| sin != &[rows, half])
                || half
                    .checked_mul(2)
                    .and_then(|width| width.checked_add(offset))
                    .is_none_or(|end| end > depth)
            {
                return Err(failure(
                    "sine and cosine cache shapes must agree and rotary_offset + rotary_dim must fit in the head",
                ));
            }
            self.rotary.as_ref().map_or((0, 0, 0, 0), |rotary| {
                (
                    rows as i32,
                    half as i32,
                    offset as i32,
                    i32::from(rotary.interleaved),
                )
            })
        } else {
            (0, 0, 0, 0)
        };
        let scale = self
            .scale
            .filter(|&scale| scale != 0.0)
            .unwrap_or_else(|| 1.0 / (depth as f32).sqrt());
        Ok(Geometry {
            descriptor: [
                tokens as i32,
                batch as i32,
                self.heads as i32,
                kv_heads as i32,
                depth as i32,
                value_depth as i32,
                blocks as i32,
                block_size as i32,
                storage,
                scale.to_bits() as i32,
                i32::from(self.layout == Layout::Latent),
                rotary_rows,
                rotary_half,
                rotary_offset,
                interleaved,
                i32::from(self.sink),
                self.norm.unwrap_or(0.0).to_bits() as i32,
                self.window,
                self.softcap.to_bits() as i32,
            ],
            table_width,
            output_shape: [tokens, self.heads * value_depth],
        })
    }
}

#[derive(PartialEq, Eq)]
struct Geometry {
    descriptor: [i32; 19],
    table_width: usize,
    output_shape: [usize; 2],
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let attrs = Attributes::parse(node)?;
    let storage = attrs.storage(dtypes)?;
    if shapes.len() < 8
        || [2, 2, 2, 4, 4, 1, 1, 2]
            .into_iter()
            .enumerate()
            .any(|(slot, rank)| {
                (attrs.layout == Layout::Separate || !matches!(slot, 2 | 4))
                    && shapes[slot].len() != rank
            })
        || attrs.float_options().any(|slot| {
            let rank = if slot < 10 { 2 } else { 1 };
            shapes.get(slot).is_none_or(|s| s.len() != rank)
        })
        || (attrs.metadata && shapes.get(16).is_none_or(|s| s.len() != 1))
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
    positions: Vec<i32>,
}

impl Schedule {
    fn plan(attrs: &Attributes, geometry: &Geometry, views: &[TensorView<'_>]) -> Result<Self> {
        let [tokens, batch, _, _, _, _, blocks, block_size, ..] = geometry.descriptor;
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
            positions: Vec::new(),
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
        if attrs.rotary.is_some() {
            schedule
                .positions
                .try_reserve_exact(tokens as usize)
                .map_err(|error| {
                    failure(format_args!(
                        "cannot allocate rotary position schedule: {error}"
                    ))
                })?;
        }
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
            if attrs.rotary.is_some() && query != 0 {
                if total > geometry.descriptor[11] as usize {
                    return Err(failure(format_args!(
                        "batch row {seq} requires rotary positions through {}, but cos_cache and sin_cache have {} rows",
                        total - 1,
                        geometry.descriptor[11]
                    )));
                }
                schedule.positions.extend(past..total as i32);
            }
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
        let (context, next_k, next_v) = match (self.attrs.layout, outputs) {
            (Layout::Separate, [context, next_k, next_v]) => (context, next_k, Some(next_v)),
            (Layout::Latent, [context, next_k]) => (context, next_k, None),
            (Layout::Latent, [context, next_k, absent]) if absent.is_absent() => {
                (context, next_k, None)
            }
            _ => return Err(failure("output bindings do not match the cache layout")),
        };
        let types = inputs.iter().map(|view| view.dtype).collect::<Vec<_>>();
        let storage = self.attrs.storage(&types)?;
        let shapes = inputs
            .iter()
            .map(|view| view.shape.to_vec())
            .collect::<Vec<_>>();
        let geometry = self.attrs.geometry(&shapes, storage)?;
        for slot in self
            .attrs
            .data_slots()
            .chain(5..8)
            .chain(self.attrs.float_options())
            .chain(self.attrs.slot_mapping.then_some(10))
            .chain(self.attrs.metadata.then_some(16))
        {
            let input = &inputs[slot];
            if input.is_absent() || !input.is_contiguous() || !input.device.is_host_accessible() {
                return Err(failure(format_args!(
                    "input {slot} must be dense host-visible storage"
                )));
            }
            input.validate()?;
        }
        let dtype = types[0];
        let mut destinations = Vec::with_capacity(3);
        for (index, output, expected) in [
            (0, &mut *context, geometry.output_shape.as_slice()),
            (3, &mut *next_k, shapes[3].as_slice()),
        ]
        .into_iter()
        .chain(next_v.map(|view| (4, view, shapes[4].as_slice())))
        {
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
            let destination = output.data_ptr_mut::<u8>();
            if index != 0 && !std::ptr::eq(destination.cast_const(), inputs[index].data_ptr::<u8>())
            {
                return Err(failure(format_args!(
                    "cache output for input {index} must alias that input; allocate each cache binding with Session::allocate_device_binding and execute with run_with_device_bindings"
                )));
            }
            destinations.push((destination, output.byte_size()));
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
        let output_ranges = destinations
            .iter()
            .map(|&(ptr, bytes)| check_range(ptr, bytes))
            .collect::<Result<Vec<_>>>()?;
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
        let mut staged = Vec::with_capacity(destinations.len());
        for &(_, bytes) in &destinations {
            let mut buffer = Vec::<u32>::new();
            let count = bytes.div_ceil(4);
            buffer.try_reserve_exact(count).map_err(|error| {
                failure(format_args!(
                    "cannot allocate transactional cache output: {error}"
                ))
            })?;
            buffer.resize(count, 0);
            staged.push(buffer);
        }
        let native_outputs = staged
            .iter_mut()
            .map(|buffer| buffer.as_mut_ptr().cast())
            .collect::<Vec<_>>();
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
        let input_storage = self
            .attrs
            .data_slots()
            .chain(self.attrs.active_float_options())
            .map(|slot| {
                let input = &inputs[slot];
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
        if self.attrs.rotary.is_some() {
            sources.push(schedule.positions.as_ptr().cast());
        }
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
        for ((destination, bytes), source) in destinations.into_iter().zip(staged) {
            // SAFETY: each range was preflighted, and private staged outputs
            // cannot alias any public destination. All fallible work is done.
            unsafe {
                std::ptr::copy_nonoverlapping(source.as_ptr().cast::<u8>(), destination, bytes)
            };
        }
        Ok(())
    }
}
