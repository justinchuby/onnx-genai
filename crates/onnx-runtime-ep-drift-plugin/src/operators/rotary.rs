use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, WordFormat, word_grid},
    word_buffer::{WordInput, with_word_output},
};

pub(super) fn is_multimodal(node: &Node, opset: u64) -> bool {
    node.op_type == "MRotaryEmbedding" && node.domain() == "com.microsoft" && opset == 1
}

struct RotaryAttributes {
    heads: usize,
    rotary: usize,
    interleaved: bool,
    layout: i32,
    sections: Option<[i32; 3]>,
    scale: f32,
}

impl RotaryAttributes {
    fn parse(node: &Node, multimodal: bool) -> Option<Self> {
        let mut attrs = Self {
            heads: 0,
            rotary: 0,
            interleaved: false,
            layout: 0,
            sections: None,
            scale: 1.0,
        };
        for (name, attr) in &node.attributes {
            match name.as_str() {
                "num_heads" => attrs.heads = usize::try_from(attr.as_int()?).ok()?,
                "rotary_embedding_dim" => attrs.rotary = usize::try_from(attr.as_int()?).ok()?,
                "interleaved" if matches!(attr.as_int(), Some(0 | 1)) => {
                    attrs.interleaved = attr.as_int()? == 1
                }
                "mrope_layout" if multimodal && matches!(attr.as_int(), Some(0 | 1)) => {
                    attrs.layout = attr.as_int()? as i32
                }
                "mrope_section" if multimodal => {
                    let &[t, h, w] = attr.as_ints()? else {
                        return None;
                    };
                    let [t, h, w] = [
                        i32::try_from(t).ok()?,
                        i32::try_from(h).ok()?,
                        i32::try_from(w).ok()?,
                    ];
                    if t < 0 || h < 0 || w < 0 {
                        return None;
                    }
                    attrs.sections = Some([t, h, w]);
                }
                "scale" if multimodal => attrs.scale = attr.as_float()?,
                "is_packed_batching" if multimodal && attr.as_int() == Some(0) => {}
                _ => return None,
            }
        }
        if multimodal {
            let sections = attrs.sections?;
            let half = sections.into_iter().map(i64::from).sum::<i64>();
            if half <= 0
                || half > i64::from(i32::MAX) / 2
                || !attrs.scale.is_finite()
                || (attrs.rotary > 0 && (attrs.heads == 0 || attrs.rotary != 2 * half as usize))
            {
                return None;
            }
        }
        Some(attrs)
    }
}

fn multimodal_storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) fn admit_multimodal(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let failure = || {
        EpError::KernelFailed(
        "ML Drift MRotaryEmbedding requires rank-3 or rank-4 FP32, FP16 or BF16 activations, INT64 [3,B,S] positions, matching rank-2 caches, and three nonnegative sections covering an even rotary dimension".into(),
    )
    };
    let ([activation, positions, cos, sin], [dtype, DataType::Int64, cos_dtype, sin_dtype]) =
        (shapes, dtypes)
    else {
        return Err(failure());
    };
    if multimodal_storage(*dtype).is_none() || dtype != cos_dtype || dtype != sin_dtype {
        return Err(failure());
    }
    let attrs = RotaryAttributes::parse(node, true).ok_or_else(failure)?;
    if !matches!(node.inputs(), [Some(_), Some(_), Some(_), Some(_)])
        || !matches!(node.outputs(), [Some(_)])
        || positions.len() != 3
        || cos.len() != 2
        || sin.len() != 2
        || positions[0].as_static().is_some_and(|extent| extent != 3)
        || !(activation.len() == 4 || (activation.len() == 3 && attrs.heads > 0))
    {
        return Err(failure());
    }
    if let Some(concrete) = shapes
        .iter()
        .map(|shape| super::as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
    {
        Rotary::parse(node, 1, &concrete).ok_or_else(failure)?;
    }
    Ok(())
}

pub(super) fn prepare_multimodal(node: &Node, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(MultimodalDispatch {
        node: node.clone(),
        backend,
        compiled: Mutex::new(None),
    })
}

type CompiledRotary = (Vec<Vec<usize>>, DataType, Box<dyn Kernel>);

struct MultimodalDispatch {
    node: Node,
    backend: Arc<Backend>,
    compiled: Mutex<Option<CompiledRotary>>,
}

impl Kernel for MultimodalDispatch {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let shapes = inputs
            .iter()
            .map(|view| view.shape.to_vec())
            .collect::<Vec<_>>();
        let [activation, positions, cos, sin] = inputs else {
            return Err(EpError::KernelFailed(
                "ML Drift MRotaryEmbedding requires four inputs".into(),
            ));
        };
        let dtype = activation.dtype;
        if multimodal_storage(dtype).is_none()
            || positions.dtype != DataType::Int64
            || cos.dtype != dtype
            || sin.dtype != dtype
        {
            return Err(EpError::KernelFailed(
                "ML Drift MRotaryEmbedding requires matching FP32, FP16, or BF16 activation and caches with INT64 positions".into(),
            ));
        }
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift MRotaryEmbedding graph cache lock was poisoned".into())
        })?;
        let kernel = match compiled.as_ref() {
            Some((cached, cached_dtype, kernel)) if cached == &shapes && *cached_dtype == dtype => {
                kernel
            }
            _ => {
                let plan = Rotary::parse(&self.node, 1, &shapes).ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "ML Drift MRotaryEmbedding input and cache dimensions do not agree with the position streams and rotary sections: {shapes:?}"
                    ))
                })?;
                let kernel = plan.compile_dtype(Arc::clone(&self.backend), dtype)?;
                &compiled.insert((shapes, dtype, kernel)).2
            }
        };
        kernel.execute(inputs, outputs)
    }
}

pub(super) struct Rotary<'a> {
    shapes: &'a [Vec<usize>],
    geometry: [i32; 13],
    cos: usize,
    sin: usize,
    position: Option<usize>,
    int32_positions: bool,
    op_name: &'static str,
}

impl<'a> Rotary<'a> {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &'a [Vec<usize>]) -> Option<Self> {
        let multimodal = is_multimodal(node, opset);
        if (node.op_type != "RotaryEmbedding" && !multimodal)
            || !matches!(node.outputs(), [Some(_)])
        {
            return None;
        }
        let contrib = node.domain() == "com.microsoft" && opset == 1;
        let (cos, sin, position) = if contrib || multimodal {
            if !matches!(node.inputs(), [Some(_), Some(_), Some(_), Some(_)]) {
                return None;
            }
            (2, 3, Some(1))
        } else if node.is_default_domain() && opset >= 23 {
            match node.inputs() {
                [Some(_), Some(_), Some(_)] | [Some(_), Some(_), Some(_), None] => (1, 2, None),
                [Some(_), Some(_), Some(_), Some(_)] => (1, 2, Some(3)),
                _ => return None,
            }
        } else {
            return None;
        };
        let attrs = RotaryAttributes::parse(node, multimodal)?;
        let configured_heads = attrs.heads;
        let mut rotary = attrs.rotary;
        let input = shapes.first()?;
        checked_dims(input)?;
        let (batch, sequence, heads, width, heads_first) = match input.as_slice() {
            [batch, heads, sequence, width]
                if configured_heads == 0 || configured_heads == *heads =>
            {
                (*batch, *sequence, *heads, *width, true)
            }
            [batch, sequence, hidden]
                if configured_heads != 0 && hidden.is_multiple_of(configured_heads) =>
            {
                (
                    *batch,
                    *sequence,
                    configured_heads,
                    hidden / configured_heads,
                    false,
                )
            }
            _ => return None,
        };
        if rotary == 0 {
            rotary = width;
        }
        let sections = attrs.sections.unwrap_or_default();
        if rotary > width
            || rotary % 2 != 0
            || (multimodal
                && sections.into_iter().map(i64::from).sum::<i64>() != (rotary / 2) as i64)
        {
            return None;
        }
        let cache = shapes.get(cos)?;
        if cache != shapes.get(sin)? {
            return None;
        }
        checked_dims(cache)?;
        let cache_rows = if let Some(index) = position {
            let [rows, half] = cache.as_slice() else {
                return None;
            };
            let expected = [3, batch, sequence];
            let position_shape = &expected[usize::from(!multimodal)..];
            checked_dims(position_shape)?;
            if *half != rotary / 2 || shapes.get(index)? != position_shape {
                return None;
            }
            *rows
        } else {
            if cache.as_slice() != [batch, sequence, rotary / 2] {
                return None;
            }
            batch * sequence
        };
        let flags = i32::from(heads_first)
            | (i32::from(attrs.interleaved) << 1)
            | (i32::from(position.is_some()) << 2);
        Some(Self {
            shapes,
            geometry: [
                batch as i32,
                sequence as i32,
                heads as i32,
                width as i32,
                rotary as i32,
                cache_rows as i32,
                flags,
                attrs.layout,
                sections[0],
                sections[1],
                sections[2],
                attrs.scale.to_bits() as i32,
                0,
            ],
            cos,
            sin,
            position,
            int32_positions: contrib && !multimodal,
            op_name: if multimodal {
                "MRotaryEmbedding"
            } else {
                "RotaryEmbedding"
            },
        })
    }

    pub(crate) fn accepts_graph_node(node: &Node, opset: u64) -> bool {
        node.is_default_domain()
            && node.op_type == "RotaryEmbedding"
            && opset >= 23
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && matches!(node.outputs(), [Some(_)])
            // Decline 4-input indexed RotaryEmbedding until whole-graph
            // lowering validates full 64-bit position_ids bounds before dispatch.
            && matches!(
                node.inputs(),
                [Some(_), Some(_), Some(_)] | [Some(_), Some(_), Some(_), None]
            )
    }

    pub(crate) fn emit_graph(
        builder: &mut crate::drift::builder::Builder,
        node: &Node,
        opset: u64,
        inputs: &[crate::drift::builder::Value],
        shapes: &'a [Vec<usize>],
        dtypes: &[DataType],
    ) -> Result<crate::drift::builder::Value> {
        use crate::drift::builder::{Scalar, Tensor};
        let spec = Self::parse(node, opset, shapes).ok_or_else(|| {
            EpError::KernelFailed(
                "whole-graph RotaryEmbedding signature or shapes unsupported".into(),
            )
        })?;
        if !spec.supports(dtypes) {
            return Err(EpError::KernelFailed(
                "whole-graph RotaryEmbedding requires FP32 activation/caches and INT64 positions"
                    .into(),
            ));
        }
        let [batch, sequence, heads, width, rotary, cache_rows, flags, ..] = spec.geometry;
        let indexed = flags & 4 != 0;
        let tokens = batch * sequence;
        let flat_shape = [1, 1, tokens * heads, width];
        let cache_shape = [1, 1, cache_rows, rotary / 2];

        let activation = builder.reshape(&inputs[0], flat_shape)?;
        let cosine = builder.reshape(&inputs[spec.cos], cache_shape)?;
        let sine = builder.reshape(&inputs[spec.sin], cache_shape)?;
        let pos_buf = if let Some(pos_slot) = spec.position {
            let pos_val = inputs.get(pos_slot).ok_or_else(|| {
                EpError::KernelFailed("whole-graph RotaryEmbedding missing position input".into())
            })?;
            Some(builder.reshape(pos_val, [1, 1, 1, tokens * 2])?)
        } else {
            None
        };

        let token = if flags & 1 != 0 {
            "int token = (row / (args.sequence * args.heads)) * args.sequence + row % args.sequence;\n"
        } else {
            "int token = row / args.heads;\n"
        };
        let pos_lookup = format!(
            "  int pos_word = token * 2;\n  int4 pos_vec = args.position.Read(0, 0, pos_word / 4, 0);\n  token = clamp(pos_vec[pos_word % 4], 0, {});\n",
            (cache_rows - 1).max(0)
        );
        let mut parts: Vec<&str> = vec![START, token];
        if indexed {
            parts.push(&pos_lookup);
        }
        parts.extend([ROTATE, READ_PARTNER, FP32_START, FP32_ARITHMETIC, FINISH]);
        let mut code = parts.concat();
        for (name, value) in [
            ("sequence", sequence),
            ("heads", heads),
            ("rotary", rotary),
            ("interleaved", i32::from(flags & 2 != 0)),
        ] {
            code = code.replace(&format!("args.{name}"), &value.to_string());
        }
        let mut sh_ins: Vec<(&std::ffi::CStr, &crate::drift::builder::Value)> = vec![
            (c"src", &activation),
            (c"cosine", &cosine),
            (c"sine", &sine),
        ];
        if let Some(pos) = pos_buf.as_ref() {
            sh_ins.push((c"position", pos));
        }
        // SAFETY: all tensor coordinates and clamped position indices stay strictly within declared shapes.
        let out = unsafe {
            builder.shader(
                &code,
                &sh_ins,
                &[(c"output", Tensor::new(flat_shape, Scalar::F32)?)],
                None,
                None,
            )
        }?;
        let orig_shape = inputs[0].shape();
        if out[0].shape() == orig_shape {
            Ok(out[0].clone())
        } else {
            builder.reshape(&out[0], orig_shape)
        }
    }

    pub(super) fn supports(&self, types: &[DataType]) -> bool {
        [0, self.cos, self.sin]
            .into_iter()
            .all(|slot| types.get(slot) == Some(&DataType::Float32))
            && self.position.is_none_or(|slot| {
                types
                    .get(slot)
                    .is_some_and(|&dtype| self.accepts_position(dtype))
            })
    }

    fn accepts_position(&self, dtype: DataType) -> bool {
        dtype == DataType::Int64 || (self.int32_positions && dtype == DataType::Int32)
    }

    pub(super) fn compile(self, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        self.compile_dtype(backend, DataType::Float32)
    }

    fn compile_dtype(mut self, backend: Arc<Backend>, dtype: DataType) -> Result<Box<dyn Kernel>> {
        self.geometry[12] = multimodal_storage(dtype).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift {} does not support {dtype:?} storage",
                self.op_name
            ))
        })?;
        let handle = compile_graph(
            &backend.builder_api,
            self.geometry,
            self.op_name == "MRotaryEmbedding",
        )?;
        Ok(Box::new(RotaryKernel {
            graph: DeviceGraph { handle, backend },
            shapes: self.shapes.to_vec(),
            cos: self.cos,
            sin: self.sin,
            position: self.position,
            int32_positions: self.int32_positions,
            op_name: self.op_name,
            cache_rows: self.geometry[5],
            dtype,
        }))
    }
}

struct RotaryKernel {
    graph: DeviceGraph,
    shapes: Vec<Vec<usize>>,
    cos: usize,
    sin: usize,
    position: Option<usize>,
    int32_positions: bool,
    op_name: &'static str,
    cache_rows: i32,
    dtype: DataType,
}

impl Kernel for RotaryKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(format!(
                "ML Drift {} requires dense host {:?} activation and caches with matching output and integer positions",
                self.op_name, self.dtype
            ))
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let checked = |index: usize| {
            let input = inputs.get(index)?;
            (input.shape == self.shapes.get(index)?.as_slice()
                && input.is_contiguous()
                && input.device.is_host_accessible()
                && !input.is_absent())
            .then_some(input)
        };
        let mut storage = Vec::with_capacity(3);
        for index in [0, self.cos, self.sin] {
            let input = checked(index)
                .filter(|input| input.dtype == self.dtype)
                .ok_or_else(invalid)?;
            input.validate()?;
            // SAFETY: the core validated this nonempty, contiguous host tensor.
            let bytes =
                unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
            storage.push(WordInput::new(bytes));
        }
        let mut sources = storage
            .iter()
            .map(|buffer| buffer.as_ptr().cast())
            .collect::<Vec<_>>();
        let positions;
        if let Some(index) = self.position {
            let input = checked(index).ok_or_else(invalid)?;
            input.validate()?;
            let bound = |id: i64| {
                if (0..i64::from(self.cache_rows)).contains(&id) {
                    Ok(id as i32)
                } else {
                    Err(EpError::KernelFailed(format!(
                        "ML Drift {} position {id} is outside cache rows 0..{}",
                        self.op_name, self.cache_rows
                    )))
                }
            };
            let count = input.shape.iter().product();
            positions = match input.dtype {
                DataType::Int64 => {
                    let pointer = input.data_ptr::<i64>();
                    if pointer.is_null() || !pointer.is_aligned() {
                        return Err(invalid());
                    }
                    // SAFETY: the validated dense INT64 position tensor contains count values.
                    let ids = unsafe { std::slice::from_raw_parts(pointer, count) };
                    ids.iter()
                        .map(|&id| bound(id))
                        .collect::<Result<Vec<_>>>()?
                }
                DataType::Int32 if self.int32_positions => {
                    let pointer = input.data_ptr::<i32>();
                    if pointer.is_null() || !pointer.is_aligned() {
                        return Err(invalid());
                    }
                    // SAFETY: the validated dense INT32 position tensor contains count values.
                    let ids = unsafe { std::slice::from_raw_parts(pointer, count) };
                    ids.iter()
                        .map(|&id| bound(i64::from(id)))
                        .collect::<Result<Vec<_>>>()?
                }
                _ => return Err(invalid()),
            };
            sources.push(positions.as_ptr().cast());
        }
        if output.dtype != self.dtype
            || output.shape != self.shapes[0]
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(invalid());
        }
        output.validate()?;
        let mut error = [0; 1024];
        let run = |destination: *mut u32| {
            // SAFETY: the buffers match the native ports and stay live through dispatch.
            let status = unsafe {
                self.graph
                    .handle
                    .run(&sources, &[destination.cast()], &mut error)
            };
            if status == 0 {
                Ok(())
            } else {
                Err(diagnostic(&format!("execute {}", self.op_name), &error))
            }
        };
        // SAFETY: the output is validated, writable and disjoint from the input buffers.
        unsafe { with_word_output(output.data_ptr_mut::<u8>(), output.byte_size(), run) }
    }
}

const START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (ucl::GetGlobalId<1>() != 0 || row >= args.output.Width() ||
      slice >= args.output.Slices()) return;
"#;

const POSITION: &str = r#"
  args.position::type positions = args.position.Read(0, 0, token / 4, 0);
  token = positions[token % 4];
"#;

const ROTATE: &str = r#"
  float4 current = args.src.Read(row, 0, slice, 0);
  float4 rotated = current;
  int half_width = args.rotary / 2;
  for (int lane = 0; lane < 4; ++lane) {
    int channel = slice * 4 + lane;
    if (channel < args.rotary) {
      int pair = channel % half_width;
      bool high = channel >= half_width;
      int other = pair;
      if (!high) { other += half_width; }
      if (args.interleaved != 0) {
        pair = channel / 2;
        high = (channel % 2) != 0;
        other = channel ^ 1;
      }
      int cache_row = token;
"#;

const SECTION_CONTIGUOUS: &str = r#"
      int stream = 2;
      if (pair < args.section_t) {
        stream = 0;
      } else if (pair < args.section_th) {
        stream = 1;
      }
"#;

const SECTION_INTERLEAVED: &str = r#"
      int stream = 0;
      int candidate = pair % 3;
      if ((candidate == 1 && pair / 3 < args.section_h) ||
          (candidate == 2 && pair / 3 < args.section_w)) {
        stream = candidate;
      }
"#;

const MULTIMODAL_POSITION: &str = r#"
      int position_index = stream * args.tokens + token;
      int4 positions = args.position.Read(0, 0, position_index / 4, 0);
      cache_row = positions[position_index % 4];
"#;

const READ_PARTNER: &str = r#"
      float4 partner = args.src.Read(row, 0, other / 4, 0);
      float4 cosine = args.cosine.Read(cache_row, 0, pair / 4, 0);
      float4 sine = args.sine.Read(cache_row, 0, pair / 4, 0);
      float c = cosine[pair % 4];
      float s = sine[pair % 4];
"#;

const BFLOAT_START: &str = r#"
      uint orthogonal_bits = ucl::Reinterpret<float, uint>(partner[other % 4]);
      if (!high) { orthogonal_bits ^= 0x80000000u; }
      float orthogonal = ucl::Reinterpret<uint, float>(orthogonal_bits);
      // BF16 values can be FP32 subnormals. Split every nonzero finite
      // operand into a normal mantissa and a separately tracked exponent.
      // In particular, keep bitwise input reads away from FP32 arithmetic.
      uint4 bits = ucl::Init<uint4>(0u);
      bits.x = ucl::Reinterpret<float, uint>(current[lane]);
      bits.y = ucl::Reinterpret<float, uint>(c);
      bits.z = ucl::Reinterpret<float, uint>(orthogonal);
      bits.w = ucl::Reinterpret<float, uint>(s);
"#;

const BFLOAT_FAST: &str = r#"
      // The default scale permits a fast path when products and any
      // nonzero cancellation residual are normal FP32 values.
      bool normal_products = true;
      for (int component = 0; component < 4; ++component) {
        uint raw = bits[component] & 0x7fffffffu;
        uint exponent = (raw >> 23u) & 0xffu;
        if (raw != 0u && (exponent < 80u || exponent > 175u)) {
          normal_products = false;
        }
      }
      if (normal_products) {
        rotated[lane] = current[lane] * c + orthogonal * s;
        continue;
      }
"#;

const BFLOAT_ARITHMETIC: &str = r#"
      float4 mantissa = ucl::Init<float4>(0.0f);
      int4 power = ucl::Init<int4>(0);
      bool nonfinite = false;
      for (int component = 0; component < 4; ++component) {
        uint raw = bits[component];
        uint sign = raw & 0x80000000u;
        uint exponent = (raw >> 23u) & 0xffu;
        uint fraction = raw & 0x007fffffu;
        if (exponent == 255u) {
          nonfinite = true;
          mantissa[component] = ucl::Reinterpret<uint, float>(raw);
        } else if (exponent == 0u && fraction == 0u) {
          mantissa[component] = ucl::Reinterpret<uint, float>(sign);
        } else {
          int e = ucl::Convert<int>(max(exponent, 1u)) - 127;
          if (exponent == 0u) {
            while ((fraction & 0x00800000u) == 0u) {
              fraction <<= 1u;
              e -= 1;
            }
          }
          mantissa[component] = ucl::Reinterpret<uint, float>(
              sign | 0x3f800000u | (fraction & 0x007fffffu));
          power[component] = e;
        }
      }
      float a = mantissa.x * mantissa.y;
      float b = mantissa.z * mantissa.w;
      int pa = power.x + power.y;
      int pb = power.z + power.w;
      if (a == 0.0f) { pa = -512; }
      if (b == 0.0f) { pb = -512; }
      int peak = max(pa, pb);
      int da = pa - peak;
      int db = pb - peak;
      float combined = (a * exp2(ucl::Convert<float>(max(da, -100))) +
                        b * exp2(ucl::Convert<float>(max(db, -100)))) * args.scale_mantissa;
      if (nonfinite) {
        // With an infinity or NaN the finite product's magnitude is
        // immaterial. Normal mantissas distinguish signed zero from tiny
        // nonzero operands without relying on denormal arithmetic.
        combined = (a + b) * args.scale_mantissa;
      }
      uint combined_bits = ucl::Reinterpret<float, uint>(combined);
      uint sign = combined_bits & 0x80000000u;
      uint exponent = (combined_bits >> 23u) & 0xffu;
      uint fraction = combined_bits & 0x007fffffu;
      uint output_bits = combined_bits;
      if (!nonfinite && exponent != 0u && exponent != 255u) {
        int e = ucl::Convert<int>(exponent) - 127 + peak + args.scale_exponent;
        if (e > 127) {
          output_bits = sign | 0x7f800000u;
        } else if (e >= -126) {
          output_bits = sign | (ucl::Convert<uint>(e + 127) << 23u) | fraction;
        } else {
          // Round into the BF16 subnormal range directly instead of
          // producing a denormal through FP32 arithmetic.
          output_bits = sign;
          if (e >= -134) {
            uint shift = ucl::Convert<uint>(16 - 126 - e);
            uint significand = fraction | 0x00800000u;
            uint midpoint = 1u << (shift - 1u);
            uint truncated = significand >> shift;
            uint remainder = significand & ((1u << shift) - 1u);
            if (remainder > midpoint || (remainder == midpoint && (truncated & 1u) != 0u)) {
              truncated += 1u;
            }
            output_bits |= truncated << 16u;
          }
        }
      }
      rotated[lane] = ucl::Reinterpret<uint, float>(output_bits);
"#;

const FP32_START: &str = r#"
      float orthogonal = partner[other % 4];
      if (!high) { orthogonal = -orthogonal; }
"#;

const FP32_SCALE: &str = r#"
      c *= args.rope_scale;
      s *= args.rope_scale;
"#;

const FP32_ARITHMETIC: &str = r#"
      rotated[lane] = current[lane] * c + orthogonal * s;
"#;

const FINISH: &str = r#"
    }
  }
  args.output.Write(rotated, row, 0, slice, 0);
}
"#;

fn compile_graph(
    api: &Api,
    geometry: [i32; 13],
    multimodal: bool,
) -> Result<crate::drift::HostExecutable> {
    let [
        batch,
        sequence,
        heads,
        width,
        rotary,
        cache_rows,
        flags,
        layout,
        section_t,
        section_h,
        section_w,
        scale,
        storage,
    ] = geometry;
    let scale = if multimodal {
        f32::from_bits(scale as u32)
    } else {
        1.0
    };
    let format = match storage {
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => None,
    };
    let bfloat = storage == 2;
    let indexed = flags & 4 != 0;
    let tokens = batch * sequence;
    let shape = [1, 1, tokens * heads, width];
    let cache = [1, 1, cache_rows, rotary / 2];
    let elements = tokens * heads * width;
    let mut builder = Builder::new(api)?;
    let (activation, original) = if let Some(format) = format {
        let words = builder.word_input([1, 1, 1, (elements + 1) / 2])?;
        (
            builder.cast_float16_words(words, elements, format, true)?,
            Some(words),
        )
    } else {
        (builder.float_input(shape)?, None)
    };
    let activation = builder.reshape(activation, shape)?;
    let cosine = builder.flat_float_input(cache_rows * (rotary / 2), format)?;
    let cosine = builder.reshape(cosine, cache)?;
    let sine = builder.flat_float_input(cache_rows * (rotary / 2), format)?;
    let sine = builder.reshape(sine, cache)?;
    let mut inputs = vec![(c"src", activation), (c"cosine", cosine), (c"sine", sine)];
    if indexed {
        let position_count = tokens * if multimodal { 3 } else { 1 };
        inputs.push((c"position", builder.word_input([1, 1, 1, position_count])?));
    }
    let token = if flags & 1 != 0 {
        "int token = (row / (args.sequence * args.heads)) * args.sequence + row % args.sequence;\n"
    } else {
        "int token = row / args.heads;\n"
    };
    let mut parts = vec![START, token];
    if indexed && !multimodal {
        parts.push(POSITION);
    }
    parts.push(ROTATE);
    if multimodal {
        parts.extend([
            if layout == 0 {
                SECTION_CONTIGUOUS
            } else {
                SECTION_INTERLEAVED
            },
            MULTIMODAL_POSITION,
        ]);
    }
    parts.push(READ_PARTNER);
    if bfloat {
        parts.push(BFLOAT_START);
        if scale == 1.0 {
            parts.push(BFLOAT_FAST);
        }
        parts.push(BFLOAT_ARITHMETIC);
    } else {
        parts.push(FP32_START);
        if scale != 1.0 {
            parts.push(FP32_SCALE);
        }
        parts.push(FP32_ARITHMETIC);
    }
    parts.push(FINISH);
    let (mantissa, exponent) = if scale == 0.0 {
        (scale, 0)
    } else {
        // Every finite FP32 value, including its subnormals, is normal in FP64.
        let exponent = ((f64::from(scale).to_bits() >> 52) & 0x7ff) as i32 - 1022;
        ((f64::from(scale) / 2.0f64.powi(exponent)) as f32, exponent)
    };
    let float = |v: f32| format!("ucl::Reinterpret<uint, float>(0x{:08x}u)", v.to_bits());
    let mut code = parts.concat();
    for (name, value) in [
        ("sequence", sequence),
        ("heads", heads),
        ("rotary", rotary),
        ("interleaved", i32::from(flags & 2 != 0)),
        ("tokens", tokens),
        ("section_th", section_t + section_h),
        ("section_t", section_t),
        ("section_h", section_h),
        ("section_w", section_w),
        ("scale_exponent", exponent),
    ] {
        code = code.replace(&format!("args.{name}"), &value.to_string());
    }
    let code = code
        .replace("args.rope_scale", &float(scale))
        .replace("args.scale_mantissa", &float(mantissa));
    let result = builder.named_shader(&inputs, shape, &code)?;
    let result = if let Some(format) = format {
        let flat = builder.reshape(result, [1, 1, 1, elements])?;
        let packed = builder.cast_float16_words(flat, elements, format, false)?;
        if rotary < width {
            let words = (elements + 1) / 2;
            let grid = word_grid(words as usize);
            let shader = flat_program(grid, &[PRESERVE_TAIL])
                .replace("ROTARY_WIDTH", &rotary.to_string())
                .replace("HEAD_WIDTH", &width.to_string());
            builder.named_word_shader(
                [
                    (c"packed", packed),
                    (c"original", original.expect("packed activation")),
                ],
                [1, 1, 1, words],
                Some(grid),
                &shader,
            )?
        } else {
            packed
        }
    } else {
        result
    };
    builder.finish(&[result])
}

// A partial rotation preserves untouched input bits, even signaling NaNs.
const PRESERVE_TAIL: &str = r#"
  int4 packed_word = args.packed.Read(0, 0, slice);
  int4 original = args.original.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    int element = word * 2;
    uint mask = 0u;
    if (element % HEAD_WIDTH >= ROTARY_WIDTH) mask |= 0xffffu;
    if ((element + 1) % HEAD_WIDTH >= ROTARY_WIDTH) mask |= 0xffff0000u;
    uint a = ucl::Reinterpret<int, uint>(packed_word[lane]);
    uint b = ucl::Reinterpret<int, uint>(original[lane]);
    packed_word[lane] = ucl::Reinterpret<uint, int>((a & ~mask) | (b & mask));
  }
  args.output.Write(packed_word, 0, 0, slice);
}
"#;
