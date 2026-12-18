//! GPU elementary operators that round intermediate values to tensor storage.

use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMetadata, TensorMut, TensorView};
use nxrt_ir::{Attribute, DataType, Dim, Graph, Node};

use super::{
    Backend, DeviceGraph, diagnostic,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, Value, WordFormat, word_grid},
    word_buffer::{WordInput, with_word_output},
};

#[derive(Clone, Copy)]
enum Op {
    SwishGate { alpha: f32 },
    BiasAdd,
    IsAllFinite { flags: i32 },
    ScaledSiLU { alpha: f32 },
}

pub(super) struct Spec {
    op: Op,
    dtype: DataType,
    name: &'static str,
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        DataType::Float64 if cfg!(target_endian = "little") => Some(3),
        _ => None,
    }
}

impl Spec {
    pub(super) fn claim(node: &Node, graph: &Graph, opset: u64) -> Option<Self> {
        let standard_swish = crate::elementwise::swish_alpha(node, opset);
        if standard_swish.is_none() && (node.domain() != "com.microsoft" || opset < 1) {
            return None;
        }
        let [Some(output)] = node.outputs() else {
            return None;
        };
        let x = graph.value(*node.inputs().first()?.as_ref()?);
        let output = graph.value(*output);
        let alpha = |default| match node.attr("alpha") {
            None => Some(default),
            Some(Attribute::Float(value)) => Some(*value),
            _ => None,
        };
        let flag = |name| match node.attr(name) {
            None => Some(false),
            Some(Attribute::Int(value)) => Some(*value != 0),
            _ => None,
        };
        let compatible = |a: &[Dim], b: &[Dim]| {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(a, b)| !matches!((a, b), (Dim::Static(a), Dim::Static(b)) if a != b))
        };
        let kind = storage(x.dtype())?;
        let (op, name) = match (node.op_type.as_str(), node.inputs()) {
            ("Swish", [Some(_)]) if matches!(kind, 1 | 2) => (
                Op::SwishGate {
                    alpha: standard_swish?,
                },
                "Swish",
            ),
            ("QuickGelu", [Some(_)]) if kind < 3 => (
                Op::SwishGate {
                    alpha: alpha(1.702)?,
                },
                "QuickGelu",
            ),
            ("BiasAdd", [Some(_), Some(bias), Some(skip)]) if kind < 2 => {
                let bias = graph.value(*bias);
                let skip = graph.value(*skip);
                if bias.dtype() != x.dtype()
                    || skip.dtype() != x.dtype()
                    || x.shape().len() != 3
                    || !compatible(&x.shape()[2..], bias.shape())
                    || !compatible(x.shape(), skip.shape())
                {
                    return None;
                }
                (Op::BiasAdd, "BiasAdd")
            }
            ("IsAllFinite", inputs) if !inputs.is_empty() => {
                if inputs
                    .iter()
                    .any(|id| id.is_none_or(|id| graph.value(id).dtype() != x.dtype()))
                {
                    return None;
                }
                let nan = flag("isnan_only")?;
                let inf = flag("isinf_only")?;
                if nan && inf {
                    return None;
                }
                (
                    Op::IsAllFinite {
                        flags: i32::from(nan) + 2 * i32::from(inf),
                    },
                    "IsAllFinite",
                )
            }
            ("ScaledSiLU", [Some(_)] | [Some(_), None]) if kind < 3 => {
                (Op::ScaledSiLU { alpha: alpha(1.0)? }, "ScaledSiLU")
            }
            ("ScaledSiLU", [Some(_), Some(scale)]) if kind < 3 => {
                let scale = graph.value(*scale);
                if !scale.shape().is_empty() || storage(scale.dtype())? == 3 {
                    return None;
                }
                (Op::ScaledSiLU { alpha: alpha(1.0)? }, "ScaledSiLU")
            }
            _ => return None,
        };
        if node.attributes.keys().any(|attribute| match op {
            Op::SwishGate { .. } | Op::ScaledSiLU { .. } => attribute != "alpha",
            Op::BiasAdd => true,
            Op::IsAllFinite { .. } => !matches!(attribute.as_str(), "isnan_only" | "isinf_only"),
        }) {
            return None;
        }
        match op {
            Op::IsAllFinite { .. }
                if output.dtype() == DataType::Bool && output.shape().is_empty() => {}
            Op::IsAllFinite { .. } => return None,
            _ if output.dtype() == x.dtype() && compatible(output.shape(), x.shape()) => {}
            _ => return None,
        }
        Some(Self {
            op,
            dtype: x.dtype(),
            name,
        })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(Elementary {
            spec: self,
            backend,
            compiled: Mutex::new(None),
        })
    }
}

#[derive(PartialEq, Eq)]
struct Geometry {
    config: [i32; 5],
    counts: Vec<i32>,
}

struct Elementary {
    spec: Spec,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Geometry, DeviceGraph)>>,
}

impl Elementary {
    fn fail(&self, detail: impl std::fmt::Display) -> EpError {
        EpError::KernelFailed(format!("ML Drift {}: {detail}", self.spec.name))
    }

    fn geometry(&self, inputs: &[TensorView], output: &TensorMut) -> Result<Geometry> {
        let x = inputs
            .first()
            .ok_or_else(|| self.fail("bind the input tensor"))?;
        let kind = storage(self.spec.dtype).ok_or_else(|| self.fail("unsupported storage type"))?;
        let mut counts = Vec::with_capacity(inputs.len());
        for input in inputs.iter().filter(|input| !input.is_absent()) {
            if !input.is_contiguous() || !input.device.is_host_accessible() {
                return Err(self.fail("bind dense host-accessible inputs"));
            }
            let count = input.validate()?;
            if count > (i32::MAX - 3) as usize / if kind == 3 { 2 } else { 1 } {
                return Err(self.fail("input exceeds signed GPU indexing limits"));
            }
            counts.push(count as i32);
        }
        if output.is_absent() || !output.is_contiguous() || !output.device.is_host_accessible() {
            return Err(self.fail("bind a dense host-accessible output"));
        }
        output.validate()?;
        let config = match self.spec.op {
            Op::IsAllFinite { flags } => {
                if output.dtype != DataType::Bool
                    || !output.shape.is_empty()
                    || inputs
                        .iter()
                        .any(|input| input.is_absent() || input.dtype != self.spec.dtype)
                {
                    return Err(
                        self.fail("bind homogeneous float inputs and one scalar BOOL output")
                    );
                }
                [3, kind, flags, 0, -1]
            }
            op => {
                if x.is_absent()
                    || output.dtype != self.spec.dtype
                    || output.shape != x.shape
                    || x.dtype != self.spec.dtype
                {
                    return Err(
                        self.fail("bind an output matching the first input's shape and dtype")
                    );
                }
                match op {
                    Op::SwishGate { alpha } => {
                        if inputs.len() != 1 {
                            return Err(self.fail("bind one data operand"));
                        }
                        [0, kind, alpha.to_bits() as i32, 0, -1]
                    }
                    Op::BiasAdd => {
                        let [_, bias, skip] = inputs else {
                            return Err(self.fail("bind X, bias and skip"));
                        };
                        if x.shape.len() != 3
                            || bias.shape != [x.shape[2]]
                            || skip.shape != x.shape
                            || bias.dtype != x.dtype
                            || skip.dtype != x.dtype
                        {
                            return Err(self.fail(
                                "bind X[N,S,C], bias[C] and skip[N,S,C] with matching types",
                            ));
                        }
                        let channels = i32::try_from(x.shape[2]).map_err(|_| {
                            self.fail("channel count exceeds signed GPU indexing limits")
                        })?;
                        [1, kind, 0, channels, -1]
                    }
                    Op::ScaledSiLU { alpha } => {
                        let scale = inputs.get(1).filter(|input| !input.is_absent());
                        let scale_kind = if let Some(scale) = scale {
                            if !scale.shape.is_empty() {
                                return Err(self.fail("bind scale as a scalar"));
                            }
                            storage(scale.dtype)
                                .filter(|&storage| storage < 3)
                                .ok_or_else(|| self.fail("bind FP32, FP16, or BF16 scale"))?
                        } else {
                            -1
                        };
                        [2, kind, alpha.to_bits() as i32, 0, scale_kind]
                    }
                    Op::IsAllFinite { .. } => unreachable!(),
                }
            }
        };
        Ok(Geometry { config, counts })
    }
}

impl Kernel for Elementary {
    fn supports_metadata_output_shapes(&self) -> bool {
        matches!(self.spec.op, Op::SwishGate { .. })
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if !self.supports_metadata_output_shapes() {
            return Ok(None);
        }
        let [input] = inputs else {
            return Err(self.fail("bind one data operand"));
        };
        if !input.present || input.dtype != self.spec.dtype {
            return Err(self.fail(format!("bind a present {:?} data operand", self.spec.dtype)));
        }
        Ok(Some(vec![input.shape.to_vec()]))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [output] = outputs else {
            return Err(self.fail("bind one output tensor"));
        };
        let mut geometry = self.geometry(inputs, output)?;
        let finite = matches!(self.spec.op, Op::IsAllFinite { .. });
        if finite {
            geometry.counts.retain(|&count| count != 0);
            if geometry.counts.is_empty() {
                // SAFETY: validated scalar BOOL host output has one writable byte.
                unsafe { output.data_ptr_mut::<u8>().write(1) };
                return Ok(());
            }
        } else if output.byte_size() == 0 {
            return Ok(());
        }
        let buffers: Vec<_> = inputs
            .iter()
            .filter(|input| !input.is_absent() && input.byte_size() > 0)
            .map(|input| {
                // SAFETY: dense nonempty storage has been validated and the input is borrowed.
                WordInput::new(unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                })
            })
            .collect();
        let pointers: Vec<_> = buffers.iter().map(|input| input.as_ptr().cast()).collect();
        let mut error = [0; 1024];
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| self.fail("compiled kernel cache unavailable; recreate the session"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                let handle = compile(&self.backend.builder_api, &geometry)?;
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let output_bytes = output.byte_size();
        // SAFETY: each buffer covers the corresponding port, and execution completes synchronously.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), output_bytes, |destination| {
                let status = graph
                    .handle
                    .run(&pointers, &[destination.cast()], &mut error);
                if status != 0 {
                    return Err(diagnostic(self.spec.name, &error));
                }
                Ok(())
            })
        }
    }
}

const FINITE_LOOP: &str = r#"
  int4 accepted = ucl::Init<int4>(1);
  for (int lane = 0; lane < 4; ++lane) {
    int cell = slice * 4 + lane;
    if (cell >= args.output.Channels()) continue;
    int base = cell * 64;
    for (int i = base; i < base + min(64, args.count - base); ++i) {
"#;

const CHECK_FLAG: &str = r#"
      if (args.src.Read(0, 0, i / 4)[i % 4] == 0) { accepted[lane] = 0; break; }
"#;

const READ_FLOAT: &str = r#"
      uint bits = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, i / 4)[i % 4]);
      bool special = (bits & 0x7f800000u) == 0x7f800000u;
      bool nan = (bits & 0x007fffffu) != 0u;
"#;

const READ_SHORT: &str = r#"
      int word = i / 2;
      uint pair = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, word / 4)[word % 4]);
      uint bits = (pair >> ucl::Convert<uint>(16 * (i % 2))) & 0xffffu;
"#;

const CHECK_HALF: &str = r#"
      bool special = (bits & 0x7c00u) == 0x7c00u;
      bool nan = (bits & 0x03ffu) != 0u;
"#;

const CHECK_BFLOAT: &str = r#"
      bool special = (bits & 0x7f80u) == 0x7f80u;
      bool nan = (bits & 0x007fu) != 0u;
"#;

const READ_DOUBLE: &str = r#"
      int word = i * 2;
      int4 words = args.src.Read(0, 0, word / 4);
      uint low = ucl::Reinterpret<int, uint>(words[word % 4]);
      uint high = ucl::Reinterpret<int, uint>(words[word % 4 + 1]);
      bool special = (high & 0x7ff00000u) == 0x7ff00000u;
      bool nan = (high & 0x000fffffu) != 0u || low != 0u;
"#;

const REJECT_FINITE: &str = r#"
      if (special && (args.flags == 0 || (args.flags == 1 && nan) ||
          (args.flags == 2 && !nan))) { accepted[lane] = 0; break; }
"#;

const FINITE_END: &str = r#"
    }
  }
  args.output.Write(accepted, 0, 0, slice);
"#;

const MERGE_FINITE: &str = r#"
  args.output.Write(args.left.Read(0, 0, 0) & args.right.Read(0, 0, 0), 0, 0, 0);
"#;

const BIAS: &str = r#"
  float4 result = args.x.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i < args.output.Channels()) {
      int index = i % args.channels;
      result[lane] += args.y.Read(0, 0, index / 4)[index % 4];
    }
  }
  args.output.Write(result, 0, 0, slice);
 "#;

const ADD: &str = r#"
  args.output.Write(args.x.Read(0, 0, slice) + args.y.Read(0, 0, slice), 0, 0, slice);
"#;

const SCALE: &str = r#"
  args.output.Write(args.x.Read(0, 0, slice) * args.y.Read(0, 0, 0).x, 0, 0, slice);
"#;

const SIGMOID: &str = r#"
  float4 value = args.x.Read(0, 0, slice);
  float4 e = exp(-fabs(value));
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    float numerator = 1.0f;
    if (value[lane] < 0.0f) numerator = e[lane];
    result[lane] = numerator / (1.0f + e[lane]);
  }
  args.output.Write(result, 0, 0, slice);
"#;

const MULTIPLY: &str = r#"
  args.output.Write(args.x.Read(0, 0, slice) * args.y.Read(0, 0, slice), 0, 0, slice);
"#;

fn word_format(storage: i32) -> Option<WordFormat> {
    match storage {
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => None,
    }
}

fn round(builder: &mut Builder<'_>, value: Value, count: i32, storage: i32) -> Result<Value> {
    if let Some(format) = word_format(storage) {
        let packed = builder.cast_float16_words(value, count, format, false)?;
        builder.cast_float16_words(packed, count, format, true)
    } else {
        Ok(value)
    }
}

fn stage(
    builder: &mut Builder<'_>,
    count: i32,
    inputs: &[(&std::ffi::CStr, Value)],
    expression: &str,
) -> Result<Value> {
    let grid = word_grid(count as usize);
    let source = flat_program(grid, &[expression, "}"]);
    builder.named_shader_grid(inputs, [1, 1, 1, count], Some(grid), &source)
}

fn compile(api: &Api, geometry: &Geometry) -> Result<crate::drift::HostExecutable> {
    let [op, storage, parameter, channels, scale_storage] = geometry.config;
    let mut builder = Builder::new(api)?;
    if op == 3 {
        return compile_finite(builder, &geometry.counts, storage, parameter);
    }
    let count = geometry.counts[0];
    let x = builder.flat_float_input(count, word_format(storage))?;
    let output = if op == 1 {
        let bias = builder.flat_float_input(channels, word_format(storage))?;
        let skip = builder.flat_float_input(count, word_format(storage))?;
        let expression = BIAS.replace("args.channels", &channels.to_string());
        let biased = stage(&mut builder, count, &[(c"x", x), (c"y", bias)], &expression)?;
        let rounded = round(&mut builder, biased, count, storage)?;
        stage(&mut builder, count, &[(c"x", rounded), (c"y", skip)], ADD)?
    } else {
        let factor = if scale_storage >= 0 {
            builder.flat_float_input(1, word_format(scale_storage))?
        } else {
            let constant = builder.float_constant([1; 4], &[f32::from_bits(parameter as u32)])?;
            if op == 0 {
                round(&mut builder, constant, 1, storage)?
            } else {
                constant
            }
        };
        let scaled = stage(&mut builder, count, &[(c"x", x), (c"y", factor)], SCALE)?;
        let z = round(&mut builder, scaled, count, storage)?;
        let gate = stage(&mut builder, count, &[(c"x", z)], SIGMOID)?;
        let gate = round(&mut builder, gate, count, storage)?;
        let basis = if op == 0 { x } else { z };
        stage(
            &mut builder,
            count,
            &[(c"x", basis), (c"y", gate)],
            MULTIPLY,
        )?
    };
    builder.finish_flat_float(output, count, word_format(storage))
}

fn finite_chunks(
    builder: &mut Builder<'_>,
    input: Value,
    count: i32,
    storage: i32,
    flags: i32,
) -> Result<Value> {
    let chunks = 1 + (count - 1) / 64;
    let grid = word_grid(chunks as usize);
    let mut parts = vec![FINITE_LOOP];
    match storage {
        -1 => parts.push(CHECK_FLAG),
        0 => parts.push(READ_FLOAT),
        1 => parts.extend([READ_SHORT, CHECK_HALF]),
        2 => parts.extend([READ_SHORT, CHECK_BFLOAT]),
        _ => parts.push(READ_DOUBLE),
    }
    if storage >= 0 {
        parts.push(REJECT_FINITE);
    }
    parts.extend([FINITE_END, "}"]);
    let source = flat_program(grid, &parts)
        .replace("args.count", &count.to_string())
        .replace("args.flags", &flags.to_string());
    builder.named_word_shader([(c"src", input)], [1, 1, 1, chunks], Some(grid), &source)
}

fn compile_finite(
    mut builder: Builder<'_>,
    counts: &[i32],
    storage: i32,
    flags: i32,
) -> Result<crate::drift::HostExecutable> {
    let mut scalars = Vec::with_capacity(counts.len());
    for &count in counts {
        let words = match storage {
            1 | 2 => (count + 1) / 2,
            3 => count * 2,
            _ => count,
        };
        let input = builder.word_input([1, 1, 1, words])?;
        let mut value = finite_chunks(&mut builder, input, count, storage, flags)?;
        let mut chunks = 1 + (count - 1) / 64;
        while chunks > 1 {
            value = finite_chunks(&mut builder, value, chunks, -1, 0)?;
            chunks = 1 + (chunks - 1) / 64;
        }
        scalars.push(value);
    }
    let source = flat_program([1; 3], &[MERGE_FINITE, "}"]);
    while scalars.len() > 1 {
        scalars = scalars
            .chunks(2)
            .map(|pair| match pair {
                [left, right] => builder.named_word_shader(
                    [(c"left", *left), (c"right", *right)],
                    [1; 4],
                    Some([1; 3]),
                    &source,
                ),
                [last] => Ok(*last),
                _ => unreachable!("chunks of two are nonempty"),
            })
            .collect::<Result<_>>()?;
    }
    builder.finish(&scalars)
}
