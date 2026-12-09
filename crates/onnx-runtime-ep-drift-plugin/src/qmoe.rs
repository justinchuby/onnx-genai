use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape, as_static_shape,
    moe::{Activation, DEFAULT_SWIGLU_LIMIT, validate_moe_activation_attributes},
};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, Value, WordFormat, word_grid},
    word_buffer::{WordInput, with_word_output},
};

const BANK_SLOTS: [usize; 4] = [2, 3, 5, 6];

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "com.microsoft" && node.op_type == "QMoE" && opset == 1
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    if let Some(concrete) = shapes
        .iter()
        .map(|shape| as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
    {
        return Spec::parse(node, &concrete).is_some_and(|spec| spec.supports(dtypes));
    }

    // The feature widths and banks must be known. Row counts can vary from
    // prefill to decode; exact flattened counts are checked at execution.
    let Some(mut probe) = shapes
        .iter()
        .enumerate()
        .map(|(slot, shape)| {
            if slot < 2 {
                Some(vec![1, shape.last()?.as_static()?])
            } else {
                as_static_shape(shape)
            }
        })
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    // Absent optional operands carry no shape even when other slots are symbolic.
    for (slot, shape) in node.inputs.iter().zip(&mut probe) {
        if slot.is_none() {
            shape.clear();
        }
    }
    Spec::parse(node, &probe).is_some_and(|spec| spec.supports(dtypes))
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(QMoe {
        node: node.clone(),
        backend,
        constants: [false; 4],
        graphs: Mutex::new([None, None, None]),
    })
}

struct Spec {
    geometry: [i32; 13],
    activation: [f32; 3],
    shapes: Vec<Option<Vec<usize>>>,
}

impl Spec {
    fn parse(node: &Node, shapes: &[Vec<usize>]) -> Option<Self> {
        if !matches!(node.outputs.as_slice(), [Some(_)])
            || !matches!(
                node.inputs.as_slice(),
                [Some(_), Some(_), Some(_), Some(_), _, Some(_), Some(_), ..]
            )
            || node.inputs.iter().skip(8).any(Option::is_some)
        {
            return None;
        }
        let (mut bits, mut block, mut k, mut fusion, mut normalize) = (4, 0, 1, 0, 0);
        let (mut name, mut alpha, mut beta, mut limit) = ("relu", 1.0, 0.0, DEFAULT_SWIGLU_LIMIT);
        for (key, value) in &node.attributes {
            match key.as_str() {
                "expert_weight_bits" => bits = value.as_int()?,
                "block_size" => block = value.as_int()?,
                "k" => k = value.as_int()?,
                "swiglu_fusion" => fusion = value.as_int()?,
                "normalize_routing_weights" => normalize = value.as_int()?,
                "activation_type" => name = value.as_str()?,
                "activation_alpha" => alpha = value.as_float()?,
                "activation_beta" => beta = value.as_float()?,
                "swiglu_limit" => limit = value.as_float()?,
                // The CUDA EP uses this nxrt scheduling hint to select GEMV or
                // GEMM. Drift uses the same projection kernel for both regimes.
                "prefill_min_tokens" if value.as_int()? >= 2 => {}
                "quant_type" if value.as_str()? == "int" => {}
                "weights_prepacked" | "use_sparse_mixer" if value.as_int()? == 0 => {}
                _ => return None,
            }
        }
        let activation =
            validate_moe_activation_attributes(name, fusion, alpha, beta, limit).ok()?;
        if !matches!(bits, 4 | 8)
            || !matches!(normalize, 0 | 1)
            || (activation.activation == Activation::Swiglu && fusion == 0)
        {
            return None;
        }
        let block = usize::try_from(block).ok()?;
        if block != 0 && (block < 16 || !block.is_power_of_two()) {
            return None;
        }
        let pack = 8 / bits as usize;
        let [prefix @ .., hidden] = shapes.first()?.as_slice() else {
            return None;
        };
        let &[experts, fc1, packed_hidden] = shapes.get(2)?.as_slice() else {
            return None;
        };
        let &[experts2, fc2, packed_inter] = shapes.get(5)?.as_slice() else {
            return None;
        };
        let [router_prefix @ .., router_experts] = shapes.get(1)?.as_slice() else {
            return None;
        };
        let router_rows = router_prefix
            .iter()
            .try_fold(1usize, |count, dim| count.checked_mul(*dim))?;
        let k = usize::try_from(k).ok()?;
        let factor = if fusion == 0 { 1 } else { 2 };
        let inter = fc1 / factor;
        let rows = prefix
            .iter()
            .try_fold(1usize, |count, dim| count.checked_mul(*dim))?;
        if experts != experts2
            || k == 0
            || k > experts
            || fc1 % factor != 0
            || *hidden == 0
            || inter == 0
            || fc2 != *hidden
            || packed_hidden != hidden.div_ceil(pack)
            || packed_inter != inter.div_ceil(pack)
            || rows != router_rows
            || experts != *router_experts
            || (block != 0 && (hidden % block != 0 || inter % block != 0))
        {
            return None;
        }
        let shape = |slot| {
            node.inputs
                .get(slot)
                .is_some_and(Option::is_some)
                .then(|| &shapes[slot])
        };
        let scale_shape = |slot: usize, width, groups| {
            shapes.get(slot).is_some_and(|s| {
                if block == 0 {
                    s.as_slice() == [experts, width]
                } else {
                    s.as_slice() == [experts, width, groups]
                }
            })
        };
        let groups1 = hidden.checked_div(block).unwrap_or(1);
        let groups2 = inter.checked_div(block).unwrap_or(1);
        if shapes.len() < node.inputs.len()
            || !scale_shape(3, fc1, groups1)
            || !scale_shape(6, fc2, groups2)
            || shape(4).is_some_and(|s| s.as_slice() != [experts, fc1])
            || shape(7).is_some_and(|s| s.as_slice() != [experts, fc2])
        {
            return None;
        }
        checked_dims(&[experts, fc1, *hidden])?;
        checked_dims(&[experts, fc2, inter])?;
        checked_dims(&[rows.max(1), k, inter])?;
        checked_dims(&[rows.max(1), k, 4])?;
        checked_dims(&[rows.max(1), experts])?;
        checked_dims(&[rows.max(1), *hidden])?;
        let biases = i32::from(shape(4).is_some()) | (i32::from(shape(7).is_some()) << 1);
        Some(Self {
            geometry: [
                rows as i32,
                *hidden as i32,
                fc1 as i32,
                inter as i32,
                experts as i32,
                k as i32,
                bits as i32,
                i32::try_from(block).ok()?,
                normalize as i32,
                activation.activation.kernel_id(),
                fusion as i32,
                biases,
                0,
            ],
            activation: [alpha, beta, limit],
            shapes: node
                .inputs
                .iter()
                .zip(shapes)
                .map(|(input, shape)| input.map(|_| shape.clone()))
                .collect(),
        })
    }

    fn supports(&self, dtypes: &[DataType]) -> bool {
        let Some(&dtype @ (DataType::Float32 | DataType::Float16 | DataType::BFloat16)) =
            dtypes.first()
        else {
            return false;
        };
        self.shapes.iter().enumerate().all(|(slot, shape)| {
            let expected = if matches!(slot, 2 | 5) {
                DataType::Uint8
            } else {
                dtype
            };
            shape.is_none() || dtypes.get(slot) == Some(&expected)
        })
    }
}

type SpecializedGraph = ([i32; 13], DeviceGraph);

struct QMoe {
    node: Node,
    backend: Arc<Backend>,
    constants: [bool; 4],
    graphs: Mutex<[Option<SpecializedGraph>; 3]>,
}

impl Kernel for QMoe {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.constants = BANK_SLOTS.map(|slot| constants.get(slot) == Some(&true));
        self.graphs = Mutex::new([None, None, None]);
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
                "ML Drift QMoE requires matching dense host tensor bindings".into(),
            )
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let x = inputs.first().ok_or_else(invalid)?;
        let storage = match x.dtype {
            DataType::Float32 => 0,
            DataType::Float16 => 1,
            DataType::BFloat16 => 2,
            _ => return Err(invalid()),
        };
        let shapes: Vec<_> = inputs.iter().map(|view| view.shape.to_vec()).collect();
        let spec = Spec::parse(&self.node, &shapes).ok_or_else(invalid)?;
        if inputs.len() != spec.shapes.len()
            || output.dtype != x.dtype
            || output.shape != x.shape
            || output.is_absent()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(invalid());
        }
        output.validate()?;
        for (slot, (view, shape)) in inputs.iter().zip(&spec.shapes).enumerate() {
            let Some(shape) = shape else {
                if !view.is_absent() {
                    return Err(invalid());
                }
                continue;
            };
            let expected = if matches!(slot, 2 | 5) {
                DataType::Uint8
            } else {
                x.dtype
            };
            if view.shape != shape
                || view.dtype != expected
                || view.is_absent()
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
            {
                return Err(invalid());
            }
            view.validate()?;
        }
        if spec.geometry[0] == 0 {
            return Ok(());
        }
        let mut graphs = self
            .graphs
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift QMoE graph lock poisoned".into()))?;
        let mut error = [0; 1024];
        let mut geometry = spec.geometry;
        geometry[12] = storage as i32;
        let cache = &mut graphs[storage];
        let needs_compile = !cache.as_ref().is_some_and(|(key, _)| *key == geometry);
        let is_constant = |slot| {
            BANK_SLOTS
                .iter()
                .position(|&bank| bank == slot)
                .is_some_and(|index| self.constants[index])
        };
        let buffers: [Option<WordInput<'_>>; 8] = std::array::from_fn(|slot| {
            let view = inputs.get(slot)?;
            if view.is_absent() || (!needs_compile && is_constant(slot)) {
                return None;
            }
            // SAFETY: the checked binding is nonempty and contiguous host data.
            let bytes =
                unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), view.byte_size()) };
            Some(WordInput::new(bytes))
        });
        if needs_compile {
            let banks = std::array::from_fn(|index| {
                if self.constants[index] {
                    buffers[BANK_SLOTS[index]].as_ref().map(WordInput::words)
                } else {
                    None
                }
            });
            let handle = compile(&self.backend.builder_api, geometry, spec.activation, banks)?;
            super::region::record_resident_initializers(
                self.constants.iter().filter(|&&value| value).count(),
            );
            *cache = Some((
                geometry,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cache.as_ref().ok_or_else(invalid)?;
        let ports: Vec<*const c_void> = buffers
            .iter()
            .enumerate()
            .filter(|(slot, _)| !is_constant(*slot))
            .filter_map(|(_, port)| port.as_ref().map(|data| data.as_ptr().cast()))
            .collect();
        // SAFETY: the validated bindings and port buffers stay live until synchronous completion.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), output.byte_size(), |dst| {
                let code = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    ports.as_ptr(),
                    [dst.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if code == 0 {
                    Ok(())
                } else {
                    Err(diagnostic("execute QMoE", &error))
                }
            })
        }
    }
}

const ROUTE: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.width) return;
  int row = ucl::GetGlobalId<1>() * args.width + x;
  if (row >= args.rows) return;
  int base = row * args.experts;
  float max_score = ucl::Reinterpret<uint, float>(0xff800000u);
  for (int expert = 0; expert < args.experts; ++expert) {
    int at = base + expert;
    max_score = max(max_score, args.router.Read(0, 0, at / 4)[at % 4]);
  }
  float all_sum = 0.0f;
  if (args.normalize == 0) {
    for (int expert = 0; expert < args.experts; ++expert) {
      int at = base + expert;
      all_sum += exp(args.router.Read(0, 0, at / 4)[at % 4] - max_score);
    }
  }
  uint previous_key = 0u;
  int previous_expert = -1;
  for (int slot = 0; slot < args.count; ++slot) {
    uint best = 0u;
    int selected = -1;
    float selected_score = 0.0f;
    for (int expert = 0; expert < args.experts; ++expert) {
      int at = base + expert;
      float score = args.router.Read(0, 0, at / 4)[at % 4];
      uint key = ucl::Reinterpret<float, uint>(score);
      if ((key & 0x7fffffffu) == 0u) {
        key = 0u;
      }
      if ((key & 0x80000000u) != 0u) {
        key = ~key;
      } else {
        key = key | 0x80000000u;
      }
      bool eligible = slot == 0 || key < previous_key ||
                      (key == previous_key && expert > previous_expert);
      if (eligible && (selected < 0 || key > best)) {
        best = key;
        selected = expert;
        selected_score = score;
      }
    }
    float numerator = exp(selected_score - max_score);
    int4 route = ucl::Init<int4>(0);
    route.x = selected;
    route.y = ucl::Reinterpret<float, int>(numerator);
    route.z = ucl::Reinterpret<float, int>(all_sum);
    args.output.Write(route, 0, 0, row * args.count + slot);
    previous_key = best;
    previous_expert = selected;
  }
}
"#;

const DOT: &str = r#"
      int byte_index = weight_row * args.pitch + feature / args.pack;
      int word_index = byte_index / 4;
      uint word = ucl::Reinterpret<int, uint>(args.weight.Read(0, 0, word_index / 4)[word_index % 4]);
      int shift = (byte_index % 4) * 8 + (feature % args.pack) * args.bits;
      int q = ucl::Convert<int>((word >> ucl::Convert<uint>(shift)) & ucl::Convert<uint>(args.mask));
      int scale_index = weight_row * args.groups + feature / args.block;
      float scale = args.scales.Read(0, 0, scale_index / 4)[scale_index % 4];
      int index = source_base + feature;
      float source = args.source.Read(0, 0, index / 4)[index % 4];
      sum += source * (ucl::Convert<float>(q - args.midpoint) * scale);
"#;

const BIAS: &str = r#"
    sum += args.bias.Read(0, 0, weight_row / 4)[weight_row % 4];
"#;

const FIRST: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int at = slice * 4 + lane;
    if (at >= args.output.Channels()) continue;
    int route_index = at / args.inter;
    int column = at % args.inter;
    int expert = args.routes.Read(0, 0, route_index).x;
    int source_base = (route_index / args.count) * args.hidden;
    float gate = 0.0f;
    float linear = 0.0f;
    int projections = 1;
    if (args.fusion != 0) {
      projections = 2;
    }
    for (int branch = 0; branch < projections; ++branch) {
      int weight_row = expert * args.fc1 + column;
      if (args.fusion == 1) {
        weight_row = expert * args.fc1 + 2 * column + branch;
      } else if (args.fusion == 2) {
        weight_row += branch * args.inter;
      }
      float sum = 0.0f;
      for (int feature = 0; feature < args.hidden; ++feature) {
"#;

const FIRST_END: &str = r#"
      if (branch == 0) {
        gate = sum;
      } else {
        linear = sum;
      }
    }
    if (args.function == 0) {
      gate = max(0.0f, gate);
    } else if (args.function == 1) {
      gate = 0.5f * gate * (1.0f + tanh(0.7978845608f * (gate + 0.044715f * gate * gate * gate)));
    } else if (args.function == 2) {
      gate = gate / (1.0f + exp(-gate));
    } else if (args.function == 3) {
      gate = min(gate, args.limit);
      linear = clamp(linear, -args.limit, args.limit);
      gate = gate / (1.0f + exp(-args.alpha * gate)) * (linear + args.beta);
    }
    result[lane] = gate;
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const SECOND: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int at = slice * 4 + lane;
    if (at >= args.output.Channels()) continue;
    int row = at / args.hidden;
    int column = at % args.hidden;
    float mixture = 0.0f;
    float denominator = 0.0f;
    if (args.normalize == 0) {
      denominator = ucl::Reinterpret<int, float>(args.routes.Read(0, 0, row * args.count).z);
    } else {
      for (int slot = 0; slot < args.count; ++slot) {
        denominator += ucl::Reinterpret<int, float>(args.routes.Read(0, 0, row * args.count + slot).y);
      }
    }
    for (int slot = 0; slot < args.count; ++slot) {
      int route_index = row * args.count + slot;
      int4 routing = args.routes.Read(0, 0, route_index);
      float weight = ucl::Reinterpret<int, float>(routing.y) / denominator;
      int source_base = route_index * args.inter;
      int weight_row = routing.x * args.hidden + column;
      float sum = 0.0f;
      for (int feature = 0; feature < args.inter; ++feature) {
"#;

const SECOND_END: &str = r#"
      mixture += weight * sum;
    }
    result[lane] = mixture;
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

fn flat(elements: i32) -> [i32; 4] {
    [1, 1, 1, elements]
}

fn word_bank(builder: &mut Builder<'_>, count: i32, bank: Option<&[u32]>) -> Result<Value> {
    if let Some(bank) = bank {
        // SAFETY: u32 and i32 have the same layout and every bit pattern is valid.
        let words = unsafe { std::slice::from_raw_parts(bank.as_ptr().cast(), bank.len()) };
        builder.word_constant(flat(count), words)
    } else {
        builder.word_input(flat(count))
    }
}

fn float_bank(
    builder: &mut Builder<'_>,
    count: i32,
    format: Option<WordFormat>,
    bank: Option<&[u32]>,
) -> Result<Value> {
    if let Some(format) = format {
        let bank = word_bank(builder, (count + 1) / 2, bank)?;
        builder.cast_float16_words(bank, count, format, true)
    } else if let Some(bank) = bank {
        // SAFETY: u32 and f32 have the same layout and every bit pattern is valid.
        let values = unsafe { std::slice::from_raw_parts(bank.as_ptr().cast(), bank.len()) };
        builder.float_constant(flat(count), values)
    } else {
        builder.float_input(flat(count))
    }
}

fn compile(
    api: &Api,
    [
        rows,
        hidden,
        fc1,
        inter,
        experts,
        k,
        bits,
        block,
        normalize,
        function,
        fusion,
        biases,
        storage,
    ]: [i32; 13],
    [alpha, beta, limit]: [f32; 3],
    [w1, s1, w2, s2]: [Option<&[u32]>; 4],
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let format = match storage {
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => None,
    };
    let mut builder = Builder::new(api)?;
    let pack = 8 / bits;
    let pitch = |count| (count - 1) / pack + 1;
    let group = |count| if block == 0 { count } else { block };
    let count = rows * hidden;
    let values = builder.flat_float_input(count, format)?;
    let router = builder.flat_float_input(rows * experts, format)?;
    let w1 = word_bank(
        &mut builder,
        (experts * fc1 * pitch(hidden) - 1) / 4 + 1,
        w1,
    )?;
    let s1 = float_bank(
        &mut builder,
        experts * fc1 * (hidden / group(hidden)),
        format,
        s1,
    )?;
    let b1 = if biases & 1 != 0 {
        Some(builder.flat_float_input(experts * fc1, format)?)
    } else {
        None
    };
    let w2 = word_bank(
        &mut builder,
        (experts * hidden * pitch(inter) - 1) / 4 + 1,
        w2,
    )?;
    let s2 = float_bank(
        &mut builder,
        experts * hidden * (inter / group(inter)),
        format,
        s2,
    )?;
    let b2 = if biases & 2 != 0 {
        Some(builder.flat_float_input(experts * hidden, format)?)
    } else {
        None
    };

    let route_width = rows.min(1024);
    let route_source = specialize(
        ROUTE.to_owned(),
        &[
            ("width", route_width),
            ("rows", rows),
            ("experts", experts),
            ("count", k),
            ("normalize", normalize),
        ],
    );
    let routes = builder.named_word_shader(
        [(c"router", router)],
        flat(rows * k * 4),
        Some([route_width, (rows - 1) / route_width + 1, 1]),
        &route_source,
    )?;
    let project = |builder: &mut Builder<'_>,
                   source,
                   weight,
                   scales,
                   bias,
                   features,
                   elements,
                   start,
                   end| {
        let grid = word_grid(elements as usize);
        let mut inputs = vec![
            (c"source", source),
            (c"routes", routes),
            (c"weight", weight),
            (c"scales", scales),
        ];
        if let Some(bias) = bias {
            inputs.push((c"bias", bias));
        }
        let template = flat_program(
            grid,
            &[
                start,
                DOT,
                "}\n",
                if bias.is_some() { BIAS } else { "" },
                end,
            ],
        );
        let shader = specialize(
            template,
            &[
                ("pitch", pitch(features)),
                ("pack", pack),
                ("bits", bits),
                ("mask", (1 << bits) - 1),
                ("midpoint", 1 << (bits - 1)),
                ("block", group(features)),
                ("groups", features / group(features)),
                ("hidden", hidden),
                ("inter", inter),
                ("count", k),
                ("fc1", fc1),
                ("function", function),
                ("fusion", fusion),
                ("normalize", normalize),
            ],
        );
        let scalar = |v: f32| format!("ucl::Reinterpret<uint, float>(0x{:08x}u)", v.to_bits());
        let shader = shader
            .replace("args.alpha", &scalar(alpha))
            .replace("args.beta", &scalar(beta))
            .replace("args.limit", &scalar(limit));
        builder.named_shader_grid(&inputs, flat(elements), Some(grid), &shader)
    };
    let activated = project(
        &mut builder,
        values,
        w1,
        s1,
        b1,
        hidden,
        rows * k * inter,
        FIRST,
        FIRST_END,
    )?;
    let output = project(
        &mut builder,
        activated,
        w2,
        s2,
        b2,
        inter,
        count,
        SECOND,
        SECOND_END,
    )?;
    builder.finish_flat_float(output, count, format)
}

fn specialize(mut code: String, constants: &[(&str, i32)]) -> String {
    for &(name, value) in constants {
        code = code.replace(&format!("args.{name}"), &value.to_string());
    }
    code
}
