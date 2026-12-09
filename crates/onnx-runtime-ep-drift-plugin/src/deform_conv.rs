//! GPU deformable convolution over ONNX NCHW tensors.

use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape,
    deform_conv::{self, Attributes, Geometry, INPUTS},
};

use super::{
    Backend, DeviceGraph, diagnostic,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, WordFormat, word_grid},
    word_buffer::{WordInput, with_word_output},
};

#[derive(PartialEq, Eq)]
struct Descriptor {
    batch: i32,
    input_channels: i32,
    output_channels: i32,
    groups: i32,
    offset_groups: i32,
    input: [i32; 2],
    output: [i32; 2],
    kernel: [i32; 2],
    strides: [i32; 2],
    dilations: [i32; 2],
    pads: [i32; 2],
    has_bias: i32,
    has_mask: i32,
    storage: i32,
}

pub(super) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "DeformConv"
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift DeformConv: {reason}"))
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) fn validate(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    dtypes: &[DataType],
) -> Result<()> {
    if opset < 19 || !matches!(node.outputs.as_slice(), [Some(_)]) {
        return Err(failure(
            "provide DeformConv opset 19 or newer with one output",
        ));
    }
    if node.attributes.keys().any(|key| {
        !matches!(
            key.as_str(),
            "group" | "offset_group" | "kernel_shape" | "strides" | "dilations" | "pads"
        )
    }) {
        return Err(failure(
            "remove attributes outside the standard DeformConv schema",
        ));
    }
    for (i, slot) in node.inputs.iter().enumerate() {
        if slot.is_none() {
            continue;
        }
        let rank = if i == 3 { 1 } else { 4 };
        if dtypes.get(i).copied().and_then(storage).is_none()
            || shapes.get(i).is_none_or(|shape| shape.len() != rank)
        {
            return Err(failure(format_args!(
                "bind {} as a rank-{rank} FP32, FP16, or BF16 tensor",
                INPUTS.get(i).unwrap_or(&"unexpected input")
            )));
        }
    }
    deform_conv::validate_claim(node, opset, shapes, dtypes).map_err(failure)
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(DeformConv {
        attrs: Attributes::parse(node).map_err(failure)?,
        opset,
        backend,
        graph: Mutex::new(None),
    }))
}

struct DeformConv {
    attrs: Attributes,
    opset: u64,
    backend: Arc<Backend>,
    graph: Mutex<Option<(Descriptor, DeviceGraph)>>,
}

impl DeformConv {
    fn descriptor(
        &self,
        g: &Geometry,
        has_bias: bool,
        has_mask: bool,
        storage: i32,
    ) -> Result<Descriptor> {
        let [y, x] = g.axes.as_slice() else {
            return Err(failure("bind rank-4 NCHW inputs for 2-D interpolation"));
        };
        let index = |value: usize| {
            i32::try_from(value).map_err(|_| failure("geometry exceeds signed GPU indexing limits"))
        };
        let pair = |y, x| Ok::<_, EpError>([index(y)?, index(x)?]);
        Ok(Descriptor {
            batch: index(g.output[0])?,
            input_channels: index(g.input_channels)?,
            output_channels: index(g.output[1])?,
            groups: index(self.attrs.group)?,
            offset_groups: index(self.attrs.offset_group)?,
            input: pair(y.input, x.input)?,
            output: pair(y.output, x.output)?,
            kernel: pair(y.kernel, x.kernel)?,
            strides: pair(y.stride, x.stride)?,
            dilations: pair(y.dilation, x.dilation)?,
            pads: pair(y.pad, x.pad)?,
            has_bias: i32::from(has_bias),
            has_mask: i32::from(has_mask),
            storage,
        })
    }
}

impl Kernel for DeformConv {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [output] = outputs else {
            return Err(failure("bind one output tensor"));
        };
        let slots = std::array::from_fn(|i| inputs.get(i).filter(|input| !input.is_absent()));
        let storage = storage(output.dtype)
            .ok_or_else(|| failure("bind matching FP32, FP16, or BF16 input and output tensors"))?;
        deform_conv::validate_types(
            self.opset,
            slots.map(|input| input.map(|input| input.dtype)),
            Some(output.dtype),
        )
        .map_err(failure)?;
        let g = self
            .attrs
            .resolve(slots.map(|input| input.map(|input| input.shape)))
            .map_err(failure)?;
        if g.axes.len() != 2
            || output.shape != g.output
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || output.is_absent()
        {
            return Err(failure(format_args!(
                "bind a dense host {:?} output of shape {:?} for a 2-D convolution",
                output.dtype, g.output
            )));
        }
        let elements = output.validate()?;
        if elements == 0 {
            return Ok(());
        }
        if elements > (i32::MAX - 3) as usize {
            return Err(failure("output exceeds signed GPU indexing limits"));
        }
        let mut source = Vec::with_capacity(inputs.len());
        for (slot, input) in slots.into_iter().enumerate() {
            let Some(input) = input else { continue };
            if !input.is_contiguous() || !input.device.device_type.is_host_accessible() {
                return Err(failure(format_args!(
                    "bind {} as a dense host tensor",
                    INPUTS[slot]
                )));
            }
            let elements = input.validate()?;
            if elements > (i32::MAX - 3) as usize {
                return Err(failure(format_args!(
                    "{} exceeds signed GPU indexing limits",
                    INPUTS[slot]
                )));
            }
            let bytes = if elements == 0 {
                &[]
            } else {
                // SAFETY: the validated host view covers these dense bytes.
                unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) }
            };
            source.push(WordInput::new(bytes));
        }
        let pointers: Vec<_> = source.iter().map(|buffer| buffer.as_ptr().cast()).collect();
        let descriptor = self.descriptor(&g, slots[3].is_some(), slots[4].is_some(), storage)?;
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| failure("compiled graph lock was poisoned; recreate the session"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == descriptor => graph,
            _ => {
                let handle = compile(&self.backend.builder_api, &descriptor)?;
                &cache
                    .insert((
                        descriptor,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let output_bytes = output.byte_size();
        // SAFETY: each word buffer covers the graph's validated port, and the
        // output view gives this synchronous call separate writable storage.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), output_bytes, |destination| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    pointers.as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    return Err(diagnostic("execute DeformConv", &error));
                }
                Ok(())
            })
        }
    }
}

const SAMPLE: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int element = 4 * slice + lane;
    if (element >= args.output.Channels()) continue;
    int point = element % args.output_area;
    int output_c = (element / args.output_area) % args.output_c;
    int batch = (element / args.output_area) / args.output_c;
    int group_start = (output_c / args.group_output_c) * args.group_input_c;
    int output_y = point / args.output_w;
    int output_x = point % args.output_w;
    int2 extents = ucl::Init<int2>(args.input_h, args.input_w);
    float acc = 0.0f;
    for (int local_c = 0; local_c < args.group_input_c; ++local_c) {
      int channel = group_start + local_c;
      int offset_group = channel / args.offset_input_c;
      for (int ky = 0; ky < args.kernel_h; ++ky) {
        for (int kx = 0; kx < args.kernel_w; ++kx) {
          int kernel_index = ky * args.kernel_w + kx;
          int mask_channel = batch * args.offset_planes_per_batch +
                             offset_group * args.kernel_area + kernel_index;
          int offset_index = (mask_channel * 2) * args.output_area + point;
          int next_offset = offset_index + args.output_area;
          float2 delta = ucl::Init<float2>(
              args.offsets.Read(0, 0, offset_index / 4)[offset_index % 4],
              args.offsets.Read(0, 0, next_offset / 4)[next_offset % 4]);
          float2 integral = floor(delta);
          float2 fraction = delta - integral;
          uint2 center = ucl::Init<uint2>(
              ucl::Convert<uint>(output_y) * ucl::Convert<uint>(args.stride_y) +
                  ucl::Convert<uint>(ky) * ucl::Convert<uint>(args.dilation_y) -
                  ucl::Convert<uint>(args.pad_y),
              ucl::Convert<uint>(output_x) * ucl::Convert<uint>(args.stride_x) +
                  ucl::Convert<uint>(kx) * ucl::Convert<uint>(args.dilation_x) -
                  ucl::Convert<uint>(args.pad_x));
          int2 lower = ucl::Init<int2>(0);
          bool valid = true;
          for (int dimension = 0; dimension < 2; ++dimension) {
            float shift = integral[dimension];
            if (!(shift > -4294967296.0f && shift < 4294967296.0f)) {
              valid = false;
              break;
            }
            // Compose the integer parts without losing spatial precision
            // when a large center and an opposite offset cancel.
            uint biased = center[dimension] ^ 0x80000000u;
            uint magnitude = ucl::Convert<uint>(fabs(shift));
            if (shift < 0.0f) {
              if (magnitude > biased) { valid = false; break; }
              biased -= magnitude;
            } else {
              if (magnitude > 0xffffffffu - biased) { valid = false; break; }
              biased += magnitude;
            }
            lower[dimension] = ucl::Reinterpret<uint, int>(biased ^ 0x80000000u);
            if (lower[dimension] < -1 || lower[dimension] >= extents[dimension]) {
              valid = false;
              break;
            }
          }
          float sampled = 0.0f;
          if (valid) {
            float4 stencil = ucl::Init<float4>(0.0f);
            for (int sy = 0; sy < 2; ++sy) {
              int py = lower.x + sy;
              if (py < 0 || py >= args.input_h || (sy == 1 && fraction.x == 0.0f)) continue;
              for (int sx = 0; sx < 2; ++sx) {
                int px = lower.y + sx;
                if (px < 0 || px >= args.input_w || (sx == 1 && fraction.y == 0.0f)) continue;
                int source = ((batch * args.input_c + channel) * args.input_h + py) *
                             args.input_w + px;
                stencil[2 * sy + sx] = args.image.Read(0, 0, source / 4)[source % 4];
              }
            }
            sampled =
                (stencil.x * (1.0f - fraction.y) + stencil.y * fraction.y) *
                    (1.0f - fraction.x) +
                (stencil.z * (1.0f - fraction.y) + stencil.w * fraction.y) *
                    fraction.x;
          }
"#;

const MASK: &str = r#"
          int mask_index = mask_channel * args.output_area + point;
          sampled *= args.mask.Read(0, 0, mask_index / 4)[mask_index % 4];
"#;

const ACCUMULATE: &str = r#"
          int weight = (output_c * args.group_input_c + local_c) * args.kernel_area +
                       kernel_index;
          acc += sampled * args.weights.Read(0, 0, weight / 4)[weight % 4];
        }
      }
    }
"#;

fn compile(api: &Api, g: &Descriptor) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    for axis in 0..2 {
        let last_center = i64::from(g.output[axis] - 1) * i64::from(g.strides[axis])
            + i64::from(g.kernel[axis] - 1) * i64::from(g.dilations[axis])
            - i64::from(g.pads[axis]);
        if last_center > i64::from(i32::MAX) {
            return Err(failure(
                "sampling center exceeds the signed GPU index range",
            ));
        }
    }
    let format = match g.storage {
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => None,
    };
    let count = |dims: &[i32]| {
        dims.iter()
            .try_fold(1i32, |product, &extent| product.checked_mul(extent))
            .filter(|&count| (0..=i32::MAX - 3).contains(&count))
            .ok_or_else(|| {
                failure(format_args!(
                    "geometry {dims:?} exceeds GPU indexing limits"
                ))
            })
    };
    let group_channels = g.input_channels / g.groups;
    let output_area = count(&g.output)?;
    let kernel_area = count(&g.kernel)?;
    let mask_channels = count(&[g.offset_groups, kernel_area])?;
    let source = if g.input_channels == 0 || g.input.contains(&0) {
        1
    } else {
        count(&[g.batch, g.input_channels, g.input[0], g.input[1]])?
    };
    let mut builder = Builder::new(api)?;
    let mut inputs = Vec::with_capacity(5);
    for (name, size) in [
        (c"image", source),
        (
            c"weights",
            count(&[g.output_channels, group_channels, kernel_area])?.max(1),
        ),
        (
            c"offsets",
            count(&[g.batch, mask_channels, 2, output_area])?,
        ),
        (
            c"bias",
            if g.has_bias != 0 {
                g.output_channels
            } else {
                0
            },
        ),
        (
            c"mask",
            if g.has_mask != 0 {
                count(&[g.batch, mask_channels, output_area])?
            } else {
                0
            },
        ),
    ] {
        if size != 0 {
            inputs.push((name, builder.flat_float_input(size, format)?));
        }
    }
    let output = count(&[g.batch, g.output_channels, output_area])?;
    let grid = word_grid(output as usize);
    let mut shader = flat_program(
        grid,
        &[
            SAMPLE,
            if g.has_mask != 0 { MASK } else { "" },
            ACCUMULATE,
            if g.has_bias != 0 {
                "acc += args.bias.Read(0, 0, output_c / 4)[output_c % 4];\n"
            } else {
                ""
            },
            "result[lane] = acc;\n}\nargs.output.Write(result, 0, 0, slice);\n}\n",
        ],
    );
    for (name, value) in [
        ("input_h", g.input[0]),
        ("input_w", g.input[1]),
        ("input_c", g.input_channels),
        ("output_c", g.output_channels),
        ("output_w", g.output[1]),
        ("output_area", output_area),
        ("kernel_h", g.kernel[0]),
        ("kernel_w", g.kernel[1]),
        ("kernel_area", kernel_area),
        ("stride_y", g.strides[0]),
        ("stride_x", g.strides[1]),
        ("dilation_y", g.dilations[0]),
        ("dilation_x", g.dilations[1]),
        ("pad_y", g.pads[0]),
        ("pad_x", g.pads[1]),
        ("group_input_c", group_channels),
        ("group_output_c", g.output_channels / g.groups),
        (
            "offset_input_c",
            (g.input_channels / g.offset_groups).max(1),
        ),
        ("offset_planes_per_batch", mask_channels),
    ] {
        shader = shader.replace(&format!("args.{name}"), &value.to_string());
    }
    let value = builder.named_shader_grid(&inputs, [1, 1, 1, output], Some(grid), &shader)?;
    builder.finish_flat_float(value, output, format)
}
