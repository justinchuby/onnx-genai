use std::{ffi::c_void, sync::Arc};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DeviceGraph, checked_dims, diagnostic, region::builder::Builder};

pub(super) struct MatMulNBits<'a> {
    shapes: &'a [Vec<usize>],
    output: Vec<usize>,
    geometry: [i32; 6],
    optional: [bool; 3],
    groups: usize,
    zero_bytes: usize,
}

impl<'a> MatMulNBits<'a> {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &'a [Vec<usize>]) -> Option<Self> {
        if node.op_type != "MatMulNBits"
            || node.domain != "com.microsoft"
            || opset != 1
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return None;
        }
        let [Some(_), Some(_), Some(_), ..] = node.inputs.as_slice() else {
            return None;
        };
        if node.inputs.len() > 6 {
            return None;
        }
        let optional = [3, 4, 5].map(|slot| node.inputs.get(slot).is_some_and(Option::is_some));
        let mut k = None;
        let mut n = None;
        let mut block = None;
        let mut bits = 4usize;
        for (name, attribute) in &node.attributes {
            let value = attribute.as_int()?;
            let positive = || usize::try_from(value).ok().filter(|&size| size > 0);
            match name.as_str() {
                "K" => k = positive(),
                "N" => n = positive(),
                "block_size" => block = positive(),
                "bits" if matches!(value, 2 | 4 | 8) => bits = value as usize,
                "accuracy_level" if (0..=4).contains(&value) => {}
                "weight_prepacked" if value == 0 => {}
                _ => return None,
            }
        }
        let (k, n, block) = (k?, n?, block?);
        if block < 16 || !block.is_power_of_two() {
            return None;
        }
        let [input, weights, scales, ..] = shapes else {
            return None;
        };
        let [prefix @ .., inner] = input.as_slice() else {
            return None;
        };
        checked_dims(input)?;
        let rows = prefix.iter().product::<usize>();
        let groups = k.div_ceil(block);
        let block_bytes = block.checked_mul(bits)?.checked_div(8)?;
        let zero_bytes = groups.checked_mul(bits)?.div_ceil(8);
        let flat_or_matrix = |shape: &[usize], width| {
            n.checked_mul(width)
                .is_some_and(|count| shape == [count] || shape == [n, width])
        };
        if *inner != k || weights != &[n, groups, block_bytes] || !flat_or_matrix(scales, groups) {
            return None;
        }
        checked_dims(weights)?;
        checked_dims(scales)?;
        if optional[0] && !flat_or_matrix(shapes.get(3)?, zero_bytes) {
            return None;
        }
        if optional[1]
            && !matches!(shapes.get(4)?.as_slice(), [size] if *size == k || *size == groups.checked_mul(block)?)
        {
            return None;
        }
        if optional[2] && shapes.get(5)? != &[n] {
            return None;
        }
        let mut output = prefix.to_vec();
        output.push(n);
        checked_dims(&output)?;
        let flags = optional
            .iter()
            .enumerate()
            .fold(0, |flags, (bit, &present)| {
                flags | (i32::from(present) << bit)
            });
        Some(Self {
            shapes,
            output,
            optional,
            groups,
            zero_bytes,
            geometry: [
                rows as i32,
                k as i32,
                n as i32,
                i32::try_from(block).ok()?,
                bits as i32,
                flags,
            ],
        })
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        matches!(
            dtypes,
            [DataType::Float32, DataType::Uint8, DataType::Float32, ..]
        ) && [DataType::Uint8, DataType::Int32, DataType::Float32]
            .into_iter()
            .enumerate()
            .all(|(index, dtype)| !self.optional[index] || dtypes.get(index + 3) == Some(&dtype))
    }

    pub(super) fn compile(self, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let [rows, k, n, block, bits, _] = self.geometry;
        let groups = self.groups as i32;
        let per_word = 32 / bits;
        let words =
            i32::try_from(i64::from(groups) * i64::from(block / per_word)).map_err(|_| {
                EpError::KernelFailed(
                    "ML Drift MatMulNBits packed row exceeds GPU index limits".into(),
                )
            })?;
        let mut builder = Builder::new(&backend.builder_api)?;
        let mut inputs = vec![
            (c"x", builder.float_input([1, 1, rows, k])?),
            (c"weights", builder.word_input([1, 1, n, words])?),
            (c"scale", builder.float_input([1, 1, n, groups])?),
        ];
        let [zero, group_index, bias] = self.optional;
        if zero {
            inputs.push((
                c"zero",
                builder.word_input([1, 1, n, 1 + (groups - 1) / per_word])?,
            ));
        }
        if group_index {
            inputs.push((c"groups", builder.word_input([1, 1, 1, k])?));
        }
        if bias {
            inputs.push((c"bias", builder.float_input([1, 1, 1, n])?));
        }
        let source = [
            START,
            if group_index { GROUP_INDEX } else { "" },
            WEIGHTS,
            if zero { ZERO_POINT } else { "" },
            ACCUMULATE,
            if bias { BIAS } else { "" },
            END,
        ]
        .concat()
        .replace("args.block", &block.to_string())
        .replace("args.bits", &bits.to_string())
        .replace("args.values_per_word", &per_word.to_string())
        .replace("args.default_zero", &(1 << (bits - 1)).to_string())
        .replace("args.mask", &((1 << bits) - 1).to_string());
        let output = builder.named_shader(&inputs, [1, 1, rows, n], &source)?;
        let handle = builder.finish(&[output])?;
        Ok(Box::new(NBitsKernel {
            graph: DeviceGraph { handle, backend },
            shapes: self.shapes.to_vec(),
            output: self.output,
            optional: self.optional,
            groups: self.groups,
            zero_bytes: self.zero_bytes,
        }))
    }
}

struct NBitsKernel {
    graph: DeviceGraph,
    shapes: Vec<Vec<usize>>,
    output: Vec<usize>,
    optional: [bool; 3],
    groups: usize,
    zero_bytes: usize,
}

pub(super) fn packed_words(bytes: &[u8]) -> impl Iterator<Item = i32> + '_ {
    bytes.chunks(4).map(|chunk| {
        let mut word = [0; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        i32::from_le_bytes(word)
    })
}

impl Kernel for NBitsKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
            "ML Drift MatMulNBits requires dense host FP32 activations, scales and output with matching packed UINT8 weights".into()
        )
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let input = |slot: usize, dtype| {
            let view = inputs.get(slot)?;
            (view.shape == self.shapes.get(slot)?.as_slice()
                && view.dtype == dtype
                && view.is_contiguous()
                && view.device.is_host_accessible()
                && !view.is_absent())
            .then_some(view)
        };
        let activation = input(0, DataType::Float32)
            .ok_or_else(invalid)?
            .data_ptr::<f32>();
        let weights = input(1, DataType::Uint8).ok_or_else(invalid)?;
        let scale = input(2, DataType::Float32)
            .ok_or_else(invalid)?
            .data_ptr::<f32>();
        let destination = output.data_ptr_mut::<f32>();
        let weight_ptr = weights.data_ptr::<u8>();
        if output.dtype != DataType::Float32
            || output.shape != self.output
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
            || output.is_absent()
            || activation.is_null()
            || !activation.is_aligned()
            || scale.is_null()
            || !scale.is_aligned()
            || weight_ptr.is_null()
            || destination.is_null()
            || !destination.is_aligned()
        {
            return Err(invalid());
        }
        // SAFETY: the validated weights are dense UINT8, with four-byte-aligned row lengths.
        let bytes =
            unsafe { std::slice::from_raw_parts(weight_ptr, weights.shape.iter().product()) };
        let weight_words = packed_words(bytes).collect::<Vec<_>>();
        let mut source = vec![
            activation.cast(),
            weight_words.as_ptr().cast(),
            scale.cast(),
        ];
        let zero_words;
        if self.optional[0] {
            let zero = input(3, DataType::Uint8).ok_or_else(invalid)?;
            let pointer = zero.data_ptr::<u8>();
            if pointer.is_null() {
                return Err(invalid());
            }
            // SAFETY: the checked zero points are packed UINT8 rows.
            let bytes = unsafe { std::slice::from_raw_parts(pointer, zero.shape.iter().product()) };
            zero_words = bytes
                .chunks_exact(self.zero_bytes)
                .flat_map(packed_words)
                .collect::<Vec<_>>();
            source.push(zero_words.as_ptr().cast());
        }
        if self.optional[1] {
            let groups = input(4, DataType::Int32).ok_or_else(invalid)?;
            let pointer = groups.data_ptr::<i32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid());
            }
            let depth = self.shapes[0][self.shapes[0].len() - 1];
            // SAFETY: the validated tensor holds at least depth INT32 indices.
            let group_ids = unsafe { std::slice::from_raw_parts(pointer, depth) };
            if let Some((index, value)) = group_ids
                .iter()
                .enumerate()
                .find(|&(_, &value)| value < 0 || value as usize >= self.groups)
            {
                return Err(EpError::KernelFailed(format!(
                    "ML Drift MatMulNBits g_idx[{index}]={value} must be in 0..{}",
                    self.groups
                )));
            }
            source.push(pointer.cast());
        }
        if self.optional[2] {
            let pointer = input(5, DataType::Float32)
                .ok_or_else(invalid)?
                .data_ptr::<f32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid());
            }
            source.push(pointer.cast());
        }
        let mut error = [0; 1024];
        // SAFETY: the input pointers and the unique output cover all compiled port shapes.
        let status = unsafe {
            (self.graph.backend.run)(
                self.graph.handle.as_ptr(),
                source.as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute MatMulNBits", &error));
        }
        Ok(())
    }
}

const START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (ucl::GetGlobalId<1>() != 0 || row >= args.output.Width() ||
      slice >= args.output.Slices()) return;
  float4 sums = args.output::zero_value;
  for (int depth = 0; depth < args.x.Channels(); ++depth) {
    int group = depth / args.block;
"#;

const GROUP_INDEX: &str = r#"
    args.groups::type packed_groups = args.groups.Read(0, 0, depth / 4, 0);
    group = packed_groups[depth % 4];
"#;

const WEIGHTS: &str = r#"
    float4 activation = args.x.Read(row, 0, depth / 4, 0);
    int word = depth / args.values_per_word;
    int shift = (depth % args.values_per_word) * args.bits;
    for (int lane = 0; lane < 4; ++lane) {
      int feature = slice * 4 + lane;
      if (feature < args.output.Channels()) {
        args.weights::type words = args.weights.Read(feature, 0, word / 4, 0);
        uint packed_bits = ucl::Reinterpret<int, uint>(words[word % 4]);
        int code = ucl::Convert<int>((packed_bits >> ucl::Convert<uint>(shift)) & ucl::Convert<uint>(args.mask));
        float4 scales = args.scale.Read(feature, 0, group / 4, 0);
        int zero = args.default_zero;
"#;

const ZERO_POINT: &str = r#"
        int zero_word = group / args.values_per_word;
        int zero_shift = (group % args.values_per_word) * args.bits;
        args.zero::type packed_zeros = args.zero.Read(feature, 0, zero_word / 4, 0);
        uint zero_bits = ucl::Reinterpret<int, uint>(packed_zeros[zero_word % 4]);
        zero = ucl::Convert<int>((zero_bits >> ucl::Convert<uint>(zero_shift)) & ucl::Convert<uint>(args.mask));
"#;

const ACCUMULATE: &str = r#"
        float coefficient = ucl::Convert<float>(code - zero) * scales[group % 4];
        sums[lane] += activation[depth % 4] * coefficient;
      }
    }
  }
"#;

const BIAS: &str = r#"
  sums += args.bias.Read(0, 0, slice, 0);
"#;

const END: &str = r#"
  args.output.Write(sums, row, 0, slice, 0);
}
"#;
