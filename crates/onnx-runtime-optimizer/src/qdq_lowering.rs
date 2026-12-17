//! Lossless lowering of uniform block-quantized packed projections (`q4_0`, `q8_0`)
//! into standard ONNX opset 21 QDQ (`DequantizeLinear(block_size=32) -> MatMul`).
//!
//! Emits strictly standard ONNX operators (zero `com.microsoft::MatMulNBits` or
//! runtime-private ops) so every execution provider (CPU, CUDA, Drift, NPU
//! plugins) can fuse `DequantizeLinear -> MatMul` inside its own claim/compile
//! path.

use std::collections::HashSet;
use std::sync::Arc;

use onnx_runtime_ir::packed_matmul::PackedMatMul;
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};

use crate::{OptimizationPass, PassContext, Result};

const BLOCK_SIZE: usize = 32;
const Q4_0_BLOCK_BYTES: usize = 18;
const Q8_0_BLOCK_BYTES: usize = 34;

/// Optional activation/output QDQ wrapper around each lowered `MatMul`, for
/// execution providers that require quantized activations alongside blocked
/// weight `DequantizeLinear` (standard ONNX opset 21 `QuantizeLinear ->
/// DequantizeLinear`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActivationQdqConfig {
    /// Quantized activation dtype (e.g. `DataType::Uint16` for W4A16 full-QDQ).
    pub dtype: DataType,
    /// Activation quantization scale.
    pub input_scale: f32,
    /// Activation zero-point (interpreted in `dtype`).
    pub input_zero_point: i64,
    /// Output quantization scale.
    pub output_scale: f32,
    /// Output zero-point (interpreted in `dtype`).
    pub output_zero_point: i64,
}

impl ActivationQdqConfig {
    /// Symmetric 16-bit unsigned activation QDQ (`uint16`, zero-point `32768`)
    /// covering `[-range, +range]` in standard ONNX full-QDQ form.
    pub fn symmetric_uint16(range: f32) -> Self {
        let scale = (range / 32767.0).max(1e-6);
        Self {
            dtype: DataType::Uint16,
            input_scale: scale,
            input_zero_point: 32768,
            output_scale: scale,
            output_zero_point: 32768,
        }
    }
}

/// Rewrites uniform block-quantized packed projections (`q4_0`, `q8_0`) into
/// pure standard ONNX opset 21 `DequantizeLinear -> MatMul` QDQ form.
#[derive(Clone, Debug)]
pub struct StandardBlockQuantizedQdqLowering {
    /// When `true` (default), transpose weights from `[N, K]` to `[K, N]` and
    /// emit `DequantizeLinear(axis=0, block_size=32) -> MatMul`, eliminating
    /// the extra `Transpose(perm=[1, 0])` node.
    pub transpose_weights_to_kn: bool,
    /// Emit explicit all-zero `zero_point` tensors on weight `DequantizeLinear`
    /// (required by some strict QDQ consumers even for symmetric `INT4`/`INT8`).
    pub emit_explicit_zero_point: bool,
    /// Optional pure-ONNX `QuantizeLinear -> DequantizeLinear` wrapper on
    /// `MatMul` activation input and output.
    pub activation_qdq: Option<ActivationQdqConfig>,
}

impl Default for StandardBlockQuantizedQdqLowering {
    fn default() -> Self {
        Self {
            transpose_weights_to_kn: true,
            emit_explicit_zero_point: true,
            activation_qdq: None,
        }
    }
}

fn uniform_block_layout(format: &str) -> Option<(usize, usize)> {
    match format {
        "gguf:q4_0" | "q4_0" => Some((BLOCK_SIZE, Q4_0_BLOCK_BYTES)),
        "gguf:q8_0" | "q8_0" => Some((BLOCK_SIZE, Q8_0_BLOCK_BYTES)),
        _ => None,
    }
}

/// Decode IEEE-754 binary16 (little-endian) to `f32` in pure safe Rust.
fn f16_le_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = u16::from_le_bytes([lo, hi]);
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal half -> normal f32.
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

fn encode_f32_to_f16_le(value: f32) -> [u8; 2] {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    let h = if exp == 0xFF {
        sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 }
    } else if exp > 142 {
        sign | 0x7C00
    } else if exp < 103 {
        sign
    } else if exp < 113 {
        let mant = (frac | 0x0080_0000) >> (113 - exp + 13);
        sign | (mant as u16)
    } else {
        sign | (((exp - 112) as u16) << 10) | ((frac >> 13) as u16)
    };
    h.to_le_bytes()
}

/// Pack signed 4-bit values (each in `[-8, 7]`) into ONNX `INT4` raw bytes
/// (2 elements per byte, low nibble first in row-major order).
fn pack_onnx_int4(values: &[i8]) -> Vec<u8> {
    let mut out = vec![0u8; values.len().div_ceil(2)];
    for (idx, &v) in values.iter().enumerate() {
        let nibble = (v as u8) & 0x0F;
        if idx.is_multiple_of(2) {
            out[idx / 2] |= nibble;
        } else {
            out[idx / 2] |= nibble << 4;
        }
    }
    out
}

/// Pack unsigned 4-bit values (each in `0..=15`) into ONNX `UINT4` raw bytes
/// (2 elements per byte, low nibble first in row-major order).
fn pack_onnx_uint4(values: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; values.len().div_ceil(2)];
    for (idx, &v) in values.iter().enumerate() {
        let nibble = v & 0x0F;
        if idx.is_multiple_of(2) {
            out[idx / 2] |= nibble;
        } else {
            out[idx / 2] |= nibble << 4;
        }
    }
    out
}

struct RepackedQdqWeight {
    weight_dtype: DataType,
    weight_shape: Vec<usize>,
    weight_bytes: Vec<u8>,
    scale_shape: Vec<usize>,
    scale_bytes: Vec<u8>,
    zp_bytes: Vec<u8>,
    requires_explicit_zero_point: bool,
    dq_axis: i64,
}

fn repack_ggml_to_onnx_qdq(
    format: &str,
    raw: &[u8],
    n: usize,
    k: usize,
    scale_dtype: DataType,
    transpose_to_kn: bool,
) -> Option<RepackedQdqWeight> {
    if !k.is_multiple_of(BLOCK_SIZE) || k == 0 || n == 0 {
        return None;
    }
    let nb = k / BLOCK_SIZE;
    let (weight_shape, scale_shape, dq_axis) = if transpose_to_kn {
        (vec![k, n], vec![nb, n], 0i64)
    } else {
        (vec![n, k], vec![n, nb], 1i64)
    };

    let scale_elem_bytes = match scale_dtype {
        DataType::Float16 => 2,
        DataType::Float32 => 4,
        _ => return None,
    };
    let mut scale_bytes = vec![0u8; nb * n * scale_elem_bytes];
    let write_positive_scale = |dst: &mut [u8], row: usize, blk: usize, pos_scale: f32| {
        let idx = if transpose_to_kn {
            blk * n + row
        } else {
            row * nb + blk
        };
        let off = idx * scale_elem_bytes;
        match scale_dtype {
            DataType::Float16 => {
                let le = encode_f32_to_f16_le(pos_scale);
                dst[off] = le[0];
                dst[off + 1] = le[1];
            }
            DataType::Float32 => {
                dst[off..off + 4].copy_from_slice(&pos_scale.to_le_bytes());
            }
            _ => unreachable!(),
        }
    };

    match format {
        "gguf:q4_0" | "q4_0" => {
            if raw.len() != n * nb * Q4_0_BLOCK_BYTES {
                return None;
            }
            // Check whether any block has a negative scale (e.g. Q4_0 quantizers
            // using `peak / -8.0`). Non-negative blocks emit symmetric INT4 with
            // zp=0; if any block has a negative scale, re-encode losslessly into
            // UINT4 with strictly positive scales and per-block zp (8 for d>0,
            // 7 for d<0, 0 for d==0) so CPU/EP DequantizeLinear never sees a
            // negative or zero scale and `-8` never overflows.
            let mut has_neg_scale = false;
            for idx in 0..(n * nb) {
                let base = idx * Q4_0_BLOCK_BYTES;
                let d = f16_le_to_f32(raw[base], raw[base + 1]);
                if !d.is_finite() {
                    return None;
                }
                if d < 0.0 {
                    has_neg_scale = true;
                }
            }

            if !has_neg_scale {
                let mut quants = vec![0i8; n * k];
                for row in 0..n {
                    for blk in 0..nb {
                        let base = (row * nb + blk) * Q4_0_BLOCK_BYTES;
                        let d = f16_le_to_f32(raw[base], raw[base + 1]);
                        if d == 0.0 {
                            // `0 * 1.0 == 0.0` bit-exactly with a strictly positive scale.
                            write_positive_scale(&mut scale_bytes, row, blk, 1.0);
                            continue;
                        }
                        write_positive_scale(&mut scale_bytes, row, blk, d);
                        let k_base = blk * BLOCK_SIZE;
                        for j in 0..16 {
                            let byte = raw[base + 2 + j];
                            // GGML Q4_0 stores elements 0..15 in low nibbles and
                            // 16..31 in high nibbles with implicit zero-point 8.
                            let lo = ((byte & 0x0F) as i8) - 8;
                            let hi = (((byte >> 4) & 0x0F) as i8) - 8;
                            if transpose_to_kn {
                                quants[(k_base + j) * n + row] = lo;
                                quants[(k_base + 16 + j) * n + row] = hi;
                            } else {
                                quants[row * k + k_base + j] = lo;
                                quants[row * k + k_base + 16 + j] = hi;
                            }
                        }
                    }
                }
                let weight_bytes = pack_onnx_int4(&quants);
                let zp_bytes = vec![0u8; (nb * n).div_ceil(2)];
                Some(RepackedQdqWeight {
                    weight_dtype: DataType::Int4,
                    weight_shape,
                    weight_bytes,
                    scale_shape,
                    scale_bytes,
                    zp_bytes,
                    requires_explicit_zero_point: false,
                    dq_axis,
                })
            } else {
                let mut quants = vec![0u8; n * k];
                let mut zps = vec![0u8; nb * n];
                for row in 0..n {
                    for blk in 0..nb {
                        let base = (row * nb + blk) * Q4_0_BLOCK_BYTES;
                        let d = f16_le_to_f32(raw[base], raw[base + 1]);
                        let s_idx = if transpose_to_kn {
                            blk * n + row
                        } else {
                            row * nb + blk
                        };
                        if d == 0.0 {
                            write_positive_scale(&mut scale_bytes, row, blk, 1.0);
                            zps[s_idx] = 0;
                            continue;
                        }
                        let neg = d < 0.0;
                        write_positive_scale(&mut scale_bytes, row, blk, d.abs());
                        zps[s_idx] = if neg { 7 } else { 8 };
                        let k_base = blk * BLOCK_SIZE;
                        for j in 0..16 {
                            let byte = raw[base + 2 + j];
                            let r_lo = byte & 0x0F;
                            let r_hi = (byte >> 4) & 0x0F;
                            let lo = if neg { 15 - r_lo } else { r_lo };
                            let hi = if neg { 15 - r_hi } else { r_hi };
                            if transpose_to_kn {
                                quants[(k_base + j) * n + row] = lo;
                                quants[(k_base + 16 + j) * n + row] = hi;
                            } else {
                                quants[row * k + k_base + j] = lo;
                                quants[row * k + k_base + 16 + j] = hi;
                            }
                        }
                    }
                }
                let weight_bytes = pack_onnx_uint4(&quants);
                let zp_bytes = pack_onnx_uint4(&zps);
                Some(RepackedQdqWeight {
                    weight_dtype: DataType::Uint4,
                    weight_shape,
                    weight_bytes,
                    scale_shape,
                    scale_bytes,
                    zp_bytes,
                    requires_explicit_zero_point: true,
                    dq_axis,
                })
            }
        }
        "gguf:q8_0" | "q8_0" => {
            if raw.len() != n * nb * Q8_0_BLOCK_BYTES {
                return None;
            }
            let mut needs_uint8 = false;
            for idx in 0..(n * nb) {
                let base = idx * Q8_0_BLOCK_BYTES;
                let d = f16_le_to_f32(raw[base], raw[base + 1]);
                if !d.is_finite() {
                    return None;
                }
                if d < 0.0 && raw[base + 2..base + 2 + BLOCK_SIZE].contains(&0x80) {
                    needs_uint8 = true;
                }
            }

            if !needs_uint8 {
                let mut quants = vec![0u8; n * k];
                for row in 0..n {
                    for blk in 0..nb {
                        let base = (row * nb + blk) * Q8_0_BLOCK_BYTES;
                        let d = f16_le_to_f32(raw[base], raw[base + 1]);
                        if d == 0.0 {
                            write_positive_scale(&mut scale_bytes, row, blk, 1.0);
                            continue;
                        }
                        let neg = d < 0.0;
                        write_positive_scale(&mut scale_bytes, row, blk, d.abs());
                        let k_base = blk * BLOCK_SIZE;
                        for j in 0..BLOCK_SIZE {
                            let q = raw[base + 2 + j] as i8;
                            let q_out = if neg { (-q) as u8 } else { q as u8 };
                            if transpose_to_kn {
                                quants[(k_base + j) * n + row] = q_out;
                            } else {
                                quants[row * k + k_base + j] = q_out;
                            }
                        }
                    }
                }
                let zp_bytes = vec![0u8; nb * n];
                Some(RepackedQdqWeight {
                    weight_dtype: DataType::Int8,
                    weight_shape,
                    weight_bytes: quants,
                    scale_shape,
                    scale_bytes,
                    zp_bytes,
                    requires_explicit_zero_point: false,
                    dq_axis,
                })
            } else {
                let mut quants = vec![0u8; n * k];
                let mut zp_bytes = vec![0u8; nb * n];
                for row in 0..n {
                    for blk in 0..nb {
                        let base = (row * nb + blk) * Q8_0_BLOCK_BYTES;
                        let d = f16_le_to_f32(raw[base], raw[base + 1]);
                        let s_idx = if transpose_to_kn {
                            blk * n + row
                        } else {
                            row * nb + blk
                        };
                        if d == 0.0 {
                            write_positive_scale(&mut scale_bytes, row, blk, 1.0);
                            zp_bytes[s_idx] = 0;
                            continue;
                        }
                        let neg = d < 0.0;
                        write_positive_scale(&mut scale_bytes, row, blk, d.abs());
                        zp_bytes[s_idx] = if neg { 127 } else { 128 };
                        let k_base = blk * BLOCK_SIZE;
                        for j in 0..BLOCK_SIZE {
                            let q = raw[base + 2 + j] as i8;
                            // For d>0: (q+128) - 128 = q. For d<0: (127-q) - 127 = -q (fits 0..=255 even for q=-128).
                            let u = if neg {
                                (127i16 - i16::from(q)) as u8
                            } else {
                                (i16::from(q) + 128) as u8
                            };
                            if transpose_to_kn {
                                quants[(k_base + j) * n + row] = u;
                            } else {
                                quants[row * k + k_base + j] = u;
                            }
                        }
                    }
                }
                Some(RepackedQdqWeight {
                    weight_dtype: DataType::Uint8,
                    weight_shape,
                    weight_bytes: quants,
                    scale_shape,
                    scale_bytes,
                    zp_bytes,
                    requires_explicit_zero_point: true,
                    dq_axis,
                })
            }
        }
        _ => None,
    }
}

fn scalar_scale_initializer(graph: &mut Graph, dtype: DataType, scale: f32) -> ValueId {
    let bytes = match dtype {
        DataType::Float16 => encode_f32_to_f16_le(scale).to_vec(),
        _ => scale.to_le_bytes().to_vec(),
    };
    let id = graph.create_value(dtype, vec![]);
    graph.set_initializer(
        id,
        WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, vec![], bytes))),
    );
    id
}

fn scalar_zp_initializer(graph: &mut Graph, dtype: DataType, zp: i64) -> Option<ValueId> {
    let bytes = match dtype {
        DataType::Uint8 => vec![u8::try_from(zp).ok()?],
        DataType::Int8 => vec![i8::try_from(zp).ok()? as u8],
        DataType::Uint16 => u16::try_from(zp).ok()?.to_le_bytes().to_vec(),
        DataType::Int16 => i16::try_from(zp).ok()?.to_le_bytes().to_vec(),
        _ => return None,
    };
    let id = graph.create_value(dtype, vec![]);
    graph.set_initializer(
        id,
        WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, vec![], bytes))),
    );
    Some(id)
}

fn insert_activation_qdq(
    graph: &mut Graph,
    input: ValueId,
    float_dtype: DataType,
    q_dtype: DataType,
    scale: f32,
    zp: i64,
    local_version: Option<i64>,
) -> Option<ValueId> {
    let shape = graph.value(input).shape().to_vec();
    let s_id = scalar_scale_initializer(graph, float_dtype, scale);
    let z_id = scalar_zp_initializer(graph, q_dtype, zp)?;
    let q_val = graph.create_value(q_dtype, shape.clone());
    let dq_val = graph.create_value(float_dtype, shape);
    let mut q_node = Node::new(
        NodeId(0),
        "QuantizeLinear",
        vec![Some(input), Some(s_id), Some(z_id)],
        vec![q_val],
    );
    q_node.version = local_version;
    graph.insert_node(q_node);
    let mut dq_node = Node::new(
        NodeId(0),
        "DequantizeLinear",
        vec![Some(q_val), Some(s_id), Some(z_id)],
        vec![dq_val],
    );
    dq_node.version = local_version;
    graph.insert_node(dq_node);
    Some(dq_val)
}

/// Recognize `DequantizePacked -> [Cast] -> Transpose([1,0]) -> MatMul` when
/// activations/outputs are `Float16` (not covered by `PackedMatMul::recognize`,
/// which is Float32-only).
fn recognize_fp16_packed_matmul(
    graph: &Graph,
    matmul: &Node,
    captured: &HashSet<ValueId>,
) -> Option<PackedMatMul> {
    if !matmul.is_default_domain() || matmul.op_type != "MatMul" {
        return None;
    }
    let [Some(activation), Some(rhs)] = matmul.inputs() else {
        return None;
    };
    let [Some(output)] = matmul.outputs() else {
        return None;
    };
    if graph.value(*activation).dtype() != DataType::Float16
        || graph.value(*output).dtype() != DataType::Float16
    {
        return None;
    }
    let single_consumer_slot =
        |val: ValueId, expected_consumer: NodeId, expected_slot: usize| -> Option<NodeId> {
            if captured.contains(&val) || graph.outputs().contains(&val) {
                return None;
            }
            let consumers = graph.consumers(val);
            if consumers.len() != 1 || consumers[0] != expected_consumer {
                return None;
            }
            let consumer_node = graph.node(expected_consumer);
            let matching_slots = consumer_node
                .inputs()
                .iter()
                .enumerate()
                .filter(|(_, slot)| **slot == Some(val))
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
            if matching_slots != [expected_slot] {
                return None;
            }
            graph.value(val).producer()
        };
    let mut removed = Vec::new();
    let tr_id = single_consumer_slot(*rhs, matmul.id(), 1)?;
    let tr = graph.node(tr_id);
    if !tr.is_default_domain()
        || tr.op_type != "Transpose"
        || tr.attr("perm").and_then(Attribute::as_ints) != Some(&[1, 0])
    {
        return None;
    }
    let [Some(tr_in)] = tr.inputs() else {
        return None;
    };
    removed.push(tr_id);

    let mut cur_val = *tr_in;
    let mut cur_consumer = tr_id;
    let mut prod_id = single_consumer_slot(cur_val, cur_consumer, 0)?;
    if graph.node(prod_id).is_default_domain() && graph.node(prod_id).op_type == "Cast" {
        let cast = graph.node(prod_id);
        let [Some(cast_in)] = cast.inputs() else {
            return None;
        };
        // Only strip an exact FP32 -> FP16 narrowing cast (never BF16 -> FP16,
        // which would change intermediate rounding).
        if graph.value(*cast_in).dtype() != DataType::Float32
            || cast.attr("to").and_then(Attribute::as_int)
                != Some(i64::from(DataType::Float16.to_onnx()))
        {
            return None;
        }
        removed.push(prod_id);
        cur_val = *cast_in;
        cur_consumer = prod_id;
        prod_id = single_consumer_slot(cur_val, cur_consumer, 0)?;
    }

    let dq = graph.node(prod_id);
    if !dq.is_default_domain() || dq.op_type != "DequantizePacked" {
        return None;
    }
    let declared_arithmetic =
        onnx_runtime_ir::packed_arithmetic::ActivationArithmetic::declared(dq).ok()?;
    let [Some(weight)] = dq.inputs() else {
        return None;
    };
    if !graph.is_constant_initializer(*weight) {
        return None;
    }
    let metadata = onnx_runtime_ir::dequantize_packed::Metadata::from_node(dq).ok()?;
    if metadata.dtype() != graph.value(cur_val).dtype()
        || !matches!(metadata.dtype(), DataType::Float32 | DataType::Float16)
    {
        return None;
    }
    let [n, k] = *metadata.shape() else {
        return None;
    };
    let format = metadata.format().name();
    let (width, bytes) = uniform_block_layout(format)?;
    if k == 0 || n == 0 || !k.is_multiple_of(width) {
        return None;
    }
    removed.push(prod_id);
    Some(PackedMatMul {
        activation: *activation,
        weight: *weight,
        output: *output,
        removed,
        k,
        n,
        single_row: false,
        format: format.to_owned(),
        packed_shape: [n, k / width, bytes],
        declared_arithmetic,
    })
}

impl OptimizationPass for StandardBlockQuantizedQdqLowering {
    fn name(&self) -> &str {
        "StandardBlockQuantizedQdqLowering"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> Result<()> {
        let candidates: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                ((node.is_default_domain() && node.op_type == "MatMul")
                    || onnx_runtime_ir::packed_matmul::is_transposed_gemm(graph, node)
                    || (node.domain() == onnx_runtime_ir::gguf_functions::DOMAIN
                        && node.op_type == onnx_runtime_ir::gguf_functions::PACKED_MUL_MAT))
                    .then_some(id)
            })
            .collect();
        let captured: HashSet<ValueId> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();

        let mut any_lowered = false;
        for id in candidates {
            let node = graph.node(id);
            let packed = if node.domain() == onnx_runtime_ir::gguf_functions::DOMAIN
                && node.op_type == onnx_runtime_ir::gguf_functions::PACKED_MUL_MAT
            {
                PackedMatMul::recognize_verified_gguf(graph, node, uniform_block_layout)
            } else {
                PackedMatMul::recognize(graph, node, &captured, uniform_block_layout)
                    .or_else(|err| recognize_fp16_packed_matmul(graph, node, &captured).ok_or(err))
            };
            let Ok(packed) = packed else {
                continue;
            };
            // Never silently discard explicitly declared non-FP32 activation
            // arithmetic (e.g. `q8_0` per-block integer dot products).
            if packed.declared_arithmetic.is_some_and(|arith| {
                arith != onnx_runtime_ir::packed_arithmetic::ActivationArithmetic::Float32
            }) {
                continue;
            }
            let compute_dtype = graph.value(packed.activation).dtype();
            if !matches!(compute_dtype, DataType::Float32 | DataType::Float16)
                || graph.value(packed.output).dtype() != compute_dtype
            {
                continue;
            }
            let Some(source) = graph.initializers().get(&packed.weight) else {
                continue;
            };
            let Some(raw) = ctx.initializer_bytes(source) else {
                continue;
            };
            let Some(repacked) = repack_ggml_to_onnx_qdq(
                &packed.format,
                raw,
                packed.n,
                packed.k,
                compute_dtype,
                self.transpose_weights_to_kn,
            ) else {
                continue;
            };

            // Install pure ONNX initializers (INT4/INT8 weight, float scales, optional zero_point).
            let w_val = graph.create_value(
                repacked.weight_dtype,
                static_shape(repacked.weight_shape.clone()),
            );
            graph.set_initializer(
                w_val,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    repacked.weight_dtype,
                    repacked.weight_shape.clone(),
                    repacked.weight_bytes,
                ))),
            );
            let s_val =
                graph.create_value(compute_dtype, static_shape(repacked.scale_shape.clone()));
            graph.set_initializer(
                s_val,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    compute_dtype,
                    repacked.scale_shape.clone(),
                    repacked.scale_bytes,
                ))),
            );

            let mut dq_inputs = vec![Some(w_val), Some(s_val)];
            if self.emit_explicit_zero_point || repacked.requires_explicit_zero_point {
                let z_val = graph.create_value(
                    repacked.weight_dtype,
                    static_shape(repacked.scale_shape.clone()),
                );
                graph.set_initializer(
                    z_val,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        repacked.weight_dtype,
                        repacked.scale_shape,
                        repacked.zp_bytes,
                    ))),
                );
                dq_inputs.push(Some(z_val));
            }

            let graph_default_opset = graph.opset_imports().get("").copied().unwrap_or(0);
            let local_qdq_version =
                (graph_default_opset > 0 && graph_default_opset < 21).then_some(21i64);

            let dq_out = graph.create_value(compute_dtype, static_shape(repacked.weight_shape));
            let mut dq_node = Node::new(NodeId(0), "DequantizeLinear", dq_inputs, vec![dq_out]);
            dq_node.version = local_qdq_version;
            dq_node
                .attributes
                .insert("axis".to_string(), Attribute::Int(repacked.dq_axis));
            dq_node
                .attributes
                .insert("block_size".to_string(), Attribute::Int(BLOCK_SIZE as i64));
            graph.insert_node(dq_node);

            let rhs = if self.transpose_weights_to_kn {
                dq_out
            } else {
                let transposed =
                    graph.create_value(compute_dtype, static_shape([packed.k, packed.n]));
                let mut t_node =
                    Node::new(NodeId(0), "Transpose", vec![Some(dq_out)], vec![transposed]);
                t_node
                    .attributes
                    .insert("perm".to_string(), Attribute::Ints(vec![1, 0]));
                graph.insert_node(t_node);
                transposed
            };

            let act = if let Some(cfg) = self.activation_qdq {
                match insert_activation_qdq(
                    graph,
                    packed.activation,
                    compute_dtype,
                    cfg.dtype,
                    cfg.input_scale,
                    cfg.input_zero_point,
                    local_qdq_version,
                ) {
                    Some(v) => v,
                    None => continue,
                }
            } else {
                packed.activation
            };

            if let Some(cfg) = self.activation_qdq {
                let out_shape = graph.value(packed.output).shape().to_vec();
                let mm_out = graph.create_value(compute_dtype, out_shape.clone());
                let s_id = scalar_scale_initializer(graph, compute_dtype, cfg.output_scale);
                let Some(z_id) = scalar_zp_initializer(graph, cfg.dtype, cfg.output_zero_point)
                else {
                    continue;
                };
                let q_out = graph.create_value(cfg.dtype, out_shape);
                graph.replace_node(
                    id,
                    Node::new(
                        NodeId(0),
                        "MatMul",
                        vec![Some(act), Some(rhs)],
                        vec![mm_out],
                    ),
                );
                let mut q_node = Node::new(
                    NodeId(0),
                    "QuantizeLinear",
                    vec![Some(mm_out), Some(s_id), Some(z_id)],
                    vec![q_out],
                );
                q_node.version = local_qdq_version;
                graph.insert_node(q_node);
                let mut dq_out_node = Node::new(
                    NodeId(0),
                    "DequantizeLinear",
                    vec![Some(q_out), Some(s_id), Some(z_id)],
                    vec![packed.output],
                );
                dq_out_node.version = local_qdq_version;
                graph.insert_node(dq_out_node);
            } else {
                graph.replace_node(
                    id,
                    Node::new(
                        NodeId(0),
                        "MatMul",
                        vec![Some(act), Some(rhs)],
                        vec![packed.output],
                    ),
                );
            }

            graph.remove_nodes(&packed.removed);
            if !graph.has_uses(packed.weight)
                && !graph.value(packed.weight).is_graph_output()
                && !captured.contains(&packed.weight)
            {
                graph.remove_initializer(packed.weight);
                graph.gc_value_if_orphan(packed.weight);
            }
            any_lowered = true;
        }

        // Only set the default opset import if the graph had none at all; when
        // an older opset (< 21) is already imported, emitted QDQ nodes carry
        // `version = Some(21)` locally so untouched nodes keep their semantics.
        if any_lowered && !graph.opset_imports().contains_key("") {
            graph.set_opset_import("", 21);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::quantized_matmul::{AffineMatMul, Codes};

    fn make_q4_0_bytes(n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
        let nb = k / 32;
        let mut raw = Vec::with_capacity(n * nb * Q4_0_BLOCK_BYTES);
        let mut expected = vec![0.0f32; n * k];
        for row in 0..n {
            for blk in 0..nb {
                let scale = 0.03125f32 * ((row + blk) % 4 + 1) as f32;
                let s_le = encode_f32_to_f16_le(scale);
                let exact_scale = f16_le_to_f32(s_le[0], s_le[1]);
                raw.extend_from_slice(&s_le);
                for j in 0..16 {
                    let lo_u = ((row + blk + j) % 16) as u8;
                    let hi_u = ((row + blk + j + 5) % 16) as u8;
                    raw.push(lo_u | (hi_u << 4));
                    expected[row * k + blk * 32 + j] = (lo_u as i8 - 8) as f32 * exact_scale;
                    expected[row * k + blk * 32 + 16 + j] = (hi_u as i8 - 8) as f32 * exact_scale;
                }
            }
        }
        (raw, expected)
    }

    fn make_q8_0_bytes(n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
        let nb = k / 32;
        let mut raw = Vec::with_capacity(n * nb * Q8_0_BLOCK_BYTES);
        let mut expected = vec![0.0f32; n * k];
        for row in 0..n {
            for blk in 0..nb {
                let scale = 0.015625f32 * ((row + blk) % 3 + 1) as f32;
                let s_le = encode_f32_to_f16_le(scale);
                let exact_scale = f16_le_to_f32(s_le[0], s_le[1]);
                raw.extend_from_slice(&s_le);
                for j in 0..32 {
                    let q = (((row * 7 + blk * 3 + j * 5) % 200) as i32 - 100) as i8;
                    raw.push(q as u8);
                    expected[row * k + blk * 32 + j] = q as f32 * exact_scale;
                }
            }
        }
        (raw, expected)
    }

    fn build_packed_matmul_graph(
        format: &str,
        raw: Vec<u8>,
        n: usize,
        k: usize,
        dtype: DataType,
    ) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_named_value("x", dtype, static_shape([1, k]));
        g.add_input(x);
        let w_raw = g.create_named_value("w_raw", DataType::Uint8, static_shape([raw.len()]));
        g.set_initializer(
            w_raw,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Uint8,
                vec![raw.len()],
                raw,
            ))),
        );
        let w_deq = g.create_value(DataType::Float32, static_shape([n, k]));
        let mut deq = Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(w_raw)],
            vec![w_deq],
        );
        deq.attributes.insert(
            "format".into(),
            Attribute::String(format.as_bytes().to_vec()),
        );
        deq.attributes
            .insert("shape".into(), Attribute::Ints(vec![n as i64, k as i64]));
        deq.attributes.insert(
            "output_dtype".into(),
            Attribute::Int(i64::from(DataType::Float32.to_onnx())),
        );
        g.insert_node(deq);

        let w_cast = if dtype == DataType::Float16 {
            let v = g.create_value(DataType::Float16, static_shape([n, k]));
            let mut cast = Node::new(NodeId(0), "Cast", vec![Some(w_deq)], vec![v]);
            cast.attributes.insert(
                "to".into(),
                Attribute::Int(i64::from(DataType::Float16.to_onnx())),
            );
            g.insert_node(cast);
            v
        } else {
            w_deq
        };

        let w_t = g.create_value(dtype, static_shape([k, n]));
        let mut t = Node::new(NodeId(0), "Transpose", vec![Some(w_cast)], vec![w_t]);
        t.attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        g.insert_node(t);

        let y = g.create_named_value("y", dtype, static_shape([1, n]));
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w_t)],
            vec![y],
        ));
        g.add_output(y);
        g
    }

    fn decode_int4_at(bytes: &[u8], idx: usize) -> i8 {
        let byte = bytes[idx / 2];
        let raw = if idx.is_multiple_of(2) {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        };
        // Sign-extend 4-bit two's complement.
        ((raw << 4) as i8) >> 4
    }

    #[test]
    fn q4_0_lowers_losslessly_to_standard_onnx_int4_dq_matmul_without_matmulnbits() {
        let (n, k) = (4, 64);
        let (raw, expected_nk) = make_q4_0_bytes(n, k);
        let mut g = build_packed_matmul_graph("gguf:q4_0", raw, n, k, DataType::Float32);

        StandardBlockQuantizedQdqLowering::default()
            .run(&mut g, &PassContext::new())
            .unwrap();

        assert!(g.nodes().values().all(|node| node.op_type != "MatMulNBits"));
        assert!(
            g.nodes()
                .values()
                .all(|node| node.op_type != "DequantizePacked")
        );
        assert_eq!(g.num_nodes(), 2); // DequantizeLinear + MatMul (no Transpose!)

        let matmul = g
            .nodes()
            .values()
            .find(|node| node.op_type == "MatMul")
            .unwrap();
        let recognized = AffineMatMul::recognize(&g, matmul, &HashSet::new()).unwrap();
        assert_eq!(
            (
                recognized.k,
                recognized.n,
                recognized.block,
                recognized.bits
            ),
            (k, n, 32, 4)
        );
        assert_eq!(recognized.compute_dtype, DataType::Float32);
        assert!(matches!(recognized.codes, Codes::Native { signed: true }));

        // Verify bit-exact dequantized weight values against GGML Q4_0 reference.
        let WeightRef::Inline(w_t) = g.initializers().get(&recognized.weight).unwrap() else {
            panic!("expected inline INT4 weight");
        };
        let WeightRef::Inline(s_t) = g.initializers().get(&recognized.scale).unwrap() else {
            panic!("expected inline FP32 scale");
        };
        let s_f32: Vec<f32> = s_t
            .data
            .as_slice()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for row in 0..n {
            for col in 0..k {
                let q = decode_int4_at(w_t.data.as_slice(), col * n + row);
                let s = s_f32[(col / 32) * n + row];
                assert_eq!(q as f32 * s, expected_nk[row * k + col]);
            }
        }
    }

    #[test]
    fn q8_0_lowers_losslessly_to_standard_onnx_int8_dq_matmul_and_fp16_scales() {
        let (n, k) = (4, 64);
        let (raw, expected_nk) = make_q8_0_bytes(n, k);
        let mut g = build_packed_matmul_graph("gguf:q8_0", raw, n, k, DataType::Float16);

        StandardBlockQuantizedQdqLowering::default()
            .run(&mut g, &PassContext::new())
            .unwrap();

        assert!(g.nodes().values().all(|node| node.op_type != "MatMulNBits"));
        let matmul = g
            .nodes()
            .values()
            .find(|node| node.op_type == "MatMul")
            .unwrap();
        let recognized = AffineMatMul::recognize(&g, matmul, &HashSet::new()).unwrap();
        assert_eq!(
            (
                recognized.k,
                recognized.n,
                recognized.block,
                recognized.bits
            ),
            (k, n, 32, 8)
        );
        assert_eq!(recognized.compute_dtype, DataType::Float16);

        let WeightRef::Inline(w_t) = g.initializers().get(&recognized.weight).unwrap() else {
            panic!("expected inline INT8 weight");
        };
        let WeightRef::Inline(s_t) = g.initializers().get(&recognized.scale).unwrap() else {
            panic!("expected inline FP16 scale");
        };
        for row in 0..n {
            for col in 0..k {
                let q = w_t.data.as_slice()[col * n + row] as i8;
                let s_off = ((col / 32) * n + row) * 2;
                let s = f16_le_to_f32(s_t.data.as_slice()[s_off], s_t.data.as_slice()[s_off + 1]);
                assert_eq!(q as f32 * s, expected_nk[row * k + col]);
            }
        }
    }

    #[test]
    fn full_qdq_mode_wraps_activations_and_outputs_in_uint16_q_dq() {
        let (n, k) = (4, 64);
        let (raw, _) = make_q4_0_bytes(n, k);
        let mut g = build_packed_matmul_graph("gguf:q4_0", raw, n, k, DataType::Float32);

        StandardBlockQuantizedQdqLowering {
            activation_qdq: Some(ActivationQdqConfig::symmetric_uint16(16.0)),
            ..Default::default()
        }
        .run(&mut g, &PassContext::new())
        .unwrap();

        let ops: Vec<&str> = g.nodes().values().map(|n| n.op_type.as_str()).collect();
        assert_eq!(ops.iter().filter(|&&o| o == "QuantizeLinear").count(), 2);
        assert_eq!(ops.iter().filter(|&&o| o == "DequantizeLinear").count(), 3);
        assert_eq!(ops.iter().filter(|&&o| o == "MatMul").count(), 1);
        assert!(g.validate().is_ok());
    }

    #[test]
    fn full_qdq_on_pre21_graph_pins_local_version_21_on_all_qdq_nodes_without_bumping_default_opset()
     {
        let (n, k) = (4, 64);
        let (raw, _) = make_q4_0_bytes(n, k);
        let mut g = build_packed_matmul_graph("gguf:q4_0", raw, n, k, DataType::Float32);
        // Simulate a graph whose default opset import is 17 while the
        // DequantizePacked node carries a node-local version 29.
        g.set_opset_import("", 17);
        for id in g.nodes().keys().collect::<Vec<_>>() {
            if g.node(id).op_type == "DequantizePacked" {
                g.node_mut(id).set_version(Some(29));
            }
        }

        StandardBlockQuantizedQdqLowering {
            activation_qdq: Some(ActivationQdqConfig::symmetric_uint16(16.0)),
            ..Default::default()
        }
        .run(&mut g, &PassContext::new())
        .unwrap();

        assert_eq!(g.opset_imports().get("").copied(), Some(17));
        let qdq_nodes: Vec<_> = g
            .nodes()
            .values()
            .filter(|n| matches!(n.op_type.as_str(), "QuantizeLinear" | "DequantizeLinear"))
            .collect();
        assert_eq!(qdq_nodes.len(), 5);
        for node in qdq_nodes {
            assert_eq!(
                node.version,
                Some(21),
                "node {} ({}) must carry local version 21",
                node.op_type,
                node.id().0
            );
        }
    }

    #[test]
    fn q4_0_negative_and_zero_scales_reencode_losslessly_with_strictly_positive_scales() {
        let (n, k) = (2, 64);
        let nb = k / 32;
        let mut raw = Vec::with_capacity(n * nb * Q4_0_BLOCK_BYTES);
        let mut expected = vec![0.0f32; n * k];
        let scales = [-0.0625f32, 0.0f32, 0.03125f32, -0.125f32];
        for row in 0..n {
            for blk in 0..nb {
                let s_le = encode_f32_to_f16_le(scales[row * nb + blk]);
                let exact_scale = f16_le_to_f32(s_le[0], s_le[1]);
                raw.extend_from_slice(&s_le);
                for j in 0..16 {
                    let lo_u = if j == 0 {
                        0u8
                    } else {
                        ((row + blk + j) % 16) as u8
                    };
                    let hi_u = if j == 1 {
                        15u8
                    } else {
                        ((row + blk + j + 7) % 16) as u8
                    };
                    raw.push(lo_u | (hi_u << 4));
                    expected[row * k + blk * 32 + j] = (lo_u as i8 - 8) as f32 * exact_scale;
                    expected[row * k + blk * 32 + 16 + j] = (hi_u as i8 - 8) as f32 * exact_scale;
                }
            }
        }
        let mut g = build_packed_matmul_graph("gguf:q4_0", raw, n, k, DataType::Float32);
        StandardBlockQuantizedQdqLowering::default()
            .run(&mut g, &PassContext::new())
            .unwrap();

        let dq = g
            .nodes()
            .values()
            .find(|node| node.op_type == "DequantizeLinear")
            .unwrap();
        let w_id = dq.inputs()[0].unwrap();
        let s_id = dq.inputs()[1].unwrap();
        let z_id = dq.inputs()[2].unwrap();
        let WeightRef::Inline(w_t) = g.initializers().get(&w_id).unwrap() else {
            panic!("expected inline UINT4 weight");
        };
        let WeightRef::Inline(s_t) = g.initializers().get(&s_id).unwrap() else {
            panic!("expected inline FP32 scale");
        };
        let WeightRef::Inline(z_t) = g.initializers().get(&z_id).unwrap() else {
            panic!("expected inline UINT4 zero point");
        };
        assert_eq!(w_t.dtype, DataType::Uint4);
        assert_eq!(z_t.dtype, DataType::Uint4);

        let decode_u4 = |bytes: &[u8], idx: usize| -> u8 {
            let b = bytes[idx / 2];
            if idx.is_multiple_of(2) {
                b & 0x0F
            } else {
                (b >> 4) & 0x0F
            }
        };
        let s_f32: Vec<f32> = s_t
            .data
            .as_slice()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(
            s_f32.iter().all(|&s| s > 0.0 && s.is_finite()),
            "all emitted scales must be strictly positive finite: {s_f32:?}"
        );
        for row in 0..n {
            for col in 0..k {
                let u = decode_u4(w_t.data.as_slice(), col * n + row) as i32;
                let s_idx = (col / 32) * n + row;
                let zp = decode_u4(z_t.data.as_slice(), s_idx) as i32;
                let val = (u - zp) as f32 * s_f32[s_idx];
                assert_eq!(val, expected[row * k + col]);
            }
        }
    }
}
