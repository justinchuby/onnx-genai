//! `Cast`: convert a tensor between element types (`docs/architecture/ORT2.md` §4.4).
//!
//! Numeric semantics follow ONNX / C++ `static_cast`:
//! * float → integer truncates toward zero and **saturates** out-of-range
//!   values to the target integer's bounds (ONNX Cast semantics; NaN → 0),
//!   converting straight to the target type so narrow targets clamp rather than
//!   wrap;
//! * float → packed integer truncates and wraps modulo the packed width,
//!   matching ONNX's `ml_dtypes` reference conversion (NaN/inf → 0);
//! * any numeric → `bool` is `x != 0` (NaN casts to `true`);
//! * integer → integer is a width-narrowing/widening reinterpret (`as`);
//! * float ↔ float rounds to the nearest representable value.
//!
//! The BERT target only needs f32 ↔ i64 ↔ i32 ↔ bool, but the conversion table
//! is written generically over the fixed-width numeric dtypes so it stays
//! model-agnostic.

use onnx_runtime_ep_api::float8_cast::{self, CastAttributes, Float8};
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape,
    packed_integer::{PackedInteger, cast_unsupported_reason, packed_integer},
};

use super::{check_arity, elem_size};
use crate::strided::{next_index, numel};

/// A single element read from the source, kept in whichever lane preserves its
/// value exactly: floats in `F`, integers/bools in `I`.
#[derive(Clone, Copy)]
enum Num {
    F(f64),
    I(i64),
    U(u64),
}

impl Num {
    fn to_f32(self) -> f32 {
        match self {
            // Converting through f64 can double-round large unsigned values.
            // Keep this direct to match ONNX Runtime's Cast implementation.
            Num::U(u) => u as f32,
            _ => self.to_f64() as f32,
        }
    }

    fn to_f64(self) -> f64 {
        match self {
            Num::F(f) => f,
            Num::I(i) => i as f64,
            Num::U(u) => u as f64,
        }
    }

    /// Truncate toward zero into an `i64` lane (float) or pass through (int).
    /// Rust's `f as i64` saturates out-of-range floats to `i64::MIN/MAX` and
    /// maps NaN to 0 — exactly ONNX Cast's float→int saturation.
    fn to_i64(self) -> i64 {
        match self {
            Num::F(f) => f as i64,
            Num::I(i) => i,
            Num::U(u) => u as i64,
        }
    }

    fn is_nonzero(self) -> bool {
        match self {
            Num::F(f) => f != 0.0,
            Num::I(i) => i != 0,
            Num::U(u) => u != 0,
        }
    }
}

/// Convert a [`Num`] to a narrower integer target with ONNX Cast semantics:
/// a **float** source saturates directly to the *target* type (Rust `as`
/// clamps out-of-range floats and maps NaN to 0), while an **integer** source
/// wraps (two's-complement `static_cast`, matching ORT's int→int Cast).
///
/// The distinction matters for out-of-range floats: routing them through an
/// `i64` intermediate first would saturate to the i64 range and then *wrap*
/// into the narrow type, yielding a garbage value instead of the saturated one.
macro_rules! num_to_int {
    ($name:ident, $ty:ty) => {
        impl Num {
            fn $name(self) -> $ty {
                match self {
                    Num::F(f) => f as $ty,
                    Num::I(i) => i as $ty,
                    Num::U(u) => u as $ty,
                }
            }
        }
    };
}

num_to_int!(to_i32, i32);
num_to_int!(to_i16, i16);
num_to_int!(to_i8, i8);
num_to_int!(to_u8, u8);
num_to_int!(to_u16, u16);
num_to_int!(to_u32, u32);
num_to_int!(to_u64, u64);

/// Cast kernel carrying the target dtype (`None` until the `to` attribute is
/// resolved; execution errors if it was absent).
pub struct CastKernel {
    to: Option<DataType>,
    float6: bool,
    attributes: CastAttributes,
}

/// Factory reading the ONNX `to` attribute (a `TensorProto.DataType` integer).
pub struct CastFactory {
    pub opset: u64,
}

impl KernelFactory for CastFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        _input_shapes: &[Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        let target = node
            .attr("to")
            .and_then(|a| a.as_int())
            .and_then(|raw| DataType::from_onnx(raw as i32));
        let source = input_dtypes.first().copied();
        cast_unsupported_reason("Cast", opset, self.opset >= 28, source, target)
            .or_else(|| float8_cast::unsupported_reason("Cast", self.opset, source, target))
    }

    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let to = node
            .attr("to")
            .and_then(|a| a.as_int())
            .and_then(|raw| DataType::from_onnx(raw as i32));
        Ok(Box::new(CastKernel {
            to,
            float6: self.opset >= 28,
            attributes: CastAttributes::from_node(node, self.opset),
        }))
    }
}

/// `CastLike` kernel. Its target dtype is supplied by input 1 rather than an
/// attribute, but conversion itself is exactly the `Cast` conversion table.
pub struct CastLikeKernel(CastAttributes);

/// Factory for `CastLike`.
pub struct CastLikeFactory {
    pub opset: u64,
}

impl KernelFactory for CastLikeFactory {
    fn unsupported_reason(
        &self,
        _node: &Node,
        opset: u64,
        _input_shapes: &[Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        if opset < 15 {
            return Some(format!(
                "CastLike requires opset 15 or newer, got opset {opset}; export the model with a supported CastLike revision"
            ));
        }
        let source = input_dtypes.first().copied();
        let target = input_dtypes.get(1).copied();
        cast_unsupported_reason("CastLike", opset, false, source, target)
            .or_else(|| float8_cast::unsupported_reason("CastLike", self.opset, source, target))
    }

    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(CastLikeKernel(CastAttributes::from_node(
            node, self.opset,
        ))))
    }
}

impl Kernel for CastKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Cast", inputs, outputs, 1, 1, 1)?;
        let to = self.to.ok_or_else(|| {
            EpError::KernelFailed("Cast: missing or unsupported `to` attribute".into())
        })?;
        cast_to(
            "Cast",
            &inputs[0],
            &mut outputs[0],
            to,
            self.float6,
            self.attributes,
        )
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl Kernel for CastLikeKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("CastLike", inputs, outputs, 2, 2, 1)?;
        inputs[1].validate()?;
        cast_to(
            "CastLike",
            &inputs[0],
            &mut outputs[0],
            inputs[1].dtype,
            false,
            self.0,
        )
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn cast_to(
    op: &str,
    input: &TensorView,
    output: &mut TensorMut,
    to: DataType,
    float6: bool,
    attributes: CastAttributes,
) -> Result<()> {
    // Cast to/from STRING is a real ONNX feature, but the ep-cpu stores
    // string tensors out-of-band (String has no fixed-width raw byte
    // layout), so the byte-oriented conversion table below cannot produce or
    // consume them. Reject explicitly (RULE #1) instead of emitting garbage.
    if to == DataType::String || input.dtype == DataType::String {
        return Err(EpError::KernelFailed(format!(
            "{op}: string conversion (from {:?} to {to:?}) is unsupported on the CPU \
                 execution provider. WHY: ep-cpu stores string tensors out-of-band and Cast \
                 here operates on fixed-width numeric bytes, so a string source or target has \
                 no raw layout to read or write. HOW: keep Cast between numeric/bool dtypes on \
                 ep-cpu, or perform string (de)serialization outside the graph before running \
                 it on this provider.",
            input.dtype
        )));
    }
    if output.dtype != to {
        return Err(EpError::KernelFailed(format!(
            "{op}: output dtype {:?} does not match target dtype {to:?}",
            output.dtype
        )));
    }
    if packed_integer(input.dtype).is_some() || packed_integer(to).is_some() {
        if let Some(reason) = cast_unsupported_reason(op, 28, float6, Some(input.dtype), Some(to)) {
            return Err(EpError::KernelFailed(reason));
        }
        return cast_packed_integer(input, output, to);
    }
    let options = attributes.resolve(op, input.dtype, to)?;
    if input.dtype == to && Float8::of(to).is_some() {
        return super::write_dense_bytes(output, &super::to_dense_bytes(input)?);
    }
    if input.dtype.is_float6() {
        if !float6 {
            return Err(EpError::KernelFailed(format!(
                "{op}: FLOAT6 widening requires standard Cast at opset 28 or newer"
            )));
        }
        return widen_float6(input, output);
    }

    // Fast path first: both views row-major contiguous and non-overlapping.
    // The generic path below costs an `elem_offset` dot product, a `next_index`
    // carry chain, a 16-byte `Num` pushed to a heap `Vec`, a per-element
    // `DataType` match and a per-element `Vec<u8>` extend -- about 9 ns per
    // element, which made `Cast` two orders of magnitude slower than ORT and
    // dominated every mixed-precision graph. See `cast_contiguous`.
    if cast_contiguous(input, output, to)? {
        return Ok(());
    }

    let src = read_src(input)?;
    let out_esize = elem_size(to)?;
    let mut bytes = Vec::with_capacity(src.len() * out_esize);
    if let Some(format) = Float8::of(to) {
        bytes.extend(src.into_iter().map(|n| {
            // ONNX's E8M0 reference uses f32 for integer inputs.
            let value = match n {
                Num::I(i) if format == Float8::E8M0 => f64::from(i as f32),
                Num::U(u) if format == Float8::E8M0 => f64::from(u as f32),
                _ => n.to_f64(),
            };
            format.encode(value, options)
        }));
    } else {
        for n in src {
            write_num(&mut bytes, n, to)?;
        }
    }
    super::write_dense_bytes(output, &bytes)
}

fn cast_packed_integer(input: &TensorView, output: &mut TensorMut, to: DataType) -> Result<()> {
    input.validate()?;
    output.validate()?;
    if input.shape != output.shape {
        return Err(EpError::KernelFailed(format!(
            "Cast from {:?} to {to:?} requires matching input and output shapes, got {:?} and {:?}",
            input.dtype, input.shape, output.shape
        )));
    }
    let values = if packed_integer(input.dtype).is_some() {
        read_packed_integer(input)?
    } else {
        read_src(input)?
    };
    if let Some(target) = packed_integer(to) {
        write_packed_integer(output, &values, target)
    } else {
        let out_esize = elem_size(to)?;
        let mut bytes = Vec::with_capacity(values.len() * out_esize);
        for value in values {
            write_num(&mut bytes, value, to)?;
        }
        super::write_dense_bytes(output, &bytes)
    }
}

fn read_packed_integer(view: &TensorView) -> Result<Vec<Num>> {
    view.validate()?;
    let packed = packed_integer(view.dtype).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Cast: {:?} is not a supported packed integer source",
            view.dtype
        ))
    })?;
    let n = numel(view.shape);
    let mut values = Vec::with_capacity(n);
    if n == 0 {
        return Ok(values);
    }
    let origin = view.data_ptr::<u8>();
    let mut index = vec![0; view.shape.len()];
    loop {
        let element = crate::strided::elem_offset(view.strides, &index);
        let bit = element * isize::from(packed.bits());
        let byte_offset = bit.div_euclid(8);
        let shift = bit.rem_euclid(8) as u8;
        // SAFETY: the validated view's owner proved every addressed logical
        // element is within the backing extent. Packed lanes never cross bytes.
        let byte = unsafe { *origin.offset(byte_offset) };
        let code = byte >> shift & packed.mask();
        values.push(Num::I(packed.decode(code)));
        if !next_index(view.shape, &mut index) {
            break;
        }
    }
    Ok(values)
}

fn packed_code(value: Num, packed: PackedInteger) -> u8 {
    match value {
        Num::F(value) => {
            if !value.is_finite() {
                return 0;
            }
            let modulus = f64::from(1_u32 << packed.bits());
            packed.encode_wrapping_u64(value.trunc().rem_euclid(modulus) as u64)
        }
        Num::I(value) => packed.encode_wrapping_i64(value),
        Num::U(value) => packed.encode_wrapping_u64(value),
    }
}

fn write_packed_integer(
    output: &mut TensorMut,
    values: &[Num],
    packed: PackedInteger,
) -> Result<()> {
    let n = numel(output.shape);
    if values.len() != n {
        return Err(EpError::KernelFailed(format!(
            "Cast: packed output {:?} needs {n} elements, got {} converted values",
            output.dtype,
            values.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let origin = output.data_ptr_mut::<u8>();
    if output.is_contiguous() {
        let mut bytes = vec![0_u8; output.dtype.storage_bytes(n)];
        for (element, &value) in values.iter().enumerate() {
            let bit = element * packed.bits() as usize;
            bytes[bit / 8] |= packed_code(value, packed) << (bit % 8);
        }
        // SAFETY: the validated contiguous packed output owns exactly
        // `storage_bytes(n)` bytes. The zero-filled staging buffer also makes
        // every unused high tail bit deterministic.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), origin, bytes.len());
        }
        return Ok(());
    }

    let mut index = vec![0; output.shape.len()];
    let mut logical = 0;
    loop {
        let element = crate::strided::elem_offset(output.strides, &index);
        let bit = element * isize::from(packed.bits());
        let byte_offset = bit.div_euclid(8);
        let shift = bit.rem_euclid(8) as u8;
        let lane_mask = packed.mask() << shift;
        // SAFETY: as in `read_packed_integer`, each addressed packed lane is
        // within the validated output extent. Preserve unrelated lanes.
        unsafe {
            let byte = origin.offset(byte_offset);
            *byte = (*byte & !lane_mask) | (packed_code(values[logical], packed) << shift);
        }
        logical += 1;
        if !next_index(output.shape, &mut index) {
            break;
        }
    }
    Ok(())
}

fn widen_float6(input: &TensorView, output: &mut TensorMut) -> Result<()> {
    input.validate()?;
    output.validate()?;
    if input.shape != output.shape {
        return Err(EpError::KernelFailed(
            "Cast from FLOAT6 requires matching input and output shapes".into(),
        ));
    }
    if !matches!(
        output.dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
    ) {
        return Err(EpError::KernelFailed(format!(
            "CPU Cast from {:?} to {:?} is unsupported; cast FLOAT6 to f16, bf16, f32, or f64 first",
            input.dtype, output.dtype
        )));
    }
    let values = float6_table(input.dtype);
    let n = input.numel();
    if n == 0 {
        return Ok(());
    }
    if !input.is_contiguous() || !output.is_contiguous() {
        let mut bytes = Vec::with_capacity(output.byte_size());
        let mut index = vec![0; input.shape.len()];
        let origin = input.data_ptr::<u8>();
        loop {
            let element = crate::strided::elem_offset(input.strides, &index);
            let lane_bit = element.rem_euclid(4) * 6;
            let offset = element.div_euclid(4) * 3 + lane_bit / 8;
            let shift = lane_bit % 8;
            // The executor owns the strided extent. Read a second byte only
            // for codes that straddle a boundary, including the final group.
            let word = unsafe {
                u16::from(*origin.offset(offset))
                    | if shift > 2 {
                        u16::from(*origin.offset(offset + 1)) << 8
                    } else {
                        0
                    }
            };
            let code = usize::from((word >> shift) & 63);
            write_num(&mut bytes, Num::F(f64::from(values[code])), output.dtype)?;
            if !crate::strided::next_index(input.shape, &mut index) {
                break;
            }
        }
        return super::write_dense_bytes(output, &bytes);
    }
    // SAFETY: the CPU kernel contract supplies live buffers for both validated
    // dense views; use byte slices so mapped origins need not be aligned.
    let len = output.byte_size();
    let src_ptr = input.data_ptr::<u8>();
    let dst_ptr = output.data_ptr_mut::<u8>();
    let src_len = input.byte_size();
    let src = unsafe { std::slice::from_raw_parts(src_ptr, src_len) };
    let snapshot;
    let src = if byte_ranges_overlap(src_ptr, src_len, dst_ptr, len) {
        snapshot = src.to_vec();
        snapshot.as_slice()
    } else {
        src
    };
    // The borrowed source is disjoint from the destination, or was copied.
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, len) };
    match output.dtype {
        DataType::Float32 => write_float6(src, dst, n, values.map(f32::to_le_bytes)),
        DataType::Float64 => write_float6(src, dst, n, values.map(|x| (x as f64).to_le_bytes())),
        DataType::Float16 => write_float6(
            src,
            dst,
            n,
            values.map(|x| half::f16::from_f32(x).to_le_bytes()),
        ),
        DataType::BFloat16 => write_float6(
            src,
            dst,
            n,
            values.map(|x| half::bf16::from_f32(x).to_le_bytes()),
        ),
        _ => unreachable!("FLOAT6 destination was validated"),
    }
    Ok(())
}

fn byte_ranges_overlap(src: *const u8, src_len: usize, dst: *const u8, dst_len: usize) -> bool {
    let (src, dst) = (src.addr(), dst.addr());
    src < dst.saturating_add(dst_len) && dst < src.saturating_add(src_len)
}

fn float6_table(dtype: DataType) -> [f32; 64] {
    let (mantissa, bias) = if dtype == DataType::Float6E2M3 {
        (3, 1)
    } else {
        (2, 3)
    };
    std::array::from_fn(|code| {
        let exponent = (code as i32 & 31) >> mantissa;
        let fraction = code as i32 & ((1 << mantissa) - 1);
        let significand = if exponent == 0 {
            fraction
        } else {
            (1 << mantissa) | fraction
        };
        let magnitude = significand as f32 * 2f32.powi(exponent.max(1) - bias - mantissa);
        if code & 32 != 0 {
            -magnitude
        } else {
            magnitude
        }
    })
}

fn write_float6<const WIDTH: usize>(
    src: &[u8],
    dst: &mut [u8],
    count: usize,
    table: [[u8; WIDTH]; 64],
) {
    for (group, out) in src.chunks(3).zip(dst.chunks_mut(4 * WIDTH)) {
        let mut bytes = [0; 4];
        bytes[..group.len()].copy_from_slice(group);
        let packed = u32::from_le_bytes(bytes);
        for (lane, element) in out.chunks_exact_mut(WIDTH).enumerate() {
            let code = (packed >> (6 * lane)) as usize & 63;
            element.copy_from_slice(&table[code]);
        }
    }
    debug_assert_eq!(dst.len(), count * WIDTH);
}

/// Number of elements converted per staging batch. Sized so the `Num` staging
/// buffer (16 B/element) stays inside L1 alongside the source and destination
/// windows, the same shape of trade-off as `dense_elementwise::HALF_STAGE_CHUNK`.
const CAST_STAGE_CHUNK: usize = 1024;

/// Marker types naming an ONNX element type for the monomorphised conversion
/// loops. Distinct markers are needed because `Bool` and `Uint8` share `u8` as
/// their storage type but decode differently (`b != 0` vs `b as i64`).
mod lane {
    pub struct F32;
    pub struct F64;
    pub struct F16;
    pub struct BF16;
    pub struct I64;
    pub struct I32;
    pub struct I16;
    pub struct I8;
    pub struct U8;
    pub struct U16;
    pub struct U32;
    pub struct U64;
    pub struct Bool;
}

/// Decode a contiguous run of one element type into the `Num` lane.
///
/// Every implementation must be **exactly** the corresponding arm of
/// [`decode`]; `contiguous_cast_matches_strided_reference` pins that.
trait DecodeLane {
    const SIZE: usize;
    fn decode(bytes: &[u8]) -> Num;
}

/// Encode the `Num` lane into a contiguous run of one element type.
///
/// Every implementation must be **exactly** the corresponding arm of
/// [`write_num`].
trait EncodeLane {
    const SIZE: usize;
    fn encode(n: Num, out: &mut [u8]);
}

macro_rules! impl_lane {
    ($marker:ty, $size:literal, $dec:expr, $enc:expr) => {
        impl DecodeLane for $marker {
            const SIZE: usize = $size;
            #[inline(always)]
            fn decode(bytes: &[u8]) -> Num {
                let f: fn(&[u8]) -> Num = $dec;
                f(bytes)
            }
        }
        impl EncodeLane for $marker {
            const SIZE: usize = $size;
            #[inline(always)]
            fn encode(n: Num, out: &mut [u8]) {
                let f: fn(Num, &mut [u8]) = $enc;
                f(n, out)
            }
        }
    };
}

// The generic f32 -> f64 intermediate quiets signalling NaNs. Make that
// representation rule explicit before promotion: LLVM can otherwise fold a
// fused f32 -> f64 -> f32 round trip into a bit copy, changing NaN payload bits
// relative to the strided/staged path. Finite values, infinities and signs stay
// unchanged. Both decoders consume this one classification.
#[inline]
fn decode_f32(bytes: &[u8]) -> Num {
    let bits = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let bits = if bits & 0x7fff_ffff > 0x7f80_0000 {
        bits | 0x0040_0000
    } else {
        bits
    };
    Num::F(f32::from_bits(bits) as f64)
}

impl_lane!(lane::F32, 4, decode_f32, |n, o| o
    .copy_from_slice(&n.to_f32().to_le_bytes()));
impl_lane!(
    lane::F64,
    8,
    |b| Num::F(f64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    ])),
    |n, o| o.copy_from_slice(&n.to_f64().to_le_bytes())
);
impl_lane!(
    lane::F16,
    2,
    |b| Num::F(half::f16::from_le_bytes([b[0], b[1]]).to_f64()),
    |n, o| o.copy_from_slice(&half::f16::from_f32(n.to_f64() as f32).to_le_bytes())
);
impl_lane!(
    lane::BF16,
    2,
    |b| Num::F(half::bf16::from_le_bytes([b[0], b[1]]).to_f64()),
    |n, o| o.copy_from_slice(&half::bf16::from_f32(n.to_f64() as f32).to_le_bytes())
);
impl_lane!(
    lane::I64,
    8,
    |b| Num::I(i64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    ])),
    |n, o| o.copy_from_slice(&n.to_i64().to_le_bytes())
);
impl_lane!(
    lane::I32,
    4,
    |b| Num::I(i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64),
    |n, o| o.copy_from_slice(&n.to_i32().to_le_bytes())
);
impl_lane!(
    lane::I16,
    2,
    |b| Num::I(i16::from_le_bytes([b[0], b[1]]) as i64),
    |n, o| o.copy_from_slice(&n.to_i16().to_le_bytes())
);
impl_lane!(lane::I8, 1, |b| Num::I(b[0] as i8 as i64), |n, o| o[0] =
    n.to_i8() as u8);
impl_lane!(lane::U8, 1, |b| Num::I(b[0] as i64), |n, o| o[0] =
    n.to_u8());
impl_lane!(
    lane::U16,
    2,
    |b| Num::I(u16::from_le_bytes([b[0], b[1]]) as i64),
    |n, o| o.copy_from_slice(&n.to_u16().to_le_bytes())
);
impl_lane!(
    lane::U32,
    4,
    |b| Num::I(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64),
    |n, o| o.copy_from_slice(&n.to_u32().to_le_bytes())
);
impl_lane!(
    lane::U64,
    8,
    |b| Num::U(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    ])),
    |n, o| o.copy_from_slice(&n.to_u64().to_le_bytes())
);
impl_lane!(lane::Bool, 1, |b| Num::I((b[0] != 0) as i64), |n, o| o[0] =
    n.is_nonzero() as u8);

/// Run `$body` with `$L` bound to the marker for `$dt`, or evaluate to `None`
/// when the dtype has no fixed-width lane (`String`, sub-byte types, ...).
macro_rules! with_lane {
    ($dt:expr, $L:ident, $body:expr) => {
        match $dt {
            DataType::Float32 => {
                type $L = lane::F32;
                Some($body)
            }
            DataType::Float64 => {
                type $L = lane::F64;
                Some($body)
            }
            DataType::Float16 => {
                type $L = lane::F16;
                Some($body)
            }
            DataType::BFloat16 => {
                type $L = lane::BF16;
                Some($body)
            }
            DataType::Int64 => {
                type $L = lane::I64;
                Some($body)
            }
            DataType::Int32 => {
                type $L = lane::I32;
                Some($body)
            }
            DataType::Int16 => {
                type $L = lane::I16;
                Some($body)
            }
            DataType::Int8 => {
                type $L = lane::I8;
                Some($body)
            }
            DataType::Uint8 => {
                type $L = lane::U8;
                Some($body)
            }
            DataType::Uint16 => {
                type $L = lane::U16;
                Some($body)
            }
            DataType::Uint32 => {
                type $L = lane::U32;
                Some($body)
            }
            DataType::Uint64 => {
                type $L = lane::U64;
                Some($body)
            }
            DataType::Bool => {
                type $L = lane::Bool;
                Some($body)
            }
            _ => None,
        }
    };
}

/// Decode `n` contiguous `S` elements into `stage`, hoisting the source dtype
/// match out of the loop.
fn decode_run<S: DecodeLane>(src: &[u8], stage: &mut [Num], n: usize) {
    for (k, slot) in stage.iter_mut().enumerate().take(n) {
        *slot = S::decode(&src[k * S::SIZE..(k + 1) * S::SIZE]);
    }
}

/// Encode `n` staged `Num`s into contiguous `D` elements.
fn encode_run<D: EncodeLane>(stage: &[Num], dst: &mut [u8], n: usize) {
    for (k, &v) in stage.iter().enumerate().take(n) {
        D::encode(v, &mut dst[k * D::SIZE..(k + 1) * D::SIZE]);
    }
}

/// Contiguous, non-aliasing `Cast`. Returns `Ok(false)` when the layout or
/// dtype pair is not eligible so the caller runs the generic strided path.
///
/// Staging through a fixed-size `Num` batch keeps this at 13 + 13 = 26
/// monomorphised loops instead of the 144 a fully fused `S x D` loop would
/// need for the general numeric conversion matrix, while still paying the
/// `DataType` match once per batch rather than once per element. The small
/// float-to-float family bypasses staging with fused loops. The remaining
/// staging buffer is 16 KiB and L1-resident.
fn cast_contiguous(input: &TensorView, output: &mut TensorMut, to: DataType) -> Result<bool> {
    if !input.is_contiguous() || !output.is_contiguous() {
        return Ok(false);
    }
    let n = numel(input.shape);
    if n != numel(output.shape) {
        return Ok(false);
    }
    if n == 0 {
        return Ok(true);
    }
    let (Ok(src_esize), Ok(dst_esize)) = (elem_size(input.dtype), elem_size(to)) else {
        return Ok(false);
    };

    // Resolve lane eligibility once, before any work. `elem_size` succeeds for
    // several dtypes this path has no lane for (`Complex64/128`, the
    // `Float8*` family), so without this the loop below would decode a whole
    // batch only to discover the target is unsupported. Hoisting it also makes
    // the invariant explicit: past this point both `with_lane!` sites are
    // `Some`, so the loop cannot bail after writing to `dst`.
    let src_lane = with_lane!(input.dtype, S, <S as DecodeLane>::SIZE);
    let dst_lane = with_lane!(to, D, <D as EncodeLane>::SIZE);
    let (Some(src_lane), Some(dst_lane)) = (src_lane, dst_lane) else {
        return Ok(false);
    };
    // The staging loop slices by `elem_size` but each lane decodes/encodes
    // `SIZE` bytes; they must agree or the walk would shear.
    debug_assert_eq!(src_lane, src_esize);
    debug_assert_eq!(dst_lane, dst_esize);

    // The generic path materialises the whole result before touching the
    // output, so it tolerates an aliasing in-place Cast; this one writes as it
    // reads. No current caller aliases (`can_run_in_place` is false for Cast),
    // but fall back rather than depend on that.
    let src_start = input.data_ptr::<u8>() as usize;
    let dst_start = output.data_ptr_mut::<u8>() as usize;
    if src_start < dst_start.saturating_add(n * dst_esize)
        && dst_start < src_start.saturating_add(n * src_esize)
    {
        return Ok(false);
    }

    // SAFETY: both views are validated and row-major contiguous, so they
    // describe exactly `n * esize` readable/writable bytes from their origins
    // (ep-api safety invariant #1). The overlap check above proves the two byte
    // ranges are disjoint, so the shared borrow and the unique borrow cannot
    // alias.
    let src = unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), n * src_esize) };
    let dst = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<u8>(), n * dst_esize) };

    // The existing SIMD helpers form typed slice references. Byte-valid
    // tensor origins need not satisfy that stronger alignment requirement.
    // Unaligned floating-point views use the byte-based fused loop below.
    if (src.as_ptr() as usize).is_multiple_of(src_esize)
        && (dst.as_ptr() as usize).is_multiple_of(dst_esize)
        && cast_contiguous_simd(input.dtype, to, src, dst, n)
    {
        return Ok(true);
    }
    if cast_contiguous_float(input.dtype, to, src, dst) {
        return Ok(true);
    }

    let mut stage = [Num::I(0); CAST_STAGE_CHUNK];
    let mut done = 0usize;
    while done < n {
        let len = CAST_STAGE_CHUNK.min(n - done);
        // Both unwraps are guarded by the eligibility check above; the dtype
        // pair is invariant for the whole call.
        with_lane!(
            input.dtype,
            S,
            decode_run::<S>(
                &src[done * src_esize..(done + len) * src_esize],
                &mut stage,
                len
            )
        )
        .expect("source lane eligibility is checked before the staging loop");
        with_lane!(
            to,
            D,
            encode_run::<D>(
                &stage,
                &mut dst[done * dst_esize..(done + len) * dst_esize],
                len
            )
        )
        .expect("target lane eligibility is checked before the staging loop");
        done += len;
    }
    Ok(true)
}

/// Fuse the exact existing decode/encode semantics for the small floating-point
/// lane family. Both types are fixed at monomorphization, so the temporary Num
/// exists only as a compiler value: no tagged staging array is stored or read.
/// Byte slices keep arbitrary valid tensor alignment, and retaining the lane
/// implementations preserves f64 intermediates and signalling-NaN quieting.
fn cast_float_run<S: DecodeLane, D: EncodeLane>(src: &[u8], dst: &mut [u8]) {
    for (source, destination) in src.chunks_exact(S::SIZE).zip(dst.chunks_exact_mut(D::SIZE)) {
        D::encode(S::decode(source), destination);
    }
}

fn cast_float_target<S: DecodeLane>(to: DataType, src: &[u8], dst: &mut [u8]) {
    match to {
        DataType::Float32 => cast_float_run::<S, lane::F32>(src, dst),
        DataType::Float64 => cast_float_run::<S, lane::F64>(src, dst),
        DataType::Float16 => cast_float_run::<S, lane::F16>(src, dst),
        DataType::BFloat16 => cast_float_run::<S, lane::BF16>(src, dst),
        _ => unreachable!("floating-point target eligibility was checked"),
    }
}

fn cast_contiguous_float(from: DataType, to: DataType, src: &[u8], dst: &mut [u8]) -> bool {
    if !matches!(
        to,
        DataType::Float32 | DataType::Float64 | DataType::Float16 | DataType::BFloat16
    ) {
        return false;
    }
    match from {
        DataType::Float32 => cast_float_target::<lane::F32>(to, src, dst),
        DataType::Float64 => cast_float_target::<lane::F64>(to, src, dst),
        DataType::Float16 => cast_float_target::<lane::F16>(to, src, dst),
        DataType::BFloat16 => cast_float_target::<lane::BF16>(to, src, dst),
        _ => return false,
    }
    true
}

/// Vector conversions for the float-to-float pairs that dominate transformer
/// graphs, where an inlined mixed-precision function turns into a `Cast` on
/// either side of every arithmetic node.
///
/// Each is bit-identical to the [`decode`]/[`write_num`] pair it replaces:
/// `_mm256_cvtph_ps` is exact for every f16, `_mm256_cvtps_ph` under
/// `_MM_FROUND_TO_NEAREST_INT` matches `half::f16::from_f32`, and the bf16
/// helpers match `half::bf16`'s round-to-nearest-even and sNaN quieting. The
/// exhaustive tests below pin all four against the generic path.
fn cast_contiguous_simd(
    from: DataType,
    to: DataType,
    src: &[u8],
    dst: &mut [u8],
    n: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use crate::dtype::{bf16x, f16c};
        // SAFETY (all four arms): `src`/`dst` were built above from validated
        // contiguous views holding exactly `n` elements of the stated dtype, so
        // reinterpreting their bytes as `n` `u16`/`f32` lanes is in bounds.
        //
        // The caller checks both origins against their dtype's element
        // alignment before entering this helper, so the typed references are
        // aligned as well. The underlying SIMD loads/stores may be unaligned
        // relative to the vector width.
        match (from, to) {
            (DataType::Float16, DataType::Float32) if f16c::available() => {
                debug_assert_eq!(src.as_ptr().align_offset(align_of::<u16>()), 0);
                debug_assert_eq!(dst.as_ptr().align_offset(align_of::<f32>()), 0);
                let s = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u16>(), n) };
                let d =
                    unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<f32>(), n) };
                unsafe { f16c::widen(s, d) };
                true
            }
            (DataType::Float32, DataType::Float16) if f16c::available() => {
                debug_assert_eq!(src.as_ptr().align_offset(align_of::<f32>()), 0);
                debug_assert_eq!(dst.as_ptr().align_offset(align_of::<u16>()), 0);
                let s = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<f32>(), n) };
                let d =
                    unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u16>(), n) };
                unsafe { f16c::narrow(s, d) };
                true
            }
            (DataType::BFloat16, DataType::Float32) if bf16x::available() => {
                let s = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u16>(), n) };
                let d =
                    unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<f32>(), n) };
                unsafe { bf16x::widen_quieting(s, d) };
                true
            }
            (DataType::Float32, DataType::BFloat16) if bf16x::available() => {
                let s = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<f32>(), n) };
                let d =
                    unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u16>(), n) };
                unsafe { bf16x::narrow(s, d) };
                true
            }
            _ => false,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (from, to, src, dst, n);
        false
    }
}

/// Read a (possibly strided) view into a dense row-major `Vec<Num>`.
fn read_src(view: &TensorView) -> Result<Vec<Num>> {
    view.validate()?;
    let esize = elem_size(view.dtype)?;
    let n = numel(view.shape);
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return Ok(out);
    }
    let origin = view.data_ptr::<u8>();
    let mut idx = vec![0usize; view.shape.len()];
    loop {
        let byte_off = crate::strided::elem_offset(view.strides, &idx) * esize as isize;
        // SAFETY: `origin` is the byte origin of a validated view; `byte_off ..
        // byte_off + esize` is an in-shape offset within the extent the view
        // describes (bounds-checked by the EP per invariant #1). We copy `esize`
        // bytes into a fresh stack buffer before interpreting them.
        let mut buf = [0u8; 8];
        unsafe {
            std::ptr::copy_nonoverlapping(origin.offset(byte_off), buf.as_mut_ptr(), esize);
        }
        out.push(decode(view.dtype, &buf)?);
        if !next_index(view.shape, &mut idx) {
            break;
        }
    }
    Ok(out)
}

/// Interpret the little-endian element bytes of `dtype`.
fn decode(dtype: DataType, buf: &[u8; 8]) -> Result<Num> {
    if let Some(format) = Float8::of(dtype) {
        return Ok(Num::F(format.decode(buf[0])));
    }
    Ok(match dtype {
        DataType::Float32 => decode_f32(buf),
        DataType::Float64 => Num::F(f64::from_le_bytes(*buf)),
        DataType::Float16 => Num::F(half::f16::from_le_bytes([buf[0], buf[1]]).to_f64()),
        DataType::BFloat16 => Num::F(half::bf16::from_le_bytes([buf[0], buf[1]]).to_f64()),
        DataType::Int64 => Num::I(i64::from_le_bytes(*buf)),
        DataType::Int32 => Num::I(i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as i64),
        DataType::Int16 => Num::I(i16::from_le_bytes([buf[0], buf[1]]) as i64),
        DataType::Int8 => Num::I(buf[0] as i8 as i64),
        DataType::Uint8 => Num::I(buf[0] as i64),
        DataType::Uint16 => Num::I(u16::from_le_bytes([buf[0], buf[1]]) as i64),
        DataType::Uint32 => Num::I(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as i64),
        DataType::Uint64 => Num::U(u64::from_le_bytes(*buf)),
        DataType::Bool => Num::I((buf[0] != 0) as i64),
        other => {
            return Err(EpError::KernelFailed(format!(
                "Cast: unsupported source dtype {other:?}"
            )));
        }
    })
}

/// Append the little-endian bytes of `n` converted to `dtype`.
fn write_num(out: &mut Vec<u8>, n: Num, dtype: DataType) -> Result<()> {
    match dtype {
        DataType::Float32 => out.extend_from_slice(&n.to_f32().to_le_bytes()),
        DataType::Float64 => out.extend_from_slice(&n.to_f64().to_le_bytes()),
        DataType::Float16 => {
            out.extend_from_slice(&half::f16::from_f32(n.to_f64() as f32).to_le_bytes())
        }
        DataType::BFloat16 => {
            out.extend_from_slice(&half::bf16::from_f32(n.to_f64() as f32).to_le_bytes())
        }
        DataType::Int64 => out.extend_from_slice(&n.to_i64().to_le_bytes()),
        DataType::Int32 => out.extend_from_slice(&n.to_i32().to_le_bytes()),
        DataType::Int16 => out.extend_from_slice(&n.to_i16().to_le_bytes()),
        DataType::Int8 => out.extend_from_slice(&n.to_i8().to_le_bytes()),
        DataType::Uint8 => out.push(n.to_u8()),
        DataType::Uint16 => out.extend_from_slice(&n.to_u16().to_le_bytes()),
        DataType::Uint32 => out.extend_from_slice(&n.to_u32().to_le_bytes()),
        DataType::Uint64 => out.extend_from_slice(&n.to_u64().to_le_bytes()),
        DataType::Bool => out.push(n.is_nonzero() as u8),
        other => {
            return Err(EpError::KernelFailed(format!(
                "Cast: unsupported target dtype {other:?}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut, ExecutionProvider};
    use onnx_runtime_ir::{Attribute, NodeId, static_shape};

    fn bytes_to_u64(bytes: &[u8]) -> Vec<u64> {
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| u64::from_le_bytes(*chunk))
            .collect()
    }

    fn cast(to: DataType, input: &Owned, out: &mut Owned) {
        CastKernel {
            to: Some(to),
            float6: true,
            attributes: CastAttributes::defaults(28),
        }
        .execute(&[input.view()], &mut [out.view_mut()])
        .unwrap();
    }

    #[test]
    fn float6_cast_reads_partial_groups_and_strided_codes() {
        let packed = Owned {
            bytes: vec![0x01, 0x0b, 0x02], // E2M3 codes [1, 44, 32].
            shape: vec![3],
            strides: vec![1],
            dtype: DataType::Float6E2M3,
        };
        let mut out = Owned::zeros(DataType::Float32, &[3]);
        let legacy = CastKernel {
            to: Some(DataType::Float32),
            float6: false,
            attributes: CastAttributes::defaults(1),
        };
        let error = legacy
            .execute(&[packed.view()], &mut [out.view_mut()])
            .unwrap_err();
        assert!(error.to_string().contains("opset 28"));
        cast(DataType::Float32, &packed, &mut out);
        assert_eq!(
            out.to_f32().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [0.125_f32, -1.5, -0.0].map(f32::to_bits)
        );
        let mut out = Owned::zeros(DataType::Float32, &[2]);
        cast(DataType::Float32, &packed.with_view(&[2], &[2]), &mut out);
        assert_eq!(out.to_f32()[1].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(out.to_f32()[0], 0.125);
    }

    #[test]
    fn f32_to_i64_truncates_toward_zero() {
        let a = Owned::f32(&[4], &[1.9, -1.9, 2.5, -2.5]);
        let mut out = Owned::zeros(DataType::Int64, &[4]);
        cast(DataType::Int64, &a, &mut out);
        assert_eq!(out.to_i64(), vec![1, -1, 2, -2]);
    }

    #[test]
    fn i64_to_f32_roundtrip() {
        let a = Owned::i64(&[3], &[0, 7, -13]);
        let mut out = Owned::zeros(DataType::Float32, &[3]);
        cast(DataType::Float32, &a, &mut out);
        assert_eq!(out.to_f32(), vec![0.0, 7.0, -13.0]);
    }

    #[test]
    fn uint64_to_f32_avoids_double_rounding_for_contiguous_and_strided_inputs() {
        // ONNX Runtime opset-19 returns 0x5f000001 for this exact boundary
        // value. An f64 intermediate instead rounds to 0x5f000000.
        let value = 9_223_372_586_610_589_697_u64;
        let ort_bits = 0x5f00_0001;
        assert_eq!((value as f32).to_bits(), ort_bits);
        assert_ne!(((value as f64) as f32).to_bits(), ort_bits);

        let contiguous = Owned {
            bytes: value.to_le_bytes().to_vec(),
            shape: vec![1],
            strides: vec![1],
            dtype: DataType::Uint64,
        };
        let mut contiguous_out = Owned::zeros(DataType::Float32, &[1]);
        cast(DataType::Float32, &contiguous, &mut contiguous_out);
        assert_eq!(contiguous_out.to_f32()[0].to_bits(), ort_bits);

        let mut strided = Owned {
            bytes: vec![0; 3 * size_of::<u64>()],
            shape: vec![2],
            strides: vec![2],
            dtype: DataType::Uint64,
        };
        strided.bytes[..8].copy_from_slice(&value.to_le_bytes());
        strided.bytes[16..24].copy_from_slice(&value.to_le_bytes());
        let mut strided_out = Owned::zeros(DataType::Float32, &[2]);
        cast(DataType::Float32, &strided, &mut strided_out);
        assert_eq!(
            strided_out
                .to_f32()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            vec![ort_bits; 2]
        );
    }

    #[test]
    fn i64_to_i32_and_back() {
        let a = Owned::i64(&[2], &[123456, -7]);
        let mut i32out = Owned::zeros(DataType::Int32, &[2]);
        cast(DataType::Int32, &a, &mut i32out);
        assert_eq!(i32out.to_i32(), vec![123456, -7]);
        let mut back = Owned::zeros(DataType::Int64, &[2]);
        cast(DataType::Int64, &i32out, &mut back);
        assert_eq!(back.to_i64(), vec![123456, -7]);
    }

    #[test]
    fn i64_to_u64_and_back_supports_token_sampler_seed_casts() {
        // The workflow token samplers cast the per-row seed Int64 -> Uint64
        // before feeding the counter-RNG. Native must match ONNX/ORT here or
        // decoder/VLM native parity fails before sampling even begins.
        let a = Owned::i64(&[3], &[0, 7, -1]);
        let mut u64out = Owned::zeros(DataType::Uint64, &[3]);
        cast(DataType::Uint64, &a, &mut u64out);
        assert_eq!(bytes_to_u64(&u64out.bytes), vec![0, 7, u64::MAX]);

        let mut back = Owned::zeros(DataType::Int64, &[3]);
        cast(DataType::Int64, &u64out, &mut back);
        assert_eq!(back.to_i64(), vec![0, 7, -1]);
    }

    #[test]
    fn f32_to_bool_nonzero() {
        let a = Owned::f32(&[4], &[0.0, 1.0, -2.5, 0.0]);
        let mut out = Owned::zeros(DataType::Bool, &[4]);
        cast(DataType::Bool, &a, &mut out);
        assert_eq!(out.to_bool(), vec![false, true, true, false]);
    }

    #[test]
    fn bool_to_f32() {
        let a = Owned::bool_(&[3], &[true, false, true]);
        let mut out = Owned::zeros(DataType::Float32, &[3]);
        cast(DataType::Float32, &a, &mut out);
        assert_eq!(out.to_f32(), vec![1.0, 0.0, 1.0]);
    }

    #[test]
    fn nan_casts_to_true_bool() {
        let a = Owned::f32(&[1], &[f32::NAN]);
        let mut out = Owned::zeros(DataType::Bool, &[1]);
        cast(DataType::Bool, &a, &mut out);
        assert_eq!(out.to_bool(), vec![true]);
    }

    #[test]
    fn i32_input_to_f32() {
        let a = Owned::i32(&[3], &[-4, 0, 11]);
        let mut out = Owned::zeros(DataType::Float32, &[3]);
        cast(DataType::Float32, &a, &mut out);
        assert_eq!(out.to_f32(), vec![-4.0, 0.0, 11.0]);
    }

    #[test]
    fn cast_like_uses_target_dtype_for_i32_and_f16() {
        let input = Owned::f32(&[2], &[1.9, -2.5]);
        let target_i32 = Owned::i32(&[], &[0]);
        let mut i32out = Owned::zeros(DataType::Int32, &[2]);
        CastLikeKernel(CastAttributes::defaults(15))
            .execute(&[input.view(), target_i32.view()], &mut [i32out.view_mut()])
            .unwrap();
        assert_eq!(i32out.to_i32(), vec![1, -2]);

        let target_f16 = Owned::f16(&[], &[0.]);
        let mut f16out = Owned::zeros(DataType::Float16, &[2]);
        CastLikeKernel(CastAttributes::defaults(15))
            .execute(&[input.view(), target_f16.view()], &mut [f16out.view_mut()])
            .unwrap();
        assert_eq!(f16out.dtype, DataType::Float16);
        assert!((f16out.to_f16_as_f32()[0] - 1.9).abs() < 1e-3);
        assert_eq!(f16out.to_f16_as_f32()[1], -2.5);
    }

    #[test]
    fn uint8_to_uint4_packs_codes_and_zero_points_low_nibble_first() {
        let input = Owned::u8(&[7], &[0, 1, 7, 8, 15, 16, 255]);
        let mut output = Owned::zeros(DataType::Uint4, &[7]);
        CastKernel {
            to: Some(DataType::Uint4),
            float6: false,
            attributes: CastAttributes::defaults(1),
        }
        .execute(&[input.view()], &mut [output.view_mut()])
        .unwrap();
        assert_eq!(output.bytes, vec![0x10, 0x87, 0x0f, 0x0f]);
    }

    #[test]
    fn packed_cast_claims_are_capability_based_across_opsets() {
        let provider = crate::CpuExecutionProvider::new().unwrap();
        let mut node = Node::new(NodeId(0), "Cast", vec![], vec![]);
        node.attributes
            .insert("to".into(), Attribute::Int(DataType::Uint4 as i64));
        let shape = static_shape([7]);
        assert!(
            provider
                .supports_op(
                    &node,
                    1,
                    std::slice::from_ref(&shape),
                    &[DataType::Uint8],
                    &[]
                )
                .is_supported()
        );
        node.attributes
            .insert("to".into(), Attribute::Int(DataType::Int2 as i64));
        assert!(
            provider
                .supports_op(&node, 1, &[shape], &[DataType::Uint8], &[])
                .is_supported()
        );

        node.attributes
            .insert("to".into(), Attribute::Int(DataType::Float8E4M3FN as i64));
        assert!(
            provider
                .supports_op(&node, 25, &[static_shape([7])], &[DataType::Uint4], &[],)
                .reason()
                .is_some_and(|reason| reason.contains("does not support target dtype"))
        );
        node.attributes
            .insert("to".into(), Attribute::Int(DataType::Uint4 as i64));
        assert!(
            provider
                .supports_op(
                    &node,
                    25,
                    &[static_shape([7])],
                    &[DataType::Float8E4M3FN],
                    &[],
                )
                .reason()
                .is_some_and(|reason| reason.contains("does not support source dtype"))
        );
    }

    #[test]
    fn float6_claims_follow_cast_28_widening_semantics() {
        let provider = crate::CpuExecutionProvider::new().unwrap();
        let shape = static_shape([3]);
        let mut cast = Node::new(NodeId(0), "Cast", vec![], vec![]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        assert!(
            provider
                .supports_op(
                    &cast,
                    27,
                    std::slice::from_ref(&shape),
                    &[DataType::Float6E2M3],
                    &[],
                )
                .reason()
                .is_some_and(|reason| reason.contains("opset 28"))
        );
        assert!(
            provider
                .supports_op(
                    &cast,
                    28,
                    std::slice::from_ref(&shape),
                    &[DataType::Float6E2M3],
                    &[],
                )
                .is_supported()
        );
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Int32 as i64));
        assert!(
            provider
                .supports_op(
                    &cast,
                    28,
                    std::slice::from_ref(&shape),
                    &[DataType::Float6E2M3],
                    &[],
                )
                .reason()
                .is_some_and(|reason| reason.contains("supports only"))
        );

        let cast_like = Node::new(NodeId(1), "CastLike", vec![], vec![]);
        assert!(
            provider
                .supports_op(
                    &cast_like,
                    15,
                    &[shape.clone(), shape],
                    &[DataType::Float6E2M3, DataType::Float32],
                    &[],
                )
                .reason()
                .is_some_and(|reason| reason.contains("standard Cast"))
        );
    }

    #[test]
    fn packed_integer_casts_cover_signed_widths_strides_and_zero_tail_bits() {
        let input = Owned {
            bytes: vec![0x10, 0x87, 0xff],
            shape: vec![5],
            strides: vec![1],
            dtype: DataType::Uint4,
        };
        let mut int2 = Owned::zeros(DataType::Int2, &[5]);
        CastKernel {
            to: Some(DataType::Int2),
            float6: false,
            attributes: CastAttributes::defaults(1),
        }
        .execute(&[input.view()], &mut [int2.view_mut()])
        .unwrap();
        assert_eq!(int2.bytes, vec![0x34, 0x03]);
        assert_eq!(int2.bytes[1] & 0xfc, 0, "unused tail bits must be zero");

        let shape = [3];
        let negative_stride = [-1];
        let negative_input = TensorView::new(
            DevicePtr(unsafe { input.bytes.as_ptr().add(1) }.cast()),
            DataType::Uint4,
            &shape,
            &negative_stride,
            DeviceId::cpu(),
        );
        let mut reversed = Owned::zeros(DataType::Int8, &shape);
        CastKernel {
            to: Some(DataType::Int8),
            float6: false,
            attributes: CastAttributes::defaults(1),
        }
        .execute(&[negative_input], &mut [reversed.view_mut()])
        .unwrap();
        assert_eq!(reversed.bytes, vec![7, 1, 0]);

        let strided = input.with_view(&[3], &[2]);
        let mut unpacked = Owned::zeros(DataType::Int8, &[3]);
        CastKernel {
            to: Some(DataType::Int8),
            float6: false,
            attributes: CastAttributes::defaults(1),
        }
        .execute(&[strided.view()], &mut [unpacked.view_mut()])
        .unwrap();
        assert_eq!(unpacked.bytes, vec![0, 7, 15]);

        let source = Owned::u8(&shape, &[4, 5, 6]);
        let mut negative_output_bytes: [u8; 2] = [0xaa, 0xaa];
        let negative_output = TensorMut::new(
            DevicePtrMut(unsafe { negative_output_bytes.as_mut_ptr().add(1) }.cast()),
            DataType::Uint4,
            &shape,
            &negative_stride,
            DeviceId::cpu(),
        );
        CastKernel {
            to: Some(DataType::Uint4),
            float6: false,
            attributes: CastAttributes::defaults(1),
        }
        .execute(&[source.view()], &mut [negative_output])
        .unwrap();
        assert_eq!(negative_output_bytes, [0x56, 0xa4]);
    }

    #[test]
    fn float_to_int4_matches_onnx_wrapping_reference_semantics() {
        let input = Owned::f32(&[6], &[-20.0, -8.9, -7.9, 7.9, 8.0, f32::NAN]);
        let mut output = Owned::zeros(DataType::Int4, &[6]);
        CastKernel {
            to: Some(DataType::Int4),
            float6: false,
            attributes: CastAttributes::defaults(1),
        }
        .execute(&[input.view()], &mut [output.view_mut()])
        .unwrap();
        assert_eq!(output.bytes, vec![0x8c, 0x79, 0x08]);
    }

    #[test]
    fn cast_like_25_uses_packed_target_dtype() {
        let input = Owned::u8(&[5], &[0, 1, 2, 3, 4]);
        let target = Owned::zeros(DataType::Uint2, &[]);
        let mut output = Owned::zeros(DataType::Uint2, &[5]);
        CastLikeKernel(CastAttributes::defaults(24))
            .execute(&[input.view(), target.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.bytes, vec![0xe4, 0x00]);
    }

    #[test]
    fn f32_out_of_range_saturates_to_target_int() {
        // A float far outside i32/i16/i8 range must SATURATE to the target's
        // bound, not wrap. The old i64-intermediate path wrapped narrow targets.
        let big = 1.0e20_f32;
        let neg = -1.0e20_f32;

        let a = Owned::f32(&[2], &[big, neg]);
        let mut i32out = Owned::zeros(DataType::Int32, &[2]);
        cast(DataType::Int32, &a, &mut i32out);
        assert_eq!(i32out.to_i32(), vec![i32::MAX, i32::MIN]);

        let mut i64out = Owned::zeros(DataType::Int64, &[2]);
        cast(DataType::Int64, &a, &mut i64out);
        assert_eq!(i64out.to_i64(), vec![i64::MAX, i64::MIN]);
    }

    #[test]
    fn f32_out_of_range_saturates_unsigned() {
        // Negative and over-range floats clamp to [0, u8::MAX] for uint8.
        let a = Owned::f32(&[3], &[-5.0, 300.0, 42.0]);
        let mut out = Owned::zeros(DataType::Uint8, &[3]);
        cast(DataType::Uint8, &a, &mut out);
        // uint8 lane holds the saturated values one byte each.
        assert_eq!(out.bytes, vec![0u8, 255u8, 42u8]);
    }

    #[test]
    fn nan_casts_to_zero_int() {
        // ONNX Cast maps NaN → 0 for integer targets (Rust `as` does the same).
        let a = Owned::f32(&[1], &[f32::NAN]);
        let mut out = Owned::zeros(DataType::Int32, &[1]);
        cast(DataType::Int32, &a, &mut out);
        assert_eq!(out.to_i32(), vec![0]);
    }

    #[test]
    fn missing_to_attribute_errors() {
        let a = Owned::f32(&[1], &[1.0]);
        let mut out = Owned::zeros(DataType::Int64, &[1]);
        let err = CastKernel {
            to: None,
            float6: false,
            attributes: CastAttributes::defaults(1),
        }
        .execute(&[a.view()], &mut [out.view_mut()]);
        assert!(err.is_err());
    }

    #[test]
    fn cast_to_string_is_rejected_with_actionable_error() {
        // ep-cpu has no raw string layout: Cast to String must fail loudly
        // (RULE #1) rather than produce garbage.
        let a = Owned::f32(&[1], &[1.0]);
        let mut out = Owned::zeros(DataType::String, &[1]);
        let err = CastKernel {
            to: Some(DataType::String),
            float6: false,
            attributes: CastAttributes::defaults(1),
        }
        .execute(&[a.view()], &mut [out.view_mut()]);
        let msg = format!("{}", err.unwrap_err());
        assert!(msg.contains("string conversion"), "message was: {msg}");
        assert!(msg.contains("HOW:"), "message must be actionable: {msg}");
    }

    #[test]
    fn cast_from_string_is_rejected_with_actionable_error() {
        // Casting a String source is equally unsupported on ep-cpu.
        let a = Owned::zeros(DataType::String, &[1]);
        let mut out = Owned::zeros(DataType::Float32, &[1]);
        let err = CastKernel {
            to: Some(DataType::Float32),
            float6: false,
            attributes: CastAttributes::defaults(1),
        }
        .execute(&[a.view()], &mut [out.view_mut()]);
        let msg = format!("{}", err.unwrap_err());
        assert!(msg.contains("string conversion"), "message was: {msg}");
    }
}

/// Bit-exactness of the contiguous fast path against the generic strided path.
///
/// `cast_contiguous` (and its SIMD arms) must be a pure optimisation: for every
/// input bit pattern it has to produce byte-for-byte what `read_src` +
/// `write_num` produced before it existed. NaN payloads, signed zeros,
/// subnormals and float->int saturation all round-trip through raw bytes here,
/// so a payload or rounding-mode difference cannot hide behind `==` on floats.
#[cfg(test)]
mod contiguous_fast_path_tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    /// The per-element computation the generic path performs, extracted so the
    /// fast path can be diffed against it directly.
    fn reference_bytes(from: DataType, to: DataType, src: &[u8]) -> Vec<u8> {
        let esize = elem_size(from).unwrap();
        let mut out = Vec::with_capacity(src.len() / esize * elem_size(to).unwrap());
        for chunk in src.chunks_exact(esize) {
            let mut buf = [0u8; 8];
            buf[..esize].copy_from_slice(chunk);
            write_num(&mut out, decode(from, &buf).unwrap(), to).unwrap();
        }
        out
    }

    fn run_kernel(from: DataType, to: DataType, src: &[u8]) -> Vec<u8> {
        let n = src.len() / elem_size(from).unwrap();
        let mut input = Owned::zeros(from, &[n]);
        input.bytes.copy_from_slice(src);
        let mut output = Owned::zeros(to, &[n]);
        CastKernel {
            to: Some(to),
            float6: false,
            attributes: CastAttributes::defaults(1),
        }
        .execute(&[input.view()], &mut [output.view_mut()])
        .unwrap();
        output.bytes
    }

    #[test]
    fn fused_float32_quiets_signalling_nan_without_changing_other_payload_bits() {
        let input = [
            0x7f80_0001u32,
            0xff81_2345,
            0x7fc1_2345,
            0xffc0_0001,
            0x7f80_0000,
            0xff80_0000,
            0x0000_0001,
            0x8000_0000,
        ];
        let expected = [
            0x7fc0_0001u32,
            0xffc1_2345,
            0x7fc1_2345,
            0xffc0_0001,
            0x7f80_0000,
            0xff80_0000,
            0x0000_0001,
            0x8000_0000,
        ];
        let source = input
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect::<Vec<_>>();
        let expected = expected
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect::<Vec<_>>();
        let mut fused = vec![0; source.len()];
        assert!(cast_contiguous_float(
            DataType::Float32,
            DataType::Float32,
            &source,
            &mut fused
        ));
        assert_eq!(fused, expected);
        assert_eq!(
            run_kernel(DataType::Float32, DataType::Float32, &source),
            expected
        );
        assert_eq!(
            reference_bytes(DataType::Float32, DataType::Float32, &source),
            expected
        );
    }

    const TARGETS: [DataType; 13] = [
        DataType::Float32,
        DataType::Float64,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Int64,
        DataType::Int32,
        DataType::Int16,
        DataType::Int8,
        DataType::Uint8,
        DataType::Uint16,
        DataType::Uint32,
        DataType::Uint64,
        DataType::Bool,
    ];

    fn all_16_bit_patterns() -> Vec<u8> {
        let mut v = Vec::with_capacity(1 << 17);
        for bits in 0..=u16::MAX {
            v.extend_from_slice(&bits.to_le_bytes());
        }
        v
    }

    /// Every one of the 65536 f16 encodings -- both zeros, all subnormals, both
    /// infinities and every quiet and **signalling** NaN payload -- converted to
    /// all 12 fixed-width targets. This is what pins the F16C `widen` arm and
    /// the float->int saturation rules.
    #[test]
    fn every_float16_pattern_matches_the_generic_path() {
        let src = all_16_bit_patterns();
        for to in TARGETS {
            let got = run_kernel(DataType::Float16, to, &src);
            let want = reference_bytes(DataType::Float16, to, &src);
            let mut fused = vec![0; want.len()];
            if cast_contiguous_float(DataType::Float16, to, &src, &mut fused) {
                assert_eq!(fused, want, "fused float16 -> {to:?}");
            }
            assert_eq!(
                got, want,
                "float16 -> {to:?} diverged from the generic path"
            );
        }
    }

    /// Same exhaustive sweep for bfloat16, pinning the AVX2 `widen_quieting`
    /// arm including its signalling-NaN quieting.
    #[test]
    fn every_bfloat16_pattern_matches_the_generic_path() {
        let src = all_16_bit_patterns();
        for to in TARGETS {
            let got = run_kernel(DataType::BFloat16, to, &src);
            let want = reference_bytes(DataType::BFloat16, to, &src);
            let mut fused = vec![0; want.len()];
            if cast_contiguous_float(DataType::BFloat16, to, &src, &mut fused) {
                assert_eq!(fused, want, "fused bfloat16 -> {to:?}");
            }
            assert_eq!(
                got, want,
                "bfloat16 -> {to:?} diverged from the generic path"
            );
        }
    }

    /// f32 sources over an adversarial value set, into every target. Covers the
    /// `narrow` arms (round-to-nearest-even, overflow to infinity, subnormal
    /// flush behaviour) and float->integer saturation at every width.
    #[test]
    fn adversarial_float32_values_match_the_generic_path() {
        let mut vals: Vec<f32> = vec![
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            1.0,
            -1.0,
            0.5,
            -0.5,
            1.5,
            2.5,
            -1.5,
            -2.5,
            65504.0,
            -65504.0,
            65520.0,
            65536.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            i8::MAX as f32,
            i8::MIN as f32,
            u8::MAX as f32,
            i16::MAX as f32,
            i16::MIN as f32,
            u16::MAX as f32,
            i32::MAX as f32,
            i32::MIN as f32,
            u32::MAX as f32,
            i64::MAX as f32,
            i64::MIN as f32,
            1e30,
            -1e30,
            6.1e-5,
            -6.1e-5,
            5.96e-8,
        ];
        // Quiet and signalling NaNs of both signs, plus a few payloads.
        for bits in [
            0x7FC0_0000u32,
            0xFFC0_0000,
            0x7F80_0001,
            0xFF80_0001,
            0x7FFF_FFFF,
        ] {
            vals.push(f32::from_bits(bits));
        }
        // A dense ramp so ordinary values are covered too, and so the run spans
        // several staging chunks and ends on a partial one.
        for i in 0..5000 {
            vals.push((i as f32 - 2500.0) * 0.37);
        }
        let mut src = Vec::with_capacity(vals.len() * 4);
        for v in &vals {
            src.extend_from_slice(&v.to_le_bytes());
        }
        for to in TARGETS {
            let got = run_kernel(DataType::Float32, to, &src);
            let want = reference_bytes(DataType::Float32, to, &src);
            // Exercise the fused path even on hosts where the aligned kernel
            // selects a pre-existing SIMD conversion instead. Signalling NaN
            // quieting must match the original f64 intermediate exactly.
            let mut fused = vec![0; want.len()];
            if cast_contiguous_float(DataType::Float32, to, &src, &mut fused) {
                assert_eq!(fused, want, "fused float32 -> {to:?}");
            }
            assert_eq!(
                got, want,
                "float32 -> {to:?} diverged from the generic path"
            );
        }
    }

    /// Integer and bool sources, including the values where float->int and
    /// int->int differ (wrap vs saturate) and where i64 -> f32 double-rounds
    /// through f64.
    #[test]
    fn integer_sources_match_the_generic_path() {
        let ints: Vec<i64> = vec![
            0,
            1,
            -1,
            127,
            128,
            -128,
            255,
            256,
            32767,
            -32768,
            65535,
            i32::MAX as i64,
            i32::MIN as i64,
            u32::MAX as i64,
            i64::MAX,
            i64::MIN,
            (1i64 << 53) + 1,
            -((1i64 << 53) + 1),
            (1i64 << 62) + 12345,
        ];
        for (from, esize) in [
            (DataType::Int64, 8usize),
            (DataType::Int32, 4),
            (DataType::Int16, 2),
            (DataType::Int8, 1),
            (DataType::Uint8, 1),
            (DataType::Uint16, 2),
            (DataType::Uint32, 4),
            (DataType::Bool, 1),
        ] {
            let mut src = Vec::new();
            for v in &ints {
                src.extend_from_slice(&v.to_le_bytes()[..esize]);
            }
            for to in TARGETS {
                let got = run_kernel(from, to, &src);
                let want = reference_bytes(from, to, &src);
                assert_eq!(
                    got, want,
                    "{from:?} -> {to:?} diverged from the generic path"
                );
            }
        }
    }

    /// Lengths around the staging-chunk boundary and the 8-wide vector width,
    /// so a tail bug in either the staged loop or the SIMD arms cannot hide
    /// behind a large aligned run.
    #[test]
    fn chunk_and_vector_boundary_lengths_match_the_generic_path() {
        let mut lengths: Vec<usize> = (0..20).collect();
        for base in [CAST_STAGE_CHUNK, 2 * CAST_STAGE_CHUNK] {
            for delta in 0..=8 {
                lengths.push(base + delta);
                lengths.push(base - delta);
            }
        }
        for n in lengths {
            for (from, to) in [
                (DataType::Float16, DataType::Float32),
                (DataType::Float32, DataType::Float16),
                (DataType::BFloat16, DataType::Float32),
                (DataType::Float32, DataType::BFloat16),
                (DataType::Float32, DataType::Uint8),
                (DataType::Int64, DataType::Float32),
            ] {
                let esize = elem_size(from).unwrap();
                let src: Vec<u8> = (0..n * esize).map(|i| (i * 37 + 11) as u8).collect();
                let got = run_kernel(from, to, &src);
                let want = reference_bytes(from, to, &src);
                assert_eq!(got, want, "{from:?} -> {to:?} diverged at n={n}");
            }
        }
    }

    #[test]
    fn fused_float_pairs_match_byte_reference_at_unaligned_origins() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        let floats = [
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float32,
            DataType::Float64,
        ];
        // Include every exponent class, both signs, signalling NaNs, and a
        // partial final chunk without relying on the host SIMD instruction set.
        for from in floats {
            let size = elem_size(from).unwrap();
            let src: Vec<u8> = (0..257 * size).map(|i| (i * 37 + 11) as u8).collect();
            for to in floats {
                let expected = reference_bytes(from, to, &src);
                let mut source = vec![0xa5; src.len() + 2];
                source[1..1 + src.len()].copy_from_slice(&src);
                let mut actual = vec![0xa5; expected.len() + 2];
                assert!(cast_contiguous_float(
                    from,
                    to,
                    &source[1..1 + src.len()],
                    &mut actual[1..1 + expected.len()]
                ));
                assert_eq!(
                    &actual[1..1 + expected.len()],
                    expected,
                    "direct {from:?} -> {to:?}"
                );
                actual.fill(0xa5);
                let shape = [257];
                let strides = [1];
                // SAFETY: each byte origin points into its own live allocation
                // with the exact extent for 257 elements. The separate buffers
                // are nonaliasing; no typed aligned references are constructed.
                let (input, output) = unsafe {
                    (
                        TensorView::new(
                            DevicePtr(source.as_ptr().add(1).cast()),
                            from,
                            &shape,
                            &strides,
                            DeviceId::cpu(),
                        ),
                        TensorMut::new(
                            DevicePtrMut(actual.as_mut_ptr().add(1).cast()),
                            to,
                            &shape,
                            &strides,
                            DeviceId::cpu(),
                        ),
                    )
                };
                CastKernel {
                    to: Some(to),
                    float6: false,
                    attributes: CastAttributes::defaults(1),
                }
                .execute(&[input], &mut [output])
                .unwrap();
                assert_eq!(
                    &actual[1..1 + expected.len()],
                    expected,
                    "kernel {from:?} -> {to:?}"
                );
                assert_eq!(actual[0], 0xa5);
                assert_eq!(actual[actual.len() - 1], 0xa5);
            }
        }
    }

    #[test]
    fn fused_float64_sources_preserve_rounding_nan_payloads_and_subnormals() {
        let mut bits = vec![
            0,
            1,
            0x8000_0000_0000_0000,
            0x8000_0000_0000_0001,
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x7ff0_0000_0000_0001,
            0xfff0_0000_0000_0001,
            0x7ff8_1234_5678_9abc,
            0xfff8_1234_5678_9abc,
        ];
        // Values at either side of f32 rounding ties expose an accidental
        // f64->f16/bf16 shortcut that skips the established f32 intermediate.
        for value in [1., -1., 65504., 65520., f64::from(f32::MIN_POSITIVE)] {
            let center = value.to_bits();
            bits.extend([center - 1, center, center + 1]);
        }
        let mut state = 17u64;
        for _ in 0..4097 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            bits.push(state);
        }
        let src: Vec<_> = bits.into_iter().flat_map(u64::to_le_bytes).collect();
        for to in [
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float32,
            DataType::Float64,
        ] {
            let expected = reference_bytes(DataType::Float64, to, &src);
            let mut actual = vec![0; expected.len()];
            assert!(cast_contiguous_float(
                DataType::Float64,
                to,
                &src,
                &mut actual
            ));
            assert_eq!(actual, expected, "float64 -> {to:?}");
        }
    }

    /// A non-row-major input must still go through the generic strided walk and
    /// produce the transposed reading, so the fast path cannot be taken
    /// unconditionally.
    #[test]
    fn strided_input_still_uses_the_generic_path() {
        let input =
            Owned::f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).with_view(&[3, 2], &[1, 3]);
        assert!(!input.view().is_contiguous());
        let mut output = Owned::zeros(DataType::Float32, &[3, 2]);
        CastKernel {
            to: Some(DataType::Float32),
            float6: false,
            attributes: CastAttributes::defaults(1),
        }
        .execute(&[input.view()], &mut [output.view_mut()])
        .unwrap();
        assert_eq!(output.to_f32(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }
}
