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

use std::mem::MaybeUninit;

use nxrt_ep_api::float8_cast::{self, CastAttributes, Float8};
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::{
    DataType, Node, Shape,
    packed_integer::{PackedInteger, cast_unsupported_reason, packed_integer},
};

use super::{check_arity, checked_dense_byte_len, elem_size, view_may_overlap_output};
use crate::strided::next_index;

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

/// Parse the ONNX `Cast` `to` attribute without silent `i64 -> i32` truncation.
/// Returns `Ok(None)` when absent, `Ok(Some(dt))` when valid, or `Err(reason)`
/// when present with a non-integer or out-of-range/unknown ONNX dtype value.
fn parse_cast_to(node: &Node) -> std::result::Result<Option<DataType>, String> {
    match node.attr("to") {
        None => Ok(None),
        Some(nxrt_ir::Attribute::Int(raw)) => i32::try_from(*raw)
            .ok()
            .and_then(DataType::from_onnx)
            .map(Some)
            .ok_or_else(|| format!("Cast: unsupported or out-of-range `to` attribute value {raw}")),
        Some(_) => Err("Cast: `to` attribute must be an integer".into()),
    }
}

impl KernelFactory for CastFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        _input_shapes: &[Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        let target = match parse_cast_to(node) {
            Ok(target) => target,
            Err(reason) => return Some(reason),
        };
        let source = input_dtypes.first().copied();
        cast_unsupported_reason("Cast", opset, self.opset >= 28, source, target)
            .or_else(|| float8_cast::unsupported_reason("Cast", self.opset, source, target))
    }

    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let to = parse_cast_to(node).map_err(EpError::KernelFailed)?;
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
    fn uses_workspace(&self) -> bool {
        false
    }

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
    fn uses_workspace(&self) -> bool {
        false
    }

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
    let byte_len = src.len().checked_mul(out_esize).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{op}: output byte length overflow ({} * {out_esize}); reduce tensor dimensions",
            src.len()
        ))
    })?;
    if byte_len > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "{op}: output byte length ({byte_len} bytes) exceeds allocation limit"
        )));
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(byte_len).map_err(|_| {
        EpError::KernelFailed(format!(
            "{op}: failed to allocate {byte_len} bytes for output"
        ))
    })?;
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
    if !input.device.is_host_accessible() || !output.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Cast from {:?} to {to:?} requires Host-accessible input ({:?}) and output ({:?}) storage",
                input.dtype, input.device, output.device
            ),
        });
    }
    if input.shape != output.shape {
        return Err(EpError::KernelFailed(format!(
            "Cast from {:?} to {to:?} requires matching input and output shapes, got {:?} and {:?}",
            input.dtype, input.shape, output.shape
        )));
    }
    if input.shape.contains(&0) {
        return Ok(());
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
        let byte_len = values
            .len()
            .checked_mul(out_esize)
            .ok_or_else(|| EpError::KernelFailed("Cast: output byte length overflow".into()))?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(byte_len).map_err(|_| {
            EpError::KernelFailed(format!(
                "Cast: failed to allocate {byte_len} bytes for output"
            ))
        })?;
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
    let (n, _) = checked_dense_byte_len(view.shape, std::mem::size_of::<Num>())?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut values = Vec::new();
    values.try_reserve_exact(n).map_err(|_| {
        EpError::KernelFailed(format!("Cast: failed to allocate {n} staging values"))
    })?;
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
    let n = if output.shape.contains(&0) {
        0
    } else {
        nxrt_ir::checked_numel(output.shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Cast: packed output shape {:?} overflows element count",
                output.shape
            ))
        })?
    };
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
        let storage_len = output.dtype.checked_storage_bytes(n).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Cast: packed output {:?} storage length overflows for {n} elements",
                output.dtype
            ))
        })?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(storage_len).map_err(|_| {
            EpError::KernelFailed(format!(
                "Cast: failed to allocate {storage_len} bytes for packed output"
            ))
        })?;
        bytes.resize(storage_len, 0u8);
        for (element, &value) in values.iter().enumerate() {
            let bit = element * packed.bits() as usize;
            bytes[bit / 8] |= packed_code(value, packed) << (bit % 8);
        }
        // SAFETY: the validated contiguous packed output owns exactly
        // `storage_len` bytes. The zero-filled staging buffer also makes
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
    if !input.device.is_host_accessible() || !output.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Cast from {:?} to {:?} requires Host-accessible input ({:?}) and output ({:?}) storage",
                input.dtype, output.dtype, input.device, output.device
            ),
        });
    }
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
    let out_esize = elem_size(output.dtype)?;
    let (n, len) = checked_dense_byte_len(output.shape, out_esize)?;
    if n == 0 {
        return Ok(());
    }
    if !input.is_contiguous() || !output.is_contiguous() {
        if len > isize::MAX as usize {
            return Err(EpError::KernelFailed(format!(
                "Cast from FLOAT6: output byte count ({len}) exceeds allocation limit"
            )));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(|_| {
            EpError::KernelFailed(format!("Cast from FLOAT6: failed to allocate {len} bytes"))
        })?;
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
    let src_len = input.dtype.checked_storage_bytes(n).ok_or_else(|| {
        EpError::KernelFailed("Cast from FLOAT6: source storage byte count overflows".into())
    })?;
    if src_len > isize::MAX as usize || len > isize::MAX as usize {
        return Err(EpError::KernelFailed(
            "Cast from FLOAT6: contiguous buffer exceeds addressable slice limit".into(),
        ));
    }
    // SAFETY: validated host-accessible contiguous views of `src_len`/`len` <= `isize::MAX`.
    let src_ptr = input.data_ptr::<u8>();
    let dst_ptr = output.data_ptr_mut::<MaybeUninit<u8>>();
    let src = unsafe { std::slice::from_raw_parts(src_ptr, src_len) };
    let snapshot;
    let src = if byte_ranges_overlap(src_ptr, src_len, dst_ptr.cast(), len) {
        snapshot = src.to_vec();
        snapshot.as_slice()
    } else {
        src
    };
    // The borrowed source is disjoint from the destination, or was copied.
    // `MaybeUninit<u8>` keeps uninitialized `HostAllocator` outputs sound.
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
    let (src_start, dst_start) = (src.addr(), dst.addr());
    let (Some(src_end), Some(dst_end)) = (
        src_start.checked_add(src_len),
        dst_start.checked_add(dst_len),
    ) else {
        return true;
    };
    src_start < dst_end && dst_start < src_end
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

#[inline(always)]
fn copy_to_uninit(dst: &mut [MaybeUninit<u8>], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    // SAFETY: `dst` and `src` are valid non-overlapping Rust slices of equal
    // byte length; `MaybeUninit<u8>` has identical layout to `u8`.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
    }
}

fn write_float6<const WIDTH: usize>(
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    count: usize,
    table: [[u8; WIDTH]; 64],
) {
    for (group, out) in src.chunks(3).zip(dst.chunks_mut(4 * WIDTH)) {
        let mut bytes = [0; 4];
        bytes[..group.len()].copy_from_slice(group);
        let packed = u32::from_le_bytes(bytes);
        for (lane, element) in out.chunks_exact_mut(WIDTH).enumerate() {
            let code = (packed >> (6 * lane)) as usize & 63;
            copy_to_uninit(element, &table[code]);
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

impl_lane!(
    lane::F32,
    4,
    |b| Num::F(f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64),
    |n, o| o.copy_from_slice(&n.to_f32().to_le_bytes())
);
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

/// Encode `n` staged `Num`s into contiguous `D` elements without requiring
/// `dst` to be pre-initialized.
fn encode_run<D: EncodeLane>(stage: &[Num], dst: &mut [MaybeUninit<u8>], n: usize) {
    let mut tmp = [0u8; 8];
    for (k, &v) in stage.iter().enumerate().take(n) {
        D::encode(v, &mut tmp[..D::SIZE]);
        copy_to_uninit(&mut dst[k * D::SIZE..(k + 1) * D::SIZE], &tmp[..D::SIZE]);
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
    let (Ok(src_esize), Ok(dst_esize)) = (elem_size(input.dtype), elem_size(to)) else {
        return Ok(false);
    };
    let (n, src_bytes) = checked_dense_byte_len(input.shape, src_esize)?;
    let (out_n, dst_bytes) = checked_dense_byte_len(output.shape, dst_esize)?;
    if n != out_n {
        return Ok(false);
    }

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

    input.validate()?;
    output.validate()?;
    if !input.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Cast: input tensor is on non-host device {:?}; transfer it to CPU first",
                input.device
            ),
        });
    }
    if !output.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Cast: output tensor is on non-host device {:?}; allocate the output on CPU",
                output.device
            ),
        });
    }
    if n == 0 {
        return Ok(true);
    }
    if src_bytes > isize::MAX as usize || dst_bytes > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "Cast: contiguous buffer exceeds addressable slice limit (src {src_bytes} B, dst {dst_bytes} B)"
        )));
    }

    // The generic path materialises the whole result before touching the
    // output, so it tolerates an aliasing in-place Cast; this one writes as it
    // reads. Fall back when input and output may overlap.
    if view_may_overlap_output(input, output) {
        return Ok(false);
    }

    // SAFETY: both views are validated, host-accessible, row-major contiguous,
    // and proven disjoint by `view_may_overlap_output` with byte counts `<= isize::MAX`.
    // Using `&mut [MaybeUninit<u8>]` for `dst` keeps uninitialized `HostAllocator`
    // outputs sound.
    let src = unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), src_bytes) };
    let dst = unsafe {
        std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<u8>>(), dst_bytes)
    };

    // Same-dtype fixed-width integer Cast is a direct byte copy (Bool still
    // normalizes arbitrary nonzero bytes to 1, and floats may quiet sNaNs).
    if input.dtype == to
        && matches!(
            to,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::Uint8
                | DataType::Uint16
                | DataType::Uint32
                | DataType::Uint64
        )
    {
        copy_to_uninit(dst, src);
        return Ok(true);
    }

    // The SIMD helpers require element alignment on both pointers; unaligned
    // floating-point views use the byte-based fused loop below.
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
fn cast_float_run<S: DecodeLane, D: EncodeLane>(src: &[u8], dst: &mut [MaybeUninit<u8>]) {
    let mut tmp = [0u8; 8];
    for (source, destination) in src.chunks_exact(S::SIZE).zip(dst.chunks_exact_mut(D::SIZE)) {
        D::encode(S::decode(source), &mut tmp[..D::SIZE]);
        copy_to_uninit(destination, &tmp[..D::SIZE]);
    }
}

fn cast_float_target<S: DecodeLane>(to: DataType, src: &[u8], dst: &mut [MaybeUninit<u8>]) {
    match to {
        DataType::Float32 => cast_float_run::<S, lane::F32>(src, dst),
        DataType::Float64 => cast_float_run::<S, lane::F64>(src, dst),
        DataType::Float16 => cast_float_run::<S, lane::F16>(src, dst),
        DataType::BFloat16 => cast_float_run::<S, lane::BF16>(src, dst),
        _ => unreachable!("floating-point target eligibility was checked"),
    }
}

fn cast_contiguous_float(
    from: DataType,
    to: DataType,
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
) -> bool {
    if !matches!(
        to,
        DataType::Float32 | DataType::Float64 | DataType::Float16 | DataType::BFloat16
    ) {
        return false;
    }
    match from {
        // LLVM can fold f32 -> f64 -> f32 into a byte copy. Preserve the
        // generic conversion's quiet bit even when the casts disappear.
        DataType::Float32 if to == DataType::Float32 => {
            for (input, output) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
                let bits = u32::from_le_bytes([input[0], input[1], input[2], input[3]]);
                let quiet = if bits & 0x7fff_ffff > f32::INFINITY.to_bits() {
                    bits | 0x0040_0000
                } else {
                    bits
                };
                copy_to_uninit(output, &quiet.to_le_bytes());
            }
        }
        DataType::Float32 => cast_float_target::<lane::F32>(to, src, dst),
        DataType::Float64 => cast_float_target::<lane::F64>(to, src, dst),
        DataType::Float16 => cast_float_target::<lane::F16>(to, src, dst),
        DataType::BFloat16 => cast_float_target::<lane::BF16>(to, src, dst),
        _ => return false,
    }
    true
}

/// Minimum element count before `cast_contiguous_simd` fans out across
/// `task_runtime` workers (128–256 KiB of payload, where memory bandwidth
/// benefits from multi-core saturation without paying dispatch overhead on
/// small decode tensors).
#[cfg(any(
    all(target_arch = "x86_64", target_endian = "little"),
    all(target_arch = "aarch64", target_endian = "little", not(miri))
))]
const CAST_PARALLEL_MIN_ELEMS: usize = 64 * 1024;
#[cfg(any(
    all(target_arch = "x86_64", target_endian = "little"),
    all(target_arch = "aarch64", target_endian = "little", not(miri))
))]
const CAST_PARALLEL_CHUNK_ELEMS: usize = 16 * 1024;

#[cfg(any(
    all(target_arch = "x86_64", target_endian = "little"),
    all(target_arch = "aarch64", target_endian = "little", not(miri))
))]
fn run_cast_chunks<F>(
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    n: usize,
    src_esize: usize,
    dst_esize: usize,
    body: F,
) where
    F: Fn(&[u8], &mut [MaybeUninit<u8>], usize) + Sync,
{
    if n < CAST_PARALLEL_MIN_ELEMS
        || !crate::task_runtime::caller_has_standard_fp_mode()
        || crate::task_runtime::in_task()
        || crate::kernels::decoded_projection::in_explicit_rayon_pool()
    {
        body(src, dst, n);
        return;
    }
    crate::task_runtime::chunk_runs_mut(
        dst,
        dst_esize,
        CAST_PARALLEL_CHUNK_ELEMS,
        |first_elem, dst_run| {
            let count = dst_run.len() / dst_esize;
            let src_run = &src[first_elem * src_esize..(first_elem + count) * src_esize];
            body(src_run, dst_run, count);
        },
    );
}

/// Vector conversions for the float-to-float pairs that dominate transformer
/// graphs, where an inlined mixed-precision function turns into a `Cast` on
/// either side of every arithmetic node.
///
/// Writes through raw typed pointers (`*_ptr`) so uninitialized `HostAllocator`
/// output buffers remain sound. Each path is bit-identical to the
/// [`decode`]/[`write_num`] pair it replaces (including sNaN quieting and
/// round-to-nearest-even).
fn cast_contiguous_simd(
    from: DataType,
    to: DataType,
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    n: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use crate::dtype::{bf16x, f16c};
        // SAFETY (all six arms): `src`/`dst` were built above from validated
        // disjoint contiguous views holding `n` aligned elements of the stated
        // dtypes; raw-pointer `*_ptr` helpers do not require initialized `dst`.
        match (from, to) {
            (DataType::Float16, DataType::Float32) if f16c::available() => {
                debug_assert_eq!(src.as_ptr().align_offset(align_of::<u16>()), 0);
                debug_assert_eq!(dst.as_ptr().align_offset(align_of::<f32>()), 0);
                run_cast_chunks(src, dst, n, 2, 4, |s_bytes, d_bytes, count| {
                    let s = unsafe {
                        std::slice::from_raw_parts(s_bytes.as_ptr().cast::<u16>(), count)
                    };
                    unsafe { f16c::widen_ptr(s, d_bytes.as_mut_ptr().cast::<f32>()) };
                });
                true
            }
            (DataType::Float32, DataType::Float16) if f16c::available() => {
                debug_assert_eq!(src.as_ptr().align_offset(align_of::<f32>()), 0);
                debug_assert_eq!(dst.as_ptr().align_offset(align_of::<u16>()), 0);
                run_cast_chunks(src, dst, n, 4, 2, |s_bytes, d_bytes, count| {
                    let s = unsafe {
                        std::slice::from_raw_parts(s_bytes.as_ptr().cast::<f32>(), count)
                    };
                    unsafe { f16c::narrow_ptr(s, d_bytes.as_mut_ptr().cast::<u16>()) };
                });
                true
            }
            (DataType::BFloat16, DataType::Float32) if bf16x::available() => {
                run_cast_chunks(src, dst, n, 2, 4, |s_bytes, d_bytes, count| {
                    let s = unsafe {
                        std::slice::from_raw_parts(s_bytes.as_ptr().cast::<u16>(), count)
                    };
                    unsafe { bf16x::widen_quieting_ptr(s, d_bytes.as_mut_ptr().cast::<f32>()) };
                });
                true
            }
            (DataType::Float32, DataType::BFloat16) if bf16x::available() => {
                run_cast_chunks(src, dst, n, 4, 2, |s_bytes, d_bytes, count| {
                    let s = unsafe {
                        std::slice::from_raw_parts(s_bytes.as_ptr().cast::<f32>(), count)
                    };
                    unsafe { bf16x::narrow_ptr(s, d_bytes.as_mut_ptr().cast::<u16>()) };
                });
                true
            }
            (DataType::Float16, DataType::BFloat16) if f16c::available() && bf16x::available() => {
                run_cast_chunks(src, dst, n, 2, 2, |s_bytes, d_bytes, count| {
                    let s = unsafe {
                        std::slice::from_raw_parts(s_bytes.as_ptr().cast::<u16>(), count)
                    };
                    let d_ptr = d_bytes.as_mut_ptr().cast::<u16>();
                    let mut stage = [0.0f32; CAST_STAGE_CHUNK];
                    let mut off = 0;
                    while off < count {
                        let take = CAST_STAGE_CHUNK.min(count - off);
                        unsafe {
                            f16c::widen_ptr(&s[off..off + take], stage.as_mut_ptr());
                            bf16x::narrow_ptr(&stage[..take], d_ptr.add(off));
                        }
                        off += take;
                    }
                });
                true
            }
            (DataType::BFloat16, DataType::Float16) if f16c::available() && bf16x::available() => {
                run_cast_chunks(src, dst, n, 2, 2, |s_bytes, d_bytes, count| {
                    let s = unsafe {
                        std::slice::from_raw_parts(s_bytes.as_ptr().cast::<u16>(), count)
                    };
                    let d_ptr = d_bytes.as_mut_ptr().cast::<u16>();
                    let mut stage = [0.0f32; CAST_STAGE_CHUNK];
                    let mut off = 0;
                    while off < count {
                        let take = CAST_STAGE_CHUNK.min(count - off);
                        unsafe {
                            bf16x::widen_quieting_ptr(&s[off..off + take], stage.as_mut_ptr());
                            f16c::narrow_ptr(&stage[..take], d_ptr.add(off));
                        }
                        off += take;
                    }
                });
                true
            }
            _ => false,
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
    {
        use crate::dtype::{
            neon_bf16_to_f32_quieting_bulk_ptr, neon_f16_to_f32_bulk_ptr,
            neon_f32_to_bf16_bulk_ptr, neon_f32_to_f16_bulk_ptr,
        };
        // SAFETY: `src`/`dst` are validated disjoint contiguous views holding
        // `n` aligned elements; base ARMv8 NEON is always available on aarch64.
        match (from, to) {
            (DataType::Float16, DataType::Float32) => {
                debug_assert_eq!(src.as_ptr().align_offset(align_of::<u16>()), 0);
                debug_assert_eq!(dst.as_ptr().align_offset(align_of::<f32>()), 0);
                run_cast_chunks(src, dst, n, 2, 4, |s_bytes, d_bytes, count| {
                    let s = unsafe {
                        std::slice::from_raw_parts(s_bytes.as_ptr().cast::<u16>(), count)
                    };
                    unsafe { neon_f16_to_f32_bulk_ptr(s, d_bytes.as_mut_ptr().cast::<f32>()) };
                });
                true
            }
            (DataType::Float32, DataType::Float16) => {
                debug_assert_eq!(src.as_ptr().align_offset(align_of::<f32>()), 0);
                debug_assert_eq!(dst.as_ptr().align_offset(align_of::<u16>()), 0);
                run_cast_chunks(src, dst, n, 4, 2, |s_bytes, d_bytes, count| {
                    let s = unsafe {
                        std::slice::from_raw_parts(s_bytes.as_ptr().cast::<f32>(), count)
                    };
                    unsafe { neon_f32_to_f16_bulk_ptr(s, d_bytes.as_mut_ptr().cast::<u16>()) };
                });
                true
            }
            (DataType::BFloat16, DataType::Float32) => {
                debug_assert_eq!(src.as_ptr().align_offset(align_of::<u16>()), 0);
                debug_assert_eq!(dst.as_ptr().align_offset(align_of::<f32>()), 0);
                run_cast_chunks(src, dst, n, 2, 4, |s_bytes, d_bytes, count| {
                    let s = unsafe {
                        std::slice::from_raw_parts(s_bytes.as_ptr().cast::<u16>(), count)
                    };
                    unsafe {
                        neon_bf16_to_f32_quieting_bulk_ptr(s, d_bytes.as_mut_ptr().cast::<f32>())
                    };
                });
                true
            }
            (DataType::Float32, DataType::BFloat16) => {
                debug_assert_eq!(src.as_ptr().align_offset(align_of::<f32>()), 0);
                debug_assert_eq!(dst.as_ptr().align_offset(align_of::<u16>()), 0);
                run_cast_chunks(src, dst, n, 4, 2, |s_bytes, d_bytes, count| {
                    let s = unsafe {
                        std::slice::from_raw_parts(s_bytes.as_ptr().cast::<f32>(), count)
                    };
                    unsafe { neon_f32_to_bf16_bulk_ptr(s, d_bytes.as_mut_ptr().cast::<u16>()) };
                });
                true
            }
            (DataType::Float16, DataType::BFloat16) => {
                run_cast_chunks(src, dst, n, 2, 2, |s_bytes, d_bytes, count| {
                    let s = unsafe {
                        std::slice::from_raw_parts(s_bytes.as_ptr().cast::<u16>(), count)
                    };
                    let d_ptr = d_bytes.as_mut_ptr().cast::<u16>();
                    let mut stage = [0.0f32; CAST_STAGE_CHUNK];
                    let mut off = 0;
                    while off < count {
                        let take = CAST_STAGE_CHUNK.min(count - off);
                        unsafe {
                            neon_f16_to_f32_bulk_ptr(&s[off..off + take], stage.as_mut_ptr());
                            neon_f32_to_bf16_bulk_ptr(&stage[..take], d_ptr.add(off));
                        }
                        off += take;
                    }
                });
                true
            }
            (DataType::BFloat16, DataType::Float16) => {
                run_cast_chunks(src, dst, n, 2, 2, |s_bytes, d_bytes, count| {
                    let s = unsafe {
                        std::slice::from_raw_parts(s_bytes.as_ptr().cast::<u16>(), count)
                    };
                    let d_ptr = d_bytes.as_mut_ptr().cast::<u16>();
                    let mut stage = [0.0f32; CAST_STAGE_CHUNK];
                    let mut off = 0;
                    while off < count {
                        let take = CAST_STAGE_CHUNK.min(count - off);
                        unsafe {
                            neon_bf16_to_f32_quieting_bulk_ptr(
                                &s[off..off + take],
                                stage.as_mut_ptr(),
                            );
                            neon_f32_to_f16_bulk_ptr(&stage[..take], d_ptr.add(off));
                        }
                        off += take;
                    }
                });
                true
            }
            _ => false,
        }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_endian = "little"),
        all(target_arch = "aarch64", target_endian = "little", not(miri))
    )))]
    {
        let _ = (from, to, src, dst, n);
        false
    }
}

/// Read a (possibly strided) view into a dense row-major `Vec<Num>`.
fn read_src(view: &TensorView) -> Result<Vec<Num>> {
    view.validate()?;
    if !view.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Cast: input tensor is on non-host device {:?}; transfer it to CPU first",
                view.device
            ),
        });
    }
    let esize = elem_size(view.dtype)?;
    // Reject unsupported source dtypes (e.g. Complex64/Complex128, whose
    // 16-byte element would overflow the 8-byte stack staging buffer) before
    // any allocation or pointer copy.
    decode(view.dtype, &[0u8; 8])?;
    if esize > 8 {
        return Err(EpError::KernelFailed(format!(
            "Cast: source dtype {:?} ({esize} bytes) exceeds supported 8-byte scalar width",
            view.dtype
        )));
    }
    let (n, _) = checked_dense_byte_len(view.shape, esize)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let stage_bytes = n
        .checked_mul(std::mem::size_of::<Num>())
        .ok_or_else(|| EpError::KernelFailed("Cast: staging buffer size overflows usize".into()))?;
    if stage_bytes > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "Cast: staging buffer ({stage_bytes} bytes) exceeds allocation limit"
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| {
        EpError::KernelFailed(format!("Cast: failed to allocate {n} staging elements"))
    })?;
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
        DataType::Float32 => Num::F(f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as f64),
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
    use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut, ExecutionProvider};
    use nxrt_ir::{Attribute, NodeId, static_shape};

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
            let mut fused = vec![MaybeUninit::<u8>::uninit(); want.len()];
            if cast_contiguous_float(DataType::Float16, to, &src, &mut fused) {
                let init: Vec<u8> = fused.iter().map(|b| unsafe { b.assume_init() }).collect();
                assert_eq!(init, want, "fused float16 -> {to:?}");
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
            let mut fused = vec![MaybeUninit::<u8>::uninit(); want.len()];
            if cast_contiguous_float(DataType::BFloat16, to, &src, &mut fused) {
                let init: Vec<u8> = fused.iter().map(|b| unsafe { b.assume_init() }).collect();
                assert_eq!(init, want, "fused bfloat16 -> {to:?}");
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
            let mut fused = vec![MaybeUninit::<u8>::uninit(); want.len()];
            if cast_contiguous_float(DataType::Float32, to, &src, &mut fused) {
                let init: Vec<u8> = fused.iter().map(|b| unsafe { b.assume_init() }).collect();
                assert_eq!(init, want, "fused float32 -> {to:?}");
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
        use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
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
            let mut src: Vec<u8> = (0..257 * size).map(|i| (i * 37 + 11) as u8).collect();
            if from == DataType::Float32 {
                src[..4].copy_from_slice(&0x7f80_0001u32.to_le_bytes());
                src[256 * 4..].copy_from_slice(&0xff80_0001u32.to_le_bytes());
            }
            for to in floats {
                let expected = reference_bytes(from, to, &src);
                let mut source = vec![0xa5; src.len() + 2];
                source[1..1 + src.len()].copy_from_slice(&src);
                let mut actual = vec![0xa5u8; expected.len() + 2];
                // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, and
                // `cast_contiguous_float` initializes every byte it writes.
                let dst_uninit = unsafe {
                    std::slice::from_raw_parts_mut(
                        actual.as_mut_ptr().add(1).cast::<MaybeUninit<u8>>(),
                        expected.len(),
                    )
                };
                assert!(cast_contiguous_float(
                    from,
                    to,
                    &source[1..1 + src.len()],
                    dst_uninit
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
            let mut actual = vec![MaybeUninit::<u8>::uninit(); expected.len()];
            assert!(cast_contiguous_float(
                DataType::Float64,
                to,
                &src,
                &mut actual
            ));
            let init: Vec<u8> = actual.iter().map(|b| unsafe { b.assume_init() }).collect();
            assert_eq!(init, expected, "float64 -> {to:?}");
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

    #[test]
    fn cast_handles_uninitialized_output_neon_f16_parity_and_non_host_rejection() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::DeviceId;

        // Exhaustive f16 -> f32 natively (all 65,536 bit patterns, covering NEON fcvtl / AVX2 f16c);
        // targeted edge-case subset under Miri to stay fast while verifying uninit safety.
        let all_f16_bits: Vec<u16> = if cfg!(miri) {
            vec![
                0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0xfc00,
                0x7c01, 0x7e00, 0xfe01, 0xffff,
            ]
        } else {
            (0..=u16::MAX).collect()
        };
        let all_f16_bytes: Vec<u8> = all_f16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let shape_all = [all_f16_bits.len()];
        let f16_view = TensorView::new(
            DevicePtr(all_f16_bytes.as_ptr().cast()),
            DataType::Float16,
            &shape_all,
            &[1],
            DeviceId::cpu(),
        );
        let mut raw_f32 = vec![MaybeUninit::<f32>::uninit(); all_f16_bits.len()];
        let f32_out = TensorMut::new(
            DevicePtrMut(raw_f32.as_mut_ptr().cast()),
            DataType::Float32,
            &shape_all,
            &[1],
            DeviceId::cpu(),
        );
        CastKernel {
            to: Some(DataType::Float32),
            float6: false,
            attributes: CastAttributes::defaults(25),
        }
        .execute(&[f16_view], &mut [f32_out])
        .unwrap();
        for (i, &bits) in all_f16_bits.iter().enumerate() {
            let got = unsafe { raw_f32[i].assume_init() };
            let want = half::f16::from_bits(bits).to_f32();
            if cfg!(miri) && want.is_nan() {
                assert!(got.is_nan(), "f16->f32 NaN mismatch at 0x{bits:04x}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "f16->f32 bit mismatch at 0x{bits:04x}"
                );
            }
        }

        // f32 -> f16 and f32 -> i32 into uninitialized buffers.
        let src_f32 = Owned::f32(&[7], &[0.0, -0.0, 1.5, -3.25, 65504.0, f32::NAN, -7.75]);
        let mut raw_f16 = [MaybeUninit::<u16>::uninit(); 7];
        let f16_out = TensorMut::new(
            DevicePtrMut(raw_f16.as_mut_ptr().cast()),
            DataType::Float16,
            &[7],
            &[1],
            DeviceId::cpu(),
        );
        CastKernel {
            to: Some(DataType::Float16),
            float6: false,
            attributes: CastAttributes::defaults(25),
        }
        .execute(&[src_f32.view()], &mut [f16_out])
        .unwrap();
        for (i, &v) in [0.0f32, -0.0, 1.5, -3.25, 65504.0, f32::NAN, -7.75]
            .iter()
            .enumerate()
        {
            let got = unsafe { raw_f16[i].assume_init() };
            let want = half::f16::from_f32(v).to_bits();
            if v.is_nan() {
                assert!(half::f16::from_bits(got).is_nan());
            } else {
                assert_eq!(got, want, "f32->f16 mismatch at index {i}");
            }
        }

        let mut raw_i32 = [MaybeUninit::<i32>::uninit(); 7];
        let i32_out = TensorMut::new(
            DevicePtrMut(raw_i32.as_mut_ptr().cast()),
            DataType::Int32,
            &[7],
            &[1],
            DeviceId::cpu(),
        );
        CastKernel {
            to: Some(DataType::Int32),
            float6: false,
            attributes: CastAttributes::defaults(25),
        }
        .execute(&[src_f32.view()], &mut [i32_out])
        .unwrap();
        let got_i32: Vec<i32> = raw_i32.iter().map(|v| unsafe { v.assume_init() }).collect();
        assert_eq!(got_i32, vec![0, 0, 1, -3, 65504, 0, -7]);

        // Non-host tensors are rejected cleanly before dereference across contiguous and float6 paths.
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[4],
            &[1],
            DeviceId::cuda(0),
        );
        let mut cpu_out = Owned::zeros(DataType::Float16, &[4]);
        let err = CastKernel {
            to: Some(DataType::Float16),
            float6: false,
            attributes: CastAttributes::defaults(25),
        }
        .execute(&[gpu_in], &mut [cpu_out.view_mut()])
        .unwrap_err()
        .to_string();
        assert!(err.contains("non-host"), "{err}");

        let gpu_f6 = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float6E2M3,
            &[4],
            &[1],
            DeviceId::cuda(0),
        );
        let mut f32_cpu = Owned::zeros_f32(&[4]);
        let err = CastKernel {
            to: Some(DataType::Float32),
            float6: true,
            attributes: CastAttributes::defaults(28),
        }
        .execute(&[gpu_f6], &mut [f32_cpu.view_mut()])
        .unwrap_err()
        .to_string();
        assert!(err.contains("Host-accessible"), "{err}");

        // Complex128 source must be rejected before copying 16 bytes into the 8-byte staging buffer.
        let c128_bytes = [0u8; 16];
        let c128_in = TensorView::new(
            DevicePtr(c128_bytes.as_ptr().cast()),
            DataType::Complex128,
            &[1],
            &[1],
            DeviceId::cpu(),
        );
        let mut f32_1 = Owned::zeros_f32(&[1]);
        let err = CastKernel {
            to: Some(DataType::Float32),
            float6: false,
            attributes: CastAttributes::defaults(25),
        }
        .execute(&[c128_in], &mut [f32_1.view_mut()])
        .unwrap_err()
        .to_string();
        assert!(err.contains("Complex128"), "{err}");
    }

    #[test]
    #[cfg_attr(
        all(miri, target_arch = "aarch64"),
        ignore = "half::f16 uses arm64 FP16 inline assembly unsupported by Miri"
    )]
    fn cast_f16_bf16_exhaustive_and_parallel_chunks() {
        use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

        // Exhaustive 65,536-pattern bit parity for f16 <-> bf16 (plus >64K
        // non-aligned length `n = 65_543` exercising the parallel chunk path).
        let mut all_bits: Vec<u16> = if cfg!(miri) {
            vec![
                0x0000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0x7BFF, 0x7C00, 0x7C01, 0x7E00, 0x7FFF,
                0x8000, 0x8001, 0xBC00, 0xFBFF, 0xFC00, 0xFC01, 0xFE00, 0xFFFF,
            ]
        } else {
            (0u16..=u16::MAX).collect()
        };
        all_bits.extend_from_slice(&[0x0000, 0x8000, 0x3C00, 0x7E00, 0x7C01, 0xFC00, 0xFFFF]);
        let n = all_bits.len();
        let shape = [n];

        for (from, to) in [
            (DataType::Float16, DataType::BFloat16),
            (DataType::BFloat16, DataType::Float16),
        ] {
            let src_view = TensorView::new(
                DevicePtr(all_bits.as_ptr().cast()),
                from,
                &shape,
                &[1],
                DeviceId::cpu(),
            );
            let mut raw_out = vec![MaybeUninit::<u16>::uninit(); n];
            let out_view = TensorMut::new(
                DevicePtrMut(raw_out.as_mut_ptr().cast()),
                to,
                &shape,
                &[1],
                DeviceId::cpu(),
            );
            CastKernel {
                to: Some(to),
                float6: false,
                attributes: CastAttributes::defaults(25),
            }
            .execute(&[src_view], &mut [out_view])
            .unwrap();
            for (i, &bits) in all_bits.iter().enumerate() {
                let got = unsafe { raw_out[i].assume_init() };
                let want = match (from, to) {
                    (DataType::Float16, DataType::BFloat16) => {
                        half::bf16::from_f32(half::f16::from_bits(bits).to_f64() as f32).to_bits()
                    }
                    (DataType::BFloat16, DataType::Float16) => {
                        half::f16::from_f32(half::bf16::from_bits(bits).to_f64() as f32).to_bits()
                    }
                    _ => unreachable!(),
                };
                if cfg!(miri) && half::bf16::from_bits(want).is_nan() && to == DataType::BFloat16
                    || cfg!(miri) && half::f16::from_bits(want).is_nan() && to == DataType::Float16
                {
                    assert!(if to == DataType::BFloat16 {
                        half::bf16::from_bits(got).is_nan()
                    } else {
                        half::f16::from_bits(got).is_nan()
                    });
                } else {
                    assert_eq!(
                        got, want,
                        "Cast({from:?} -> {to:?}) bit mismatch at idx={i} src=0x{bits:04x}: got 0x{got:04x} != 0x{want:04x}"
                    );
                }
            }
        }
    }

    #[test]
    fn cast_same_dtype_integer_copy_and_bool_normalization_uninit() {
        use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

        let i32_src = Owned::i32(&[5], &[i32::MIN, -1, 0, 42, i32::MAX]);
        let mut raw_i32 = [MaybeUninit::<i32>::uninit(); 5];
        let i32_dst = TensorMut::new(
            DevicePtrMut(raw_i32.as_mut_ptr().cast()),
            DataType::Int32,
            &[5],
            &[1],
            DeviceId::cpu(),
        );
        CastKernel {
            to: Some(DataType::Int32),
            float6: false,
            attributes: CastAttributes::defaults(25),
        }
        .execute(&[i32_src.view()], &mut [i32_dst])
        .unwrap();
        let got_i32: Vec<i32> = raw_i32.iter().map(|v| unsafe { v.assume_init() }).collect();
        assert_eq!(got_i32, vec![i32::MIN, -1, 0, 42, i32::MAX]);

        let raw_bool = [0u8, 1u8, 2u8, 255u8];
        let bool_in = TensorView::new(
            DevicePtr(raw_bool.as_ptr().cast()),
            DataType::Bool,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        let mut bool_out = [MaybeUninit::<u8>::uninit(); 4];
        let bool_dst = TensorMut::new(
            DevicePtrMut(bool_out.as_mut_ptr().cast()),
            DataType::Bool,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        CastKernel {
            to: Some(DataType::Bool),
            float6: false,
            attributes: CastAttributes::defaults(25),
        }
        .execute(&[bool_in], &mut [bool_dst])
        .unwrap();
        let got_bool: Vec<u8> = bool_out
            .iter()
            .map(|b| unsafe { b.assume_init() })
            .collect();
        assert_eq!(got_bool, vec![0, 1, 1, 1]);

        // `to` attribute with high bits set must not silently truncate to Float32 (1)
        // at either claim discovery (`unsupported_reason`) or kernel creation (`create`).
        let mut bad_to = Node::new(nxrt_ir::NodeId(0), "Cast", vec![], vec![]);
        bad_to
            .attributes
            .insert("to".into(), nxrt_ir::Attribute::Int((1i64 << 32) | 1));
        let factory = CastFactory { opset: 25 };
        assert!(
            factory
                .unsupported_reason(&bad_to, 25, &[], &[DataType::Int32])
                .is_some()
        );
        assert!(factory.create(&bad_to, &[]).is_err());
    }
}
