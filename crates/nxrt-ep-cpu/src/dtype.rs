//! Reusable dtype-generic machinery for the arithmetic CPU kernels
//! (`docs/architecture/ORT2.md` §4.4; project preference "不同的dtype，是不是可以用 template").
//!
//! The Phase-1 kernels were originally f32-only, which turned every ONNX
//! `float16` / `bfloat16` / integer conformance case into a spurious failure —
//! the numeric op was correct, the kernel simply refused the element type. This
//! module supplies the *one* dtype-dispatch mechanism the arithmetic kernels
//! share so multi-dtype support is written once, not copy-pasted per dtype.
//!
//! ## The three moving parts
//!
//! * [`ComputeDomain`] — the numeric domain arithmetic is *evaluated* in. Low-
//!   and medium-precision floats (`f16`/`bf16`/`f32`) compute in `f32`; `f64`
//!   computes in `f64`; each integer width computes in itself (wrapping,
//!   C-style). This is where the actual `+`/`-`/`min`/NaN-propagation semantics
//!   live, once.
//! * [`NumericElem`] — a *storage* element type (what a tensor view addresses)
//!   plus how it widens to / narrows from its [`ComputeDomain`]. `f16`/`bf16`
//!   store as 2-byte LE and round-trip through `f32` for compute (standard),
//!   never reinterpreted as `f32` bits.
//! * [`FloatElem`] — the float-only subset used by unary transcendental kernels
//!   (`Sqrt`, `Tanh`, `Erf`, …) and by the MatMul/Gemm f32-accumulate path.
//!
//! ## The dispatch macros
//!
//! [`dispatch_arith`] and [`dispatch_float`] map a runtime [`DataType`] to a
//! monomorphized generic body over the matching Rust element type, and emit a
//! RULE #1 (`WHAT`/`WHY`/`HOW`) error for any dtype the op is not defined over —
//! we never fabricate support for a type ONNX does not define the op on.
//!
//! New kernels get multi-dtype for free: read with [`to_dense`], compute in the
//! element's [`NumericElem::Acc`], write with [`write_dense`], and wrap the body
//! in the appropriate `dispatch_*` macro.

use std::borrow::Cow;

pub(crate) use nxrt_ep_api::tensor::host::validate_host_output;
use nxrt_ep_api::{EpError, Result, TensorMut, TensorView};
use nxrt_ir::DataType;

use crate::strided::{elem_offset, next_index};

/// Read one rank-zero Host-accessible integer without materializing a Vec.
pub(crate) fn scalar_i64(op: &str, name: &str, input: &TensorView<'_>) -> Result<i64> {
    if input.is_absent() {
        return Err(EpError::KernelFailed(format!(
            "{op}: required `{name}` input is absent"
        )));
    }
    if !input.shape.is_empty() {
        return Err(EpError::KernelFailed(format!(
            "{op}: `{name}` must be a scalar, got shape {:?}",
            input.shape
        )));
    }
    input.validate().map_err(|error| EpError::KernelFailed(format!(
        "{op}: `{name}` scalar view is invalid: {error}; bind a valid rank-zero Host-accessible integer view"
    )))?;
    if !input.device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "{op}: `{name}` must be a Host scalar, got device {:?}; copy it to CPU before execution",
            input.device
        )));
    }
    // SAFETY: the owner supplies one readable Host element; validation checks
    // rank/offset and data_ptr applies that offset. Packed inputs may be unaligned.
    unsafe {
        match input.dtype {
            DataType::Int32 => Ok(input.data_ptr::<i32>().read_unaligned() as i64),
            DataType::Int64 => Ok(input.data_ptr::<i64>().read_unaligned()),
            dtype => Err(EpError::KernelFailed(format!(
                "{op}: `{name}` must be int32 or int64, got {dtype:?}"
            ))),
        }
    }
}

/// The numeric domain a kernel evaluates arithmetic in.
///
/// Kept separate from the storage element type so several storage widths can
/// share a single arithmetic implementation (all of `f16`/`bf16`/`f32` fold in
/// `f32`) and so the delicate semantics — NaN-propagating `min`/`max`, integer
/// wrapping, integer divide-by-zero → 0 — are written exactly once.
pub trait ComputeDomain: Copy + Default {
    fn c_add(self, o: Self) -> Self;
    fn c_sub(self, o: Self) -> Self;
    fn c_mul(self, o: Self) -> Self;
    fn c_div(self, o: Self) -> Self;
    fn c_pow(self, o: Self) -> Self;
    fn c_div_usize(self, divisor: usize) -> Self;
    /// ONNX/numpy `Min`: NaN-propagating for floats, `Ord::min` for integers.
    fn c_min(self, o: Self) -> Self;
    /// ONNX/numpy `Max`: NaN-propagating for floats, `Ord::max` for integers.
    fn c_max(self, o: Self) -> Self;
}

macro_rules! impl_float_compute {
    ($($t:ty),*) => {$(
        impl ComputeDomain for $t {
            #[inline] fn c_add(self, o: Self) -> Self { self + o }
            #[inline] fn c_sub(self, o: Self) -> Self { self - o }
            #[inline] fn c_mul(self, o: Self) -> Self { self * o }
            #[inline] fn c_div(self, o: Self) -> Self { self / o }
            #[inline] fn c_pow(self, o: Self) -> Self { self.powf(o) }
            #[inline] fn c_div_usize(self, divisor: usize) -> Self { self / divisor as $t }
            // Rust's `min`/`max` SUPPRESS NaN (return the non-NaN operand); ONNX
            // `Min`/`Max` PROPAGATE it (numpy semantics), so guard explicitly.
            #[inline] fn c_min(self, o: Self) -> Self {
                if self.is_nan() || o.is_nan() { <$t>::NAN } else { self.min(o) }
            }
            #[inline] fn c_max(self, o: Self) -> Self {
                if self.is_nan() || o.is_nan() { <$t>::NAN } else { self.max(o) }
            }
        }
    )*};
}
impl_float_compute!(f32, f64);

macro_rules! impl_int_compute {
    ($($t:ty),*) => {$(
        impl ComputeDomain for $t {
            // C-style wrapping arithmetic, matching ONNX Runtime's integer ops.
            #[inline] fn c_add(self, o: Self) -> Self { self.wrapping_add(o) }
            #[inline] fn c_sub(self, o: Self) -> Self { self.wrapping_sub(o) }
            #[inline] fn c_mul(self, o: Self) -> Self { self.wrapping_mul(o) }
            // Integer divide-by-zero is UB in ONNX; return 0 (numpy's result)
            // rather than panicking. `wrapping_div` also absorbs INT_MIN / -1.
            #[inline] fn c_div(self, o: Self) -> Self {
                if o == 0 { 0 } else { self.wrapping_div(o) }
            }
            // Integer Pow via f64 (exact for the magnitudes ONNX exercises);
            // negative exponents (fractional result) truncate toward zero.
            #[inline] fn c_pow(self, o: Self) -> Self { (self as f64).powf(o as f64) as $t }
            #[inline] fn c_div_usize(self, divisor: usize) -> Self {
                ((self as i128) / divisor as i128) as $t
            }
            #[inline] fn c_min(self, o: Self) -> Self { core::cmp::min(self, o) }
            #[inline] fn c_max(self, o: Self) -> Self { core::cmp::max(self, o) }
        }
    )*};
}
impl_int_compute!(i8, i16, i32, i64, u8, u16, u32, u64);

/// A tensor *storage* element type plus its widen/narrow to a [`ComputeDomain`].
///
/// # Safety-adjacent contract
/// [`DTYPE`](Self::DTYPE) MUST equal the [`DataType`] whose in-memory layout is
/// exactly `Self` (same `size_of`, native-endian bit pattern). The dispatch
/// macros bind the generic type to the matched dtype, upholding this so
/// [`to_dense`]/[`write_dense`] read/write the correct number of bytes.
pub trait NumericElem: Copy {
    /// The tensor dtype whose storage layout is exactly `Self`.
    const DTYPE: DataType;
    /// The domain this element's arithmetic is evaluated in.
    type Acc: ComputeDomain;
    fn to_acc(self) -> Self::Acc;
    fn from_acc(a: Self::Acc) -> Self;
    fn from_f32_scalar(f: f32) -> Self;
}

/// The float-only subset (widens to / narrows from `f32`), used by unary
/// transcendental kernels and the MatMul/Gemm f32-accumulate path.
pub trait FloatElem: Copy {
    const DTYPE: DataType;
    fn to_f32(self) -> f32;
    fn from_f32(f: f32) -> Self;
}

// --- f32 -------------------------------------------------------------------
impl NumericElem for f32 {
    const DTYPE: DataType = DataType::Float32;
    type Acc = f32;
    #[inline]
    fn to_acc(self) -> f32 {
        self
    }
    #[inline]
    fn from_acc(a: f32) -> Self {
        a
    }
    #[inline]
    fn from_f32_scalar(f: f32) -> Self {
        f
    }
}
impl FloatElem for f32 {
    const DTYPE: DataType = DataType::Float32;
    #[inline]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline]
    fn from_f32(f: f32) -> Self {
        f
    }
}

// --- f64 -------------------------------------------------------------------
impl NumericElem for f64 {
    const DTYPE: DataType = DataType::Float64;
    type Acc = f64;
    #[inline]
    fn to_acc(self) -> f64 {
        self
    }
    #[inline]
    fn from_acc(a: f64) -> Self {
        a
    }
    #[inline]
    fn from_f32_scalar(f: f32) -> Self {
        f as f64
    }
}
impl FloatElem for f64 {
    const DTYPE: DataType = DataType::Float64;
    #[inline]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline]
    fn from_f32(f: f32) -> Self {
        f as f64
    }
}

// --- f16 / bf16 (2-byte LE storage; compute in f32) ------------------------
impl NumericElem for half::f16 {
    const DTYPE: DataType = DataType::Float16;
    type Acc = f32;
    #[inline]
    fn to_acc(self) -> f32 {
        self.to_f32()
    }
    #[inline]
    fn from_acc(a: f32) -> Self {
        half::f16::from_f32(a)
    }
    #[inline]
    fn from_f32_scalar(f: f32) -> Self {
        half::f16::from_f32(f)
    }
}
impl FloatElem for half::f16 {
    const DTYPE: DataType = DataType::Float16;
    #[inline]
    fn to_f32(self) -> f32 {
        half::f16::to_f32(self)
    }
    #[inline]
    fn from_f32(f: f32) -> Self {
        half::f16::from_f32(f)
    }
}
impl NumericElem for half::bf16 {
    const DTYPE: DataType = DataType::BFloat16;
    type Acc = f32;
    #[inline]
    fn to_acc(self) -> f32 {
        self.to_f32()
    }
    #[inline]
    fn from_acc(a: f32) -> Self {
        half::bf16::from_f32(a)
    }
    #[inline]
    fn from_f32_scalar(f: f32) -> Self {
        half::bf16::from_f32(f)
    }
}
impl FloatElem for half::bf16 {
    const DTYPE: DataType = DataType::BFloat16;
    #[inline]
    fn to_f32(self) -> f32 {
        half::bf16::to_f32(self)
    }
    #[inline]
    fn from_f32(f: f32) -> Self {
        half::bf16::from_f32(f)
    }
}

// --- integers (compute in themselves) --------------------------------------
macro_rules! impl_int_elem {
    ($($t:ty => $dt:expr),* $(,)?) => {$(
        impl NumericElem for $t {
            const DTYPE: DataType = $dt;
            type Acc = $t;
            #[inline] fn to_acc(self) -> $t { self }
            #[inline] fn from_acc(a: $t) -> Self { a }
            #[inline] fn from_f32_scalar(f: f32) -> Self { f as $t }
        }
    )*};
}
impl_int_elem!(
    i8 => DataType::Int8,
    i16 => DataType::Int16,
    i32 => DataType::Int32,
    i64 => DataType::Int64,
    u8 => DataType::Uint8,
    u16 => DataType::Uint16,
    u32 => DataType::Uint32,
    u64 => DataType::Uint64,
);

/// Materialize a strided view of element type `T` into a dense, row-major
/// `Vec<T>`, applying the view's strides and byte offset.
///
/// `T::DTYPE` must match `view.dtype` (the dispatch macros guarantee this); the
/// debug assertion catches a mis-wired call site before it can read the wrong
/// element width.
pub fn to_dense<T: NumericElem>(view: &TensorView) -> Result<Vec<T>> {
    read_strided::<T>(view, T::DTYPE)
}

/// [`to_dense`] for the float-only [`FloatElem`] subset.
pub fn to_dense_float<T: FloatElem>(view: &TensorView) -> Result<Vec<T>> {
    read_strided::<T>(view, T::DTYPE)
}

/// Materialize a `Bool` view into a dense `Vec<u8>` of `0`/`1` bytes, applying
/// strides. `Bool` is stored one byte per element and is outside the numeric
/// [`NumericElem`] dispatch, so ops that accept a boolean mask (e.g. `NonZero`)
/// read it through this helper.
pub fn to_dense_bool(view: &TensorView) -> Result<Vec<u8>> {
    read_strided::<u8>(view, DataType::Bool)
}

/// Boolean storage is byte-addressed. Keep noncanonical true values as bytes.
pub(crate) fn borrow_dense_bool<'a>(op: &str, view: &'a TensorView<'_>) -> Result<Cow<'a, [u8]>> {
    let read = StorageRead::<u8>::new(op, view, DataType::Bool)?;
    if read.count == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    if !view.is_contiguous() {
        return to_dense_bool(view).map(Cow::Owned);
    }
    let ptr = view.data_ptr::<u8>();
    if (ptr as usize).checked_add(read.count).is_none() {
        return Err(EpError::KernelFailed(format!(
            "{op}: boolean storage address wraps for shape {:?}; bind a valid host buffer",
            view.shape
        )));
    }
    // SAFETY: StorageRead validated host storage, byte dtype and addressable
    // length. The contiguous bytes are live for the input view's borrow.
    Ok(Cow::Borrowed(unsafe {
        std::slice::from_raw_parts(ptr, read.count)
    }))
}

/// Copy storage elements into an already admitted dense destination without
/// widening, narrowing or allocating a tensor payload. The owning EP proves
/// backing bounds and that the destination is disjoint from the source view.
pub(crate) fn to_dense_into<T: NumericElem>(
    op: &str,
    view: &TensorView,
    out: &mut [T],
) -> Result<()> {
    let read = StorageRead::<T>::new(op, view, T::DTYPE)?;
    if out.len() != read.count {
        return Err(EpError::KernelFailed(format!(
            "{op}: storage destination has {} elements, expected {} for {:?} shape {:?}; bind the complete dense destination before copying",
            out.len(),
            read.count,
            view.dtype,
            view.shape
        )));
    }
    read.visit(|index, value| out[index] = value);
    Ok(())
}

/// Visit typed storage without a payload copy. The owning EP proves complete
/// backing bounds/address span and keeps the source disjoint from the sink.
pub(crate) fn try_visit_storage<T: NumericElem>(
    op: &str,
    view: &TensorView,
    consume: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    StorageRead::<T>::new(op, view, T::DTYPE)?.try_visit(consume)
}

/// Validated storage-read geometry, shared by allocating and admitted copies.
struct StorageRead<'view, 'storage, T> {
    view: &'view TensorView<'storage>,
    count: usize,
    element: std::marker::PhantomData<T>,
}
impl<'view, 'storage, T: Copy> StorageRead<'view, 'storage, T> {
    fn new(op: &str, view: &'view TensorView<'storage>, want: DataType) -> Result<Self> {
        view.validate().map_err(|error| {
            EpError::KernelFailed(format!(
                "{op}: invalid source view: {error}; bind valid Host-accessible storage"
            ))
        })?;
        debug_assert_eq!(std::mem::size_of::<T>(), want.byte_size());
        if view.dtype != want {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "{op}: expected {want:?} view, got {:?}; select the matching storage element type",
                    view.dtype
                ),
            });
        }
        if !view.device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "{op}: source {:?} on {:?} is not Host-accessible; explicitly transfer it before CPU storage reads",
                view.dtype, view.device
            )));
        }
        let count = view
            .shape
            .iter()
            .rev()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "{op}: source shape {:?} overflows dense indexing; reduce dimensions",
                    view.shape
                ))
            })?;
        std::alloc::Layout::array::<T>(count).map_err(|_| {
            EpError::KernelFailed(format!(
                "{op}: source shape {:?} exceeds addressable storage capacity; reduce dimensions",
                view.shape
            ))
        })?;
        Ok(Self {
            view,
            count,
            element: std::marker::PhantomData,
        })
    }
    #[inline]
    fn visit(self, mut consume: impl FnMut(usize, T)) {
        match self.try_visit::<std::convert::Infallible>(|i, v| {
            consume(i, v);
            Ok(())
        }) {
            Ok(()) => (),
            Err(never) => match never {},
        }
    }
    #[inline]
    fn try_visit<E>(
        self,
        mut consume: impl FnMut(usize, T) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        if self.count == 0 {
            return Ok(());
        }
        let origin = self.view.data_ptr::<T>();
        if self.view.is_contiguous() {
            for index in 0..self.count {
                // SAFETY: validated Host view and matching element type. The
                // owning EP supplies backing bounds; byte origins may be unaligned.
                consume(index, unsafe { origin.add(index).read_unaligned() })?;
            }
        } else {
            let mut coordinates = smallvec::SmallVec::<[usize; 8]>::new();
            coordinates.resize(self.view.shape.len(), 0);
            for index in 0..self.count {
                let offset = elem_offset(self.view.strides, &coordinates);
                // SAFETY: each coordinate lies inside the validated logical
                // shape. Backing bounds, including negative strides, are owned
                // by the EP. Copy raw T bits; no arithmetic conversion occurs.
                consume(index, unsafe { origin.offset(offset).read_unaligned() })?;
                next_index(self.view.shape, &mut coordinates);
            }
        }
        Ok(())
    }
}
fn read_strided<T: Copy>(view: &TensorView, want: DataType) -> Result<Vec<T>> {
    let read = StorageRead::<T>::new("CPU storage read", view, want)?;
    let mut out = Vec::with_capacity(read.count);
    read.visit(|_, value| out.push(value));
    Ok(out)
}

/// Write a dense, row-major `&[T]` into `out`, applying the output view's
/// strides and byte offset. `data.len()` must equal the output element count
/// and `out.dtype` must equal `T::DTYPE`.
pub fn write_dense<T: NumericElem>(out: &mut TensorMut, data: &[T]) -> Result<()> {
    write_strided::<T>(out, data, T::DTYPE)
}

/// [`write_dense`] for the float-only [`FloatElem`] subset.
pub fn write_dense_float<T: FloatElem>(out: &mut TensorMut, data: &[T]) -> Result<()> {
    write_strided::<T>(out, data, T::DTYPE)
}

fn write_strided<T: Copy>(out: &mut TensorMut, data: &[T], want: DataType) -> Result<()> {
    write_strided_with(out, data.len(), want, |index| data[index])
}

// Sources are disjoint from output, as required by the typed write and narrowing
// contracts. Produce one storage value at a time instead of materializing a
// converted tensor. Validation completes before the first conversion or write.
fn write_strided_with<T: Copy>(
    out: &mut TensorMut,
    produced: usize,
    want: DataType,
    value: impl Fn(usize) -> T,
) -> Result<()> {
    validate_host_output("CPU output", out)?;
    if out.dtype != want {
        return Err(EpError::InvalidTensorView {
            reason: format!("expected {want:?} output, got {:?}", out.dtype),
        });
    }
    let n = if out.shape.contains(&0) {
        0
    } else {
        out.numel()
    };
    if produced != n {
        return Err(EpError::KernelFailed(format!(
            "CPU output: {want:?} shape {:?} requires {n} elements, but producer supplied {produced}; provide one value per logical output element",
            out.shape
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let origin = out.data_ptr_mut::<T>();
    let strides = out.strides;
    let shape = out.shape;
    let mut idx = vec![0usize; shape.len()];
    let mut i = 0usize;
    loop {
        let off = elem_offset(strides, &idx);
        // SAFETY: `origin` is the element origin of a validated output view; `off`
        // is an in-shape offset within the extent the view describes (bounds-
        // checked by the EP per invariant #1). The row-major walk visits every
        // logical index exactly once, so each address is written once.
        // `write_unaligned` because `data_ptr_mut` is a cast from a byte pointer
        // plus an arbitrary `byte_offset`, so `T`'s alignment is not guaranteed.
        unsafe {
            origin.offset(off).write_unaligned(value(i));
        }
        i += 1;
        if !next_index(shape, &mut idx) {
            break;
        }
    }
    Ok(())
}

/// RULE #1 error for a dtype an op is not defined over: WHAT is unsupported,
/// WHY, and HOW to proceed.
pub fn unsupported_dtype(op: &str, dtype: DataType) -> EpError {
    EpError::KernelFailed(format!(
        "{op}: unsupported element type {dtype:?} (WHAT: this CPU kernel was asked \
         to run {op} on a {dtype:?} tensor). WHY: ONNX does not define {op} for \
         {dtype:?}, or arithmetic on it is not implemented by this execution \
         provider. HOW: insert a `Cast` to a supported numeric dtype (e.g. \
         Float32) before {op}, or run the op on an EP that implements {dtype:?}."
    ))
}

/// Map a runtime [`DataType`] to a monomorphized body over the matching Rust
/// element type, across the full ONNX numeric set (floats + signed/unsigned
/// integers). Binds `$T` via a local `type` alias; unsupported dtypes yield a
/// RULE #1 error. The body must evaluate to `Result<()>`.
///
/// ```ignore
/// dispatch_arith!(inputs[0].dtype, "Add", T => run::<T>(inputs, outputs))
/// ```
#[macro_export]
macro_rules! dispatch_arith {
    ($dtype:expr, $op:expr, $T:ident => $body:expr) => {{
        match $dtype {
            ::nxrt_ir::DataType::Float32 => {
                type $T = f32;
                $body
            }
            ::nxrt_ir::DataType::Float16 => {
                type $T = half::f16;
                $body
            }
            ::nxrt_ir::DataType::BFloat16 => {
                type $T = half::bf16;
                $body
            }
            ::nxrt_ir::DataType::Float64 => {
                type $T = f64;
                $body
            }
            ::nxrt_ir::DataType::Int8 => {
                type $T = i8;
                $body
            }
            ::nxrt_ir::DataType::Int16 => {
                type $T = i16;
                $body
            }
            ::nxrt_ir::DataType::Int32 => {
                type $T = i32;
                $body
            }
            ::nxrt_ir::DataType::Int64 => {
                type $T = i64;
                $body
            }
            ::nxrt_ir::DataType::Uint8 => {
                type $T = u8;
                $body
            }
            ::nxrt_ir::DataType::Uint16 => {
                type $T = u16;
                $body
            }
            ::nxrt_ir::DataType::Uint32 => {
                type $T = u32;
                $body
            }
            ::nxrt_ir::DataType::Uint64 => {
                type $T = u64;
                $body
            }
            other => Err($crate::dtype::unsupported_dtype($op, other)),
        }
    }};
}

/// Like [`dispatch_arith`] but restricted to the floating-point dtypes ONNX
/// defines transcendental / accumulate ops over (`f32`, `f16`, `bf16`, `f64`).
#[macro_export]
macro_rules! dispatch_float {
    ($dtype:expr, $op:expr, $T:ident => $body:expr) => {{
        match $dtype {
            ::nxrt_ir::DataType::Float32 => {
                type $T = f32;
                $body
            }
            ::nxrt_ir::DataType::Float16 => {
                type $T = half::f16;
                $body
            }
            ::nxrt_ir::DataType::BFloat16 => {
                type $T = half::bf16;
                $body
            }
            ::nxrt_ir::DataType::Float64 => {
                type $T = f64;
                $body
            }
            other => Err($crate::dtype::unsupported_dtype($op, other)),
        }
    }};
}

/// F16C-accelerated bulk `f16`⇆`f32` conversion for **contiguous** tensors.
///
/// The KV-cache widen (`f16`→`f32`) and narrow (`f32`→`f16`) in the decode hot
/// path (GroupQueryAttention, per token, over the whole growing cache) is the
/// single largest cost in native f16 decode — profiling attributes ~92% of GQA
/// wall time to these two scalar conversions. The `F16C` instruction set
/// converts 8 lanes per instruction, so the contiguous case is offloaded to it
/// when the running CPU advertises `f16c` + `avx2`.
///
/// ### Numerical equivalence (RULES.md §4 / cross-EP parity)
/// * `f16`→`f32` is *exact* for every `f16` value, so `_mm256_cvtph_ps` and
///   [`half::f16::to_f32`] are bit-identical.
/// * `f32`→`f16` uses IEEE-754 round-to-nearest-even. `_mm256_cvtps_ph` with
///   `_MM_FROUND_TO_NEAREST_INT` and [`half::f16::from_f32`] both round to
///   nearest-even, so results are bit-identical (verified in `tests`).
///
/// Non-contiguous or non-x86 callers fall back to the scalar `half` path.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod f16c {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[inline]
    pub fn available() -> bool {
        std::arch::is_x86_feature_detected!("f16c") && std::arch::is_x86_feature_detected!("avx2")
    }

    /// Widen `src.len()` contiguous `f16` bit patterns into `dst` as `f32`,
    /// writing through a raw pointer so uninitialized output buffers remain sound.
    ///
    /// # Safety
    /// The running CPU must support `f16c` + `avx2` (see [`available`]);
    /// `dst` must point to at least `src.len()` writable, 4-byte aligned `f32`
    /// slots (which need not be initialized) disjoint from `src`.
    #[target_feature(enable = "f16c,avx2")]
    pub unsafe fn widen_ptr(src: &[u16], dst: *mut f32) {
        let n = src.len();
        let sp = src.as_ptr();
        unsafe {
            let mut i = 0;
            while i + 8 <= n {
                let h = _mm_loadu_si128(sp.add(i) as *const __m128i);
                _mm256_storeu_ps(dst.add(i), _mm256_cvtph_ps(h));
                i += 8;
            }
            // Scalar tail via the same round-trip the SIMD lanes use.
            while i < n {
                dst.add(i).write(half::f16::from_bits(*sp.add(i)).to_f32());
                i += 1;
            }
        }
    }

    /// Widen `src.len()` contiguous `f16` bit patterns into `dst` as `f32`.
    ///
    /// # Safety
    /// The running CPU must support `f16c` + `avx2` (see [`available`]);
    /// `src.len() == dst.len()`.
    #[target_feature(enable = "f16c,avx2")]
    pub unsafe fn widen(src: &[u16], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());
        // SAFETY: `dst` is a valid aligned slice of `src.len()` writable `f32`s disjoint from `src`.
        unsafe { widen_ptr(src, dst.as_mut_ptr()) };
    }

    /// Narrow `src.len()` contiguous `f32` values into `dst` as `f16` bit
    /// patterns, rounding to nearest-even.
    ///
    /// # Safety
    /// The running CPU must support `f16c` + `avx2` (see [`available`]);
    /// `dst` must point to at least `src.len()` writable, 2-byte aligned `u16`
    /// slots (which need not be initialized) disjoint from `src`.
    #[target_feature(enable = "f16c,avx2")]
    pub unsafe fn narrow_ptr(src: &[f32], dst: *mut u16) {
        let n = src.len();
        let sp = src.as_ptr();
        unsafe {
            let mut i = 0;
            while i + 8 <= n {
                let v = _mm256_loadu_ps(sp.add(i));
                let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
                _mm_storeu_si128(dst.add(i) as *mut __m128i, h);
                i += 8;
            }
            while i < n {
                dst.add(i).write(half::f16::from_f32(*sp.add(i)).to_bits());
                i += 1;
            }
        }
    }
}

/// AVX2 bulk `bf16` ⇄ `f32` conversion.
///
/// BF16 is literally the top 16 bits of an IEEE `f32`, so neither direction
/// needs a floating-point conversion instruction — both are integer shifts —
/// and neither needs `f16c` or any AVX-512 extension. Plain AVX2 suffices, which
/// is why this exists as its own module rather than riding along with [`f16c`].
///
/// The scalar fallbacks below are the `half` crate calls, and the vector paths
/// are asserted bit-identical to them over exhaustive and randomised sweeps —
/// bf16 is used for weights and activations that also flow through the CUDA EP,
/// so a rounding difference here would be a cross-EP divergence, not just a
/// tolerance question.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod bf16x {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[inline]
    pub fn available() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
    }

    /// Widen `src.len()` contiguous `bf16` bit patterns into `dst` as `f32` by
    /// raw shift: `f32::from_bits((b as u32) << 16)`.
    ///
    /// Bit-exact for every input, and it leaves a signalling NaN signalling.
    /// That is *not* what `half::bf16::to_f32` does — see [`widen_quieting`].
    ///
    /// # Safety
    /// The running CPU must support `avx2` (see [`available`]);
    /// `src.len() == dst.len()`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn widen(src: &[u16], dst: &mut [f32]) {
        debug_assert_eq!(src.len(), dst.len());
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        unsafe {
            let mut i = 0;
            while i + 8 <= n {
                let h = _mm_loadu_si128(sp.add(i) as *const __m128i);
                let w = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h));
                _mm256_storeu_ps(dp.add(i), _mm256_castsi256_ps(w));
                i += 8;
            }
            while i < n {
                *dp.add(i) = f32::from_bits((*sp.add(i) as u32) << 16);
                i += 1;
            }
        }
    }

    /// Widen `bf16` bit patterns into `f32` exactly as `half::bf16::to_f32`
    /// does, which sets the quiet bit on NaN inputs: `(b | 0x40) << 16` when
    /// `b & 0x7FFF > 0x7F80`, and a plain shift otherwise.
    ///
    /// The two spellings differ on exactly one class of input — signalling NaN,
    /// where the raw shift produces an sNaN and `half` produces a qNaN — and the
    /// repository already contains both. `widen_bf16_slice_into` is documented
    /// as the raw shift and has a caller relying on it; `to_dense_f32_widen`
    /// Widen `src.len()` contiguous `bf16` bit patterns into `dst` as `f32`
    /// while quieting signalling NaNs, writing through a raw pointer so
    /// uninitialized output buffers remain sound.
    ///
    /// # Safety
    /// The running CPU must support `avx2` (see [`available`]);
    /// `dst` must point to at least `src.len()` writable, 4-byte aligned `f32`
    /// slots (which need not be initialized) disjoint from `src`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn widen_quieting_ptr(src: &[u16], dst: *mut f32) {
        let n = src.len();
        let sp = src.as_ptr();
        unsafe {
            let exp_mask = _mm256_set1_epi32(0x7FFF);
            let inf = _mm256_set1_epi32(0x7F80);
            let quiet = _mm256_set1_epi32(0x0040);
            let mut i = 0;
            while i + 8 <= n {
                let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i) as *const __m128i));
                // Zero-extended, so every lane is a small non-negative integer
                // and the signed compare is the unsigned one.
                let is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(v, exp_mask), inf);
                let q = _mm256_blendv_epi8(v, _mm256_or_si256(v, quiet), is_nan);
                _mm256_storeu_ps(dst.add(i), _mm256_castsi256_ps(_mm256_slli_epi32::<16>(q)));
                i += 8;
            }
            while i < n {
                dst.add(i).write(half::bf16::from_bits(*sp.add(i)).to_f32());
                i += 1;
            }
        }
    }

    /// reached `half::bf16::to_f32` through `dispatch_float!`. A bulk path that
    /// replaces the latter has to quiet, or it would silently change what every
    /// bf16 kernel sees for sNaN inputs.
    ///
    /// # Safety
    /// The running CPU must support `avx2` (see [`available`]);
    /// `src.len() == dst.len()`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn widen_quieting(src: &[u16], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());
        // SAFETY: `dst` is a valid aligned slice of `src.len()` writable `f32`s disjoint from `src`.
        unsafe { widen_quieting_ptr(src, dst.as_mut_ptr()) };
    }

    /// Round 8 `f32` lanes to `bf16`, leaving each result in the low 16 bits of
    /// its 32-bit lane.
    ///
    /// Reproduces `half::bf16::from_f32` exactly. That function rounds up when
    /// `(x & 0x8000) != 0 && (x & 0x1_7FFF) != 0` — round-to-nearest-even — which
    /// is the same predicate as adding `0x7FFF + lsb` and truncating, where
    /// `lsb` is bit 16 of the input: a carry into bit 16 happens precisely when
    /// `(x & 0xFFFF) + lsb >= 0x8001`. NaN takes the separate `(x >> 16) | 0x40`
    /// path, which quiets the result while keeping the payload's high bits.
    ///
    /// # Safety
    /// The running CPU must support `avx2`.
    #[target_feature(enable = "avx2")]
    unsafe fn round_to_bf16_lanes(v: __m256) -> __m256i {
        let bits = _mm256_castps_si256(v);
        let shifted = _mm256_srli_epi32::<16>(bits);
        let lsb = _mm256_and_si256(shifted, _mm256_set1_epi32(1));
        let bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
        let rounded = _mm256_srli_epi32::<16>(_mm256_add_epi32(bits, bias));
        let quiet_nan = _mm256_or_si256(shifted, _mm256_set1_epi32(0x0040));
        // `_CMP_UNORD_Q` is true exactly on NaN inputs.
        let is_nan = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
        _mm256_blendv_epi8(rounded, quiet_nan, is_nan)
    }

    /// Narrow `src.len()` contiguous `f32` values into `dst` as `bf16` bit
    /// patterns, rounding to nearest-even.
    ///
    /// # Safety
    /// The running CPU must support `avx2` (see [`available`]);
    /// `dst` must point to at least `src.len()` writable, 2-byte aligned `u16`
    /// slots (which need not be initialized) disjoint from `src`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn narrow_ptr(src: &[f32], dst: *mut u16) {
        let n = src.len();
        let sp = src.as_ptr();
        unsafe {
            let mut i = 0;
            while i + 16 <= n {
                let a = round_to_bf16_lanes(_mm256_loadu_ps(sp.add(i)));
                let b = round_to_bf16_lanes(_mm256_loadu_ps(sp.add(i + 8)));
                // Every lane already holds a value in `0..=0xFFFF`, so the
                // unsigned saturation in `packus` never actually saturates.
                // `packus` works per 128-bit half, so undo its interleave.
                let packed = _mm256_packus_epi32(a, b);
                let ordered = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
                _mm256_storeu_si256(dst.add(i) as *mut __m256i, ordered);
                i += 16;
            }
            while i < n {
                dst.add(i).write(half::bf16::from_f32(*sp.add(i)).to_bits());
                i += 1;
            }
        }
    }
}

/// Widen a contiguous `f16` slice (as raw `u16` bit patterns) into an equal-length
/// `f32` slice, using the [`f16c`] hardware path when available and falling back
/// to the scalar [`half`] conversion otherwise. `src.len()` must equal `dst.len()`.
///
/// Exposed so hot-path kernels (e.g. GroupQueryAttention building its `present`
/// KV cache) can widen a past-cache head-run *directly into* their destination
/// buffer, skipping a separate owned widen followed by an `f32`→`f32` copy.
pub fn widen_f16_slice_into(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if f16c::available() {
        // SAFETY: `f16c::available()` confirmed `f16c` + `avx2`; lengths match.
        unsafe { f16c::widen(src, dst) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    neon_f16_to_f32_bulk(src, dst);
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    for (d, &s) in dst.iter_mut().zip(src) {
        #[cfg(miri)]
        {
            *d = half::f16::from_bits(s).to_f32_const();
        }
        #[cfg(not(miri))]
        {
            *d = half::f16::from_bits(s).to_f32();
        }
    }
}

/// Widen contiguous `bf16` bit patterns into `f32`.
///
/// BF16 is the high 16 bits of IEEE f32, so widening is an exact shift with no
/// floating-point conversion or rounding.
pub fn widen_bf16_slice_into(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if bf16x::available() {
        // SAFETY: `bf16x::available()` confirmed `avx2`; lengths match.
        unsafe { bf16x::widen(src, dst) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    neon_bf16_to_f32_bulk(src, dst);
    #[cfg(not(target_arch = "aarch64"))]
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = f32::from_bits((s as u32) << 16);
    }
}

/// Widen contiguous `bf16` bit patterns into `f32` exactly as
/// `half::bf16::to_f32` does, quieting signalling NaN.
///
/// The quieting counterpart to [`widen_bf16_slice_into`]. Use this one when
/// replacing a widen that previously reached `half::bf16::to_f32` — typically
/// via [`to_dense_f32_widen`] — because the raw shift and `half` disagree on
/// the 126 signalling-NaN patterns, and swapping in the raw shift would
/// silently change the bits every downstream kernel sees. Use the raw
/// [`widen_bf16_slice_into`] only where no such contract exists.
pub fn widen_bf16_slice_quieting_into(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if bf16x::available() {
        // SAFETY: `bf16x::available()` confirmed `avx2`; lengths match.
        unsafe { bf16x::widen_quieting(src, dst) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    neon_bf16_to_f32_quieting_bulk(src, dst);
    #[cfg(not(target_arch = "aarch64"))]
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = half::bf16::from_bits(s).to_f32();
    }
}

/// Narrow contiguous `f32` values into `f16` bit patterns.
///
/// Counterpart to [`widen_f16_slice_into`]: F16C `vcvtps2ph` on x86 with F16C +
/// AVX2, NEON `fcvtn` on aarch64, scalar [`half`] otherwise. All three round to
/// Narrow contiguous `f32` values into raw `f16` output pointer `dst`,
/// rounding to nearest-even and writing through raw pointers so uninitialized
/// output buffers remain sound.
///
/// # Safety
/// `dst` must point to at least `src.len()` writable, 2-byte aligned `u16`
/// slots (which need not be initialized) disjoint from `src`.
pub(crate) unsafe fn narrow_f16_slice_into_ptr(src: &[f32], dst: *mut u16) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if f16c::available() {
        // SAFETY: `f16c::available()` confirmed `f16c` + `avx2`; caller guarantees `dst`.
        unsafe { f16c::narrow_ptr(src, dst) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: ARMv8 base FP `fcvtn` is always available on aarch64; caller guarantees `dst`.
    unsafe {
        neon_f32_to_f16_bulk_ptr(src, dst);
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    for (i, &s) in src.iter().enumerate() {
        #[cfg(miri)]
        let bits = half::f16::from_f32_const(s).to_bits();
        #[cfg(not(miri))]
        let bits = half::f16::from_f32(s).to_bits();
        // SAFETY: caller guarantees `dst` has `src.len()` writable aligned `u16` slots.
        unsafe { dst.add(i).write(bits) };
    }
}

/// Narrow contiguous `f32` values into `f16` bit patterns, rounding to
/// nearest-even and bit-identical to `half::f16::from_f32`, so a cache
/// written through this helper matches one written through the generic
/// `write_dense_f32_narrow` output path element for element.
///
/// Exposed so the GroupQueryAttention append path can write *only the new
/// token's rows* into an aliased half-precision `present` cache, instead of
/// re-narrowing the whole history through the generic output writer.
pub fn narrow_f16_slice_into(src: &[f32], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "narrow_f16_slice_into: src length {} must equal dst length {}",
        src.len(),
        dst.len()
    );
    // SAFETY: `dst` is a valid aligned slice of `src.len()` writable `u16`s disjoint from `src`.
    unsafe { narrow_f16_slice_into_ptr(src, dst.as_mut_ptr()) };
}

/// Narrow contiguous `f32` values into raw `bf16` output pointer `dst`,
/// rounding to nearest-even and writing through raw pointers so uninitialized
/// output buffers remain sound.
///
/// # Safety
/// `dst` must point to at least `src.len()` writable, 2-byte aligned `u16`
/// slots (which need not be initialized) disjoint from `src`.
pub(crate) unsafe fn narrow_bf16_slice_into_ptr(src: &[f32], dst: *mut u16) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if bf16x::available() {
        // SAFETY: `bf16x::available()` confirmed `avx2`; caller guarantees `dst`.
        unsafe { bf16x::narrow_ptr(src, dst) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: base ARMv8 NEON is always available on aarch64; caller guarantees `dst`.
    unsafe {
        neon_f32_to_bf16_bulk_ptr(src, dst);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (i, &s) in src.iter().enumerate() {
        // SAFETY: caller guarantees `dst` has `src.len()` writable aligned `u16` slots.
        unsafe { dst.add(i).write(half::bf16::from_f32(s).to_bits()) };
    }
}

/// Narrow contiguous `f32` values into `bf16` bit patterns, rounding to
/// nearest-even. Counterpart to [`widen_bf16_slice_into`], and bit-identical to
/// `half::bf16::from_f32` on every input.
pub fn narrow_bf16_slice_into(src: &[f32], dst: &mut [u16]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "narrow_bf16_slice_into: src length {} must equal dst length {}",
        src.len(),
        dst.len()
    );
    // SAFETY: `dst` is a valid aligned slice of `src.len()` writable `u16`s disjoint from `src`.
    unsafe { narrow_bf16_slice_into_ptr(src, dst.as_mut_ptr()) };
}

/// Storage geometry used by widening and address-only execution refinement.
/// Callers separately validate view geometry and Host accessibility.
#[inline]
pub(crate) fn can_borrow_dense<T: NumericElem>(view: &TensorView<'_>) -> bool {
    view.dtype == T::DTYPE && view.is_contiguous() && view.data_ptr::<T>().is_aligned()
}

/// Borrow a contiguous host view of element type `T` zero-copy, or materialize a
/// strided/unaligned view into a dense `Vec<T>`.
pub(crate) fn to_dense_borrowed<'a, T: NumericElem>(
    op: &str,
    view: &'a TensorView<'_>,
) -> Result<Cow<'a, [T]>> {
    view.validate()?;
    if !view.device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "{op}: cannot read {:?} on {:?} through a CPU pointer; explicitly transfer the tensor to host-accessible storage",
            view.dtype, view.device
        )));
    }
    if view.dtype != T::DTYPE {
        return Err(EpError::KernelFailed(format!(
            "{op}: expected {:?} input, got {:?}",
            T::DTYPE,
            view.dtype
        )));
    }
    let len = view.numel();
    if len == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    if can_borrow_dense::<T>(view) {
        let byte_len = std::alloc::Layout::array::<T>(len)
            .map(|layout| layout.size())
            .map_err(|_| {
                EpError::KernelFailed(format!(
                    "{op}: {:?} input shape {:?} exceeds addressable slice byte limit (isize::MAX); reduce tensor dimensions",
                    view.dtype, view.shape
                ))
            })?;
        let ptr = view.data_ptr::<T>();
        if (ptr as usize).checked_add(byte_len).is_none() {
            return Err(EpError::KernelFailed(format!(
                "{op}: {:?} input storage address wraps address space for shape {:?}",
                view.dtype, view.shape
            )));
        }
        // SAFETY: validated, aligned, contiguous host `T` storage whose byte size
        // fits `isize::MAX` without wrapping the address space lives for this borrow.
        let data = unsafe { std::slice::from_raw_parts(ptr, len) };
        return Ok(Cow::Borrowed(data));
    }
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| {
        EpError::KernelFailed(format!(
            "{op}: failed to allocate {len} {:?} elements while materializing strided input; reduce tensor shape",
            view.dtype
        ))
    })?;
    values.resize(len, T::from_f32_scalar(0.0));
    to_dense_into(op, view, &mut values)?;
    Ok(Cow::Owned(values))
}

/// Borrow a contiguous f32 view zero-copy, or materialize/widen any other
/// supported float view (`f16`/`bf16`/`f64` or strided f32) into dense f32.
/// Rejects non-float dtypes with a RULE #1 error.
pub fn to_dense_f32_widen<'a>(op: &str, view: &'a TensorView<'_>) -> Result<Cow<'a, [f32]>> {
    validate_f32_widen_input(op, view)?;
    let len = view.numel();
    if len == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    if can_borrow_dense::<f32>(view) {
        // SAFETY: validated, aligned contiguous host Float32 storage lives for this borrow.
        let data = unsafe { std::slice::from_raw_parts(view.data_ptr::<f32>(), len) };
        return Ok(Cow::Borrowed(data));
    }
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| {
        EpError::KernelFailed(format!(
            "{op}: failed to allocate {len} f32 elements while widening {:?} input; reduce tensor shape",
            view.dtype
        ))
    })?;
    values.resize(len, 0.0);
    to_dense_f32_widen_into(op, view, &mut values)?;
    Ok(Cow::Owned(values))
}

pub(crate) fn validate_f32_widen_input(op: &str, view: &TensorView<'_>) -> Result<()> {
    view.validate()?;
    if !view.device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "{op}: cannot widen {:?} on {:?} through a CPU pointer; explicitly transfer the tensor to host-accessible storage",
            view.dtype, view.device
        )));
    }
    if !matches!(
        view.dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
    ) {
        return Err(unsupported_dtype(op, view.dtype));
    }
    Ok(())
}

/// Convert directly into an already admitted f32 payload. Matrix-sized source
/// copies are unnecessary: scalar strided conversion reads each original value,
/// while contiguous half paths keep their existing runtime-selected SIMD helpers.
pub(crate) fn to_dense_f32_widen_into(
    op: &str,
    view: &TensorView<'_>,
    out: &mut [f32],
) -> Result<()> {
    validate_f32_widen_input(op, view)?;
    if out.len() != view.numel() {
        return Err(EpError::KernelFailed(format!(
            "{op}: f32 widening destination has {} elements, expected {} for {:?} shape {:?}; allocate the complete logical output before conversion",
            out.len(),
            view.numel(),
            view.dtype,
            view.shape
        )));
    }
    if out.is_empty() {
        return Ok(());
    }
    // F16C bulk widen for a contiguous f16 tensor (the KV-cache decode hot path).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if view.dtype == DataType::Float16
        && view.is_contiguous()
        && view.data_ptr::<u16>().is_aligned()
        && f16c::available()
    {
        view.validate()?;
        let len = view.numel();
        if len == 0 {
            return Ok(());
        }
        // SAFETY: a validated contiguous Float16 view addresses exactly `len`
        // 2-byte elements; `half::f16` is `repr(transparent)` over `u16`, so the
        // same storage reads soundly as `u16` bit patterns.
        let src = unsafe { std::slice::from_raw_parts(view.data_ptr::<u16>(), len) };
        // SAFETY: `f16c::available()` confirmed `f16c` + `avx2`; lengths match.
        unsafe { f16c::widen(src, out) };
        return Ok(());
    }
    // Bulk widen for a contiguous bf16 tensor. Unlike f16 this needs no
    // conversion instruction at all — bf16 is the top half of an f32 — so the
    // scalar `dispatch_float!` arm below was paying two allocations and a
    // per-element call for what is one shift.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if view.dtype == DataType::BFloat16
        && view.is_contiguous()
        && view.data_ptr::<u16>().is_aligned()
        && bf16x::available()
    {
        view.validate()?;
        let len = view.numel();
        if len == 0 {
            return Ok(());
        }
        // SAFETY: a validated contiguous BFloat16 view addresses exactly `len`
        // 2-byte elements; `half::bf16` is `repr(transparent)` over `u16`, so
        // the same storage reads soundly as `u16` bit patterns.
        let src = unsafe { std::slice::from_raw_parts(view.data_ptr::<u16>(), len) };
        // SAFETY: `bf16x::available()` confirmed `avx2`; lengths match.
        // `widen_quieting`, not `widen`: this replaces a `half::bf16::to_f32`
        // call, which quiets signalling NaN.
        unsafe { bf16x::widen_quieting(src, out) };
        return Ok(());
    }
    // NEON bulk widen for contiguous f16 tensors on aarch64.
    // Uses `fcvtl` (ARMv8 base FP, no FEAT_FP16 required) to widen 4 f16→f32
    // per instruction, matching the x86 F16C path's role for non-GEMV ops
    // (RMSNorm, Swish, Attention, RotaryEmbedding) that go through
    // `to_dense_f32_widen` rather than the direct-read GEMV kernel.
    #[cfg(target_arch = "aarch64")]
    if view.dtype == DataType::Float16
        && view.is_contiguous()
        && view.data_ptr::<u16>().is_aligned()
    {
        view.validate()?;
        let len = view.numel();
        if len == 0 {
            return Ok(());
        }
        let src = unsafe { std::slice::from_raw_parts(view.data_ptr::<u16>(), len) };
        neon_f16_to_f32_bulk(src, out);
        return Ok(());
    }
    // NEON bulk widen for contiguous bf16 tensors on aarch64 (quieting sNaN to
    // match `half::bf16::to_f32`).
    #[cfg(target_arch = "aarch64")]
    if view.dtype == DataType::BFloat16
        && view.is_contiguous()
        && view.data_ptr::<u16>().is_aligned()
    {
        view.validate()?;
        let len = view.numel();
        if len == 0 {
            return Ok(());
        }
        let src = unsafe { std::slice::from_raw_parts(view.data_ptr::<u16>(), len) };
        neon_bf16_to_f32_quieting_bulk(src, out);
        return Ok(());
    }
    dispatch_float!(view.dtype, op, T => {
        let origin = view.data_ptr::<T>();
        let mut index = vec![0; view.shape.len()];
        for value in out {
            let offset = elem_offset(view.strides, &index);
            // SAFETY: validated host view, in-shape indices, unaligned numeric
            // read. The owning EP supplies backing bounds (TensorView contract).
            *value = unsafe { origin.offset(offset).read_unaligned() }.to_f32();
            next_index(view.shape, &mut index);
        }
        Ok(())
    })
}

/// Narrow a dense f32 result into `out`, rounding to its float storage dtype
/// (`f32`/`f16`/`bf16`/`f64`). Counterpart to [`to_dense_f32_widen`].
/// As with the existing SIMD and memcpy routes, `data` must be disjoint from
/// output storage; complete source reads/snapshots before publishing aliased tensors.
pub fn write_dense_f32_narrow(op: &str, out: &mut TensorMut, data: &[f32]) -> Result<()> {
    validate_host_output(op, out)?;
    // F16C bulk narrow for a contiguous f16 output (the KV-cache decode hot path).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if out.dtype == DataType::Float16
        && out.is_contiguous()
        && out.data_ptr_mut::<u16>().is_aligned()
        && f16c::available()
    {
        let n = out.numel();
        if data.len() != n {
            return Err(EpError::KernelFailed(format!(
                "output element count {n} does not match produced {}",
                data.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        // SAFETY: a validated contiguous Float16 output addresses `n` aligned
        // 2-byte elements disjoint from `data`; writing through raw pointers
        // avoids creating `&mut [u16]` over potentially uninitialized output storage.
        // `f16c::available()` confirmed `f16c` + `avx2`.
        unsafe { f16c::narrow_ptr(data, out.data_ptr_mut::<u16>()) };
        return Ok(());
    }
    // Bulk narrow for a contiguous bf16 output; counterpart to the widen above.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if out.dtype == DataType::BFloat16
        && out.is_contiguous()
        && out.data_ptr_mut::<u16>().is_aligned()
        && bf16x::available()
    {
        let n = out.numel();
        if data.len() != n {
            return Err(EpError::KernelFailed(format!(
                "output element count {n} does not match produced {}",
                data.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        // SAFETY: a validated contiguous BFloat16 output addresses `n` aligned
        // 2-byte elements disjoint from `data`; writing through raw pointers
        // avoids creating `&mut [u16]` over potentially uninitialized output storage.
        // `bf16x::available()` confirmed `avx2`.
        unsafe { bf16x::narrow_ptr(data, out.data_ptr_mut::<u16>()) };
        return Ok(());
    }
    // NEON bulk narrow for contiguous f16 output on aarch64.
    // Counterpart to the NEON widen path in `to_dense_f32_widen`.
    #[cfg(target_arch = "aarch64")]
    if out.dtype == DataType::Float16
        && out.is_contiguous()
        && out.data_ptr_mut::<u16>().is_aligned()
    {
        let n = out.numel();
        if data.len() != n {
            return Err(EpError::KernelFailed(format!(
                "output element count {n} does not match produced {}",
                data.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        // SAFETY: validated contiguous Float16 output addresses `n` aligned
        // writable 2-byte elements disjoint from `data`; raw-pointer writes are
        // sound on uninitialized HostAllocator output buffers.
        unsafe { neon_f32_to_f16_bulk_ptr(data, out.data_ptr_mut::<u16>()) };
        return Ok(());
    }
    // NEON bulk narrow for contiguous bf16 output on aarch64.
    #[cfg(target_arch = "aarch64")]
    if out.dtype == DataType::BFloat16
        && out.is_contiguous()
        && out.data_ptr_mut::<u16>().is_aligned()
    {
        let n = out.numel();
        if data.len() != n {
            return Err(EpError::KernelFailed(format!(
                "output element count {n} does not match produced {}",
                data.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        // SAFETY: validated contiguous BFloat16 output addresses `n` aligned
        // writable 2-byte elements disjoint from `data`; raw-pointer writes are
        // sound on uninitialized HostAllocator output buffers.
        unsafe { neon_f32_to_bf16_bulk_ptr(data, out.data_ptr_mut::<u16>()) };
        return Ok(());
    }
    // Contiguous f32→f32: memcpy directly, skipping both the identity Vec copy
    // and the per-element strided write. Raw byte copy also handles unaligned
    // origins and uninitialized HostAllocator outputs without forming `&mut [f32]`.
    if out.dtype == DataType::Float32 && out.is_contiguous() {
        let n = out.numel();
        if data.len() != n {
            return Err(EpError::KernelFailed(format!(
                "{op}: output element count {n} does not match produced {}",
                data.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        // SAFETY: a validated contiguous Float32 output addresses exactly
        // `size_of_val(data)` writable bytes starting at `data_ptr_mut::<u8>()`.
        // The caller's contract ensures `data` does not alias this output.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                out.data_ptr_mut::<u8>(),
                std::mem::size_of_val(data),
            );
        }
        return Ok(());
    }
    dispatch_float!(out.dtype, op, T => {
        write_strided_with::<T>(out, data.len(), <T as FloatElem>::DTYPE, |index| T::from_f32(data[index]))
    })
}

/// Half-open byte range `[start, end)` spanned by a slice's elements.
///
/// The unit of the in-place-aliasing guard ([`output_direct_write_eligible`]):
/// a widened kernel input (`to_dense_f32_widen`) is either a `Cow::Owned` fresh
/// heap buffer — whose range never overlaps an executor output — or a
/// `Cow::Borrowed` view straight into the tensor storage a persistent
/// `DeviceIoBinding` may share with the output. Pure pointer arithmetic; no
/// element is dereferenced.
#[inline]
pub fn slice_byte_range<T>(slice: &[T]) -> core::ops::Range<usize> {
    let start = slice.as_ptr() as usize;
    start..start.saturating_add(std::mem::size_of_val(slice))
}

/// Whether two byte ranges overlap.
#[inline]
pub fn byte_ranges_overlap(a: &core::ops::Range<usize>, b: &core::ops::Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

/// General in-place-aliasing guard for kernels that write their result straight
/// into an executor output buffer (the zero-copy "direct write" fast path).
///
/// Returns `true` only when it is sound to form a `&mut [f32]` of exactly `len`
/// elements over `output`'s backing store and write into it while the kernel
/// still reads the slices covered by `read_ranges`. All of the following must
/// hold:
///
/// * `output` is `Float32`, contiguous row-major, and host-accessible;
/// * its element count equals `len` (the computed result length); and
/// * its `len`-element byte range is disjoint from every range in `read_ranges`.
///
/// Persistent `DeviceIoBinding`s explicitly permit binding an input buffer onto
/// an output buffer (`nxrt-session`'s device-binding path), so a kernel
/// that reads an input *after* it begins writing its output can silently corrupt
/// that input — or hit copy-`nonoverlapping` UB — when the two alias. Callers
/// pass the byte ranges of the widened input slices they still read
/// ([`slice_byte_range`]); on overlap this returns `false` and the caller must
/// compute into an owned buffer and finish with [`write_dense_f32_narrow`]. The
/// check is `O(read_ranges)` pointer comparisons with no data movement, so the
/// common disjoint case keeps the direct-write speed. `len` is used verbatim by
/// the caller's `unsafe` slice, so the element-count match here is what makes
/// that slice in-bounds. No hardcoded dimensions — usable by any kernel.
/// Typed general in-place-aliasing guard for kernels writing `T` directly into
/// an executor output buffer without an intermediate allocation.
pub(crate) fn output_direct_write_eligible_typed<T: NumericElem>(
    output: &TensorMut,
    len: usize,
    read_ranges: &[core::ops::Range<usize>],
) -> bool {
    if output.dtype != T::DTYPE
        || !output.is_contiguous()
        || !output.device.is_host_accessible()
        || output.numel() != len
    {
        return false;
    }
    let pointer = output
        .data
        .0
        .cast::<u8>()
        .wrapping_add(output.byte_offset)
        .cast::<T>();
    if pointer.is_null() || !pointer.is_aligned() {
        return false;
    }
    let Ok(layout) = std::alloc::Layout::array::<T>(len) else {
        return false;
    };
    let start = pointer as usize;
    let Some(end) = start.checked_add(layout.size()) else {
        return false;
    };
    let out_range = start..end;
    read_ranges
        .iter()
        .all(|r| !byte_ranges_overlap(&out_range, r))
}

pub fn output_direct_write_eligible(
    output: &TensorMut,
    len: usize,
    read_ranges: &[core::ops::Range<usize>],
) -> bool {
    output_direct_write_eligible_typed::<f32>(output, len, read_ranges)
}

// ─── NEON bulk f16↔f32 conversion (aarch64) ─────────────────────────────

/// Bulk-widen contiguous f16 (as u16 bit patterns) → f32 using NEON `fcvtl`,
/// writing through a raw pointer so uninitialized output buffers remain sound.
/// ARMv8 base FP — no FEAT_FP16 required. Processes 4 elements per `fcvtl`
/// instruction with a scalar tail for the remainder.
///
/// # Safety
/// `dst` must point to at least `src.len()` writable, 4-byte aligned `f32`
/// slots (which need not be initialized) disjoint from `src`.
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn neon_f16_to_f32_bulk_ptr(src: &[u16], dst: *mut f32) {
    use std::arch::aarch64::*;
    let n = src.len();
    let mut i = 0;
    while i + 4 <= n {
        unsafe {
            let f32x4: float32x4_t;
            // TODO: replace this `fcvtl` asm with `vcvt_f32_f16` or the stable
            // f16 widening intrinsic once Rust's `f16` type and aarch64 f16
            // conversion intrinsics stabilize. Chew verified bit-exactness vs
            // scalar edge cases; see `.squad/decisions/inbox/chew-pr227-fp16-review.md`.
            std::arch::asm!(
                "ldr {v:d}, [{ptr}]",
                "fcvtl {v:v}.4s, {v:v}.4h",
                ptr = in(reg) src.as_ptr().add(i),
                v = out(vreg) f32x4,
                options(nostack, readonly, pure),
            );
            vst1q_f32(dst.add(i), f32x4);
        }
        i += 4;
    }
    while i < n {
        unsafe { dst.add(i).write(half::f16::from_bits(src[i]).to_f32()) };
        i += 1;
    }
}

/// Bulk-widen contiguous f16 (as u16 bit patterns) → f32 using NEON `fcvtl`.
/// ARMv8 base FP — no FEAT_FP16 required.
#[cfg(target_arch = "aarch64")]
fn neon_f16_to_f32_bulk(src: &[u16], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "neon_f16_to_f32_bulk: src length {} must equal dst length {}",
        src.len(),
        dst.len()
    );
    // SAFETY: `dst` is a valid aligned slice of `src.len()` writable `f32`s disjoint from `src`.
    unsafe { neon_f16_to_f32_bulk_ptr(src, dst.as_mut_ptr()) };
}

/// Bulk-narrow contiguous f32 → f16 (as u16 bit patterns) using NEON `fcvtn`,
/// writing through a raw pointer so uninitialized output buffers remain sound.
/// ARMv8 base FP — no FEAT_FP16 required.
///
/// # Safety
/// `dst` must point to at least `src.len()` writable, 2-byte aligned `u16`
/// slots (which need not be initialized) disjoint from `src`.
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn neon_f32_to_f16_bulk_ptr(src: &[f32], dst: *mut u16) {
    use std::arch::aarch64::*;
    let n = src.len();
    let mut i = 0;
    while i + 4 <= n {
        unsafe {
            let f32x4 = vld1q_f32(src.as_ptr().add(i));
            // fcvtn narrows 4 × f32 → 4 × f16, stored in the low 64 bits of a
            // NEON register. We store those 8 bytes (4 × u16) to dst.
            // TODO: replace this asm with the stable f32→f16 NEON narrowing
            // intrinsic once Rust's `f16` type and aarch64 f16 conversion
            // intrinsics stabilize. Chew verified bit-exactness vs scalar edge
            // cases; see `.squad/decisions/inbox/chew-pr227-fp16-review.md`.
            std::arch::asm!(
                "fcvtn {v:v}.4h, {src:v}.4s",
                "str {v:d}, [{ptr}]",
                src = in(vreg) f32x4,
                ptr = in(reg) dst.add(i),
                v = out(vreg) _,
                options(nostack),
            );
        }
        i += 4;
    }
    while i < n {
        unsafe { dst.add(i).write(half::f16::from_f32(src[i]).to_bits()) };
        i += 1;
    }
}

/// Bulk-widen contiguous bf16 (as u16 bit patterns) → f32 by raw shift using
/// base ARMv8 NEON, writing through a raw pointer so uninitialized output
/// buffers remain sound.
///
/// # Safety
/// `dst` must point to at least `src.len()` writable, 4-byte aligned `f32`
/// slots (which need not be initialized) disjoint from `src`.
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn neon_bf16_to_f32_bulk_ptr(src: &[u16], dst: *mut f32) {
    use std::arch::aarch64::*;
    let n = src.len();
    let sp = src.as_ptr();
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let v = vld1q_u16(sp.add(i));
            let lo = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(v))));
            let hi = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(v)));
            vst1q_f32(dst.add(i), lo);
            vst1q_f32(dst.add(i + 4), hi);
        }
        i += 8;
    }
    while i < n {
        unsafe { dst.add(i).write(f32::from_bits((src[i] as u32) << 16)) };
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
fn neon_bf16_to_f32_bulk(src: &[u16], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "neon_bf16_to_f32_bulk: src length {} must equal dst length {}",
        src.len(),
        dst.len()
    );
    // SAFETY: `dst` is a valid aligned slice of `src.len()` writable `f32`s disjoint from `src`.
    unsafe { neon_bf16_to_f32_bulk_ptr(src, dst.as_mut_ptr()) };
}

/// Bulk-widen contiguous bf16 → f32 using base ARMv8 NEON while quieting
/// signalling NaNs, matching `half::bf16::to_f32` bit-for-bit across all
/// 65,536 inputs.
///
/// # Safety
/// `dst` must point to at least `src.len()` writable, 4-byte aligned `f32`
/// slots (which need not be initialized) disjoint from `src`.
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn neon_bf16_to_f32_quieting_bulk_ptr(src: &[u16], dst: *mut f32) {
    use std::arch::aarch64::*;
    let n = src.len();
    let sp = src.as_ptr();
    unsafe {
        let abs_mask = vdupq_n_u16(0x7FFF);
        let inf = vdupq_n_u16(0x7F80);
        let quiet = vdupq_n_u16(0x0040);
        let mut i = 0;
        while i + 8 <= n {
            let v = vld1q_u16(sp.add(i));
            let is_nan = vcgtq_u16(vandq_u16(v, abs_mask), inf);
            let q = vorrq_u16(v, vandq_u16(is_nan, quiet));
            let lo = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(q))));
            let hi = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(q)));
            vst1q_f32(dst.add(i), lo);
            vst1q_f32(dst.add(i + 4), hi);
            i += 8;
        }
        while i < n {
            dst.add(i).write(half::bf16::from_bits(src[i]).to_f32());
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn neon_bf16_to_f32_quieting_bulk(src: &[u16], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "neon_bf16_to_f32_quieting_bulk: src length {} must equal dst length {}",
        src.len(),
        dst.len()
    );
    // SAFETY: `dst` is a valid aligned slice of `src.len()` writable `f32`s disjoint from `src`.
    unsafe { neon_bf16_to_f32_quieting_bulk_ptr(src, dst.as_mut_ptr()) };
}

/// Bulk-narrow contiguous f32 → bf16 (round-to-nearest-even + quiet NaN) using
/// base ARMv8 NEON, matching `half::bf16::from_f32` bit-for-bit on every input.
///
/// # Safety
/// `dst` must point to at least `src.len()` writable, 2-byte aligned `u16`
/// slots (which need not be initialized) disjoint from `src`.
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn neon_f32_to_bf16_bulk_ptr(src: &[f32], dst: *mut u16) {
    use std::arch::aarch64::*;
    #[inline(always)]
    unsafe fn round_4(
        v: float32x4_t,
        one: uint32x4_t,
        round_bias: uint32x4_t,
        quiet: uint32x4_t,
    ) -> uint16x4_t {
        unsafe {
            let bits = vreinterpretq_u32_f32(v);
            let shifted = vshrq_n_u32::<16>(bits);
            let bias = vaddq_u32(round_bias, vandq_u32(shifted, one));
            let rounded = vshrq_n_u32::<16>(vaddq_u32(bits, bias));
            let quiet_nan = vorrq_u32(shifted, quiet);
            let not_nan = vceqq_f32(v, v);
            vmovn_u32(vbslq_u32(not_nan, rounded, quiet_nan))
        }
    }

    let n = src.len();
    let sp = src.as_ptr();
    unsafe {
        let one = vdupq_n_u32(1);
        let round_bias = vdupq_n_u32(0x7FFF);
        let quiet = vdupq_n_u32(0x0040);
        let mut i = 0;
        while i + 8 <= n {
            let lo = round_4(vld1q_f32(sp.add(i)), one, round_bias, quiet);
            let hi = round_4(vld1q_f32(sp.add(i + 4)), one, round_bias, quiet);
            vst1q_u16(dst.add(i), vcombine_u16(lo, hi));
            i += 8;
        }
        while i < n {
            dst.add(i).write(half::bf16::from_f32(src[i]).to_bits());
            i += 1;
        }
    }
}

/// Preserve the declared intermediate dtype of a homogeneous ONNX operator
/// chain in an existing projection buffer. Standalone mixed-floating fused
/// extensions have a wider expression contract and retain that arithmetic;
/// the optimizer must not use those to erase a typed source-op boundary.
pub(crate) fn round_projection_boundary(
    data: &mut [f32],
    inputs: &[TensorView<'_>],
    dtype: DataType,
) {
    if inputs.iter().any(|input| input.dtype != dtype) {
        return;
    }
    match dtype {
        DataType::Float16 => {
            for value in data {
                *value = half::f16::from_f32(*value).to_f32();
            }
        }
        DataType::BFloat16 => {
            for value in data {
                *value = half::bf16::from_f32(*value).to_f32();
            }
        }
        // F32 already has this precision; homogeneous F64 takes the original
        // wide path before this helper. Other dtype admission remains with
        // the existing projection validators, not a conversion fallback.
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_conversion_accepts_unaligned_contiguous_storage() {
        let values = [1., -2., 0.5, 16.];
        check_unaligned_float_conversion(
            crate::kernels::testutil::Owned::f32(&[4], &values),
            &values,
        );
        let view = TensorView::new(
            nxrt_ep_api::DevicePtr(values.as_ptr().cast()),
            DataType::Float32,
            &[4],
            &[1],
            nxrt_ir::DeviceId::cpu(),
        );
        let widened = to_dense_f32_widen("aligned source", &view).unwrap();
        assert!(matches!(widened, Cow::Borrowed(_)));
        assert_eq!(widened.as_ptr(), values.as_ptr());
    }

    #[test]
    fn other_float_conversion_accepts_unaligned_contiguous_storage() {
        use crate::kernels::testutil::Owned;
        let values = [1., -2., 0.5, 16.];
        for source in [
            Owned::f16(&[4], &values),
            Owned::bf16(&[4], &values),
            Owned::f64(&[4], &[1., -2., 0.5, 16.]),
        ] {
            check_unaligned_float_conversion(source, &values);
        }
    }

    fn check_unaligned_float_conversion(
        source: crate::kernels::testutil::Owned,
        values: &[f32; 4],
    ) {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::DeviceId;
        // u64 alignment plus one byte deterministically misaligns every
        // float type, regardless of the allocator's incidental alignment.
        let mut storage = [0xa5a5_a5a5_a5a5_a5a5u64; 6];
        let byte_len = std::mem::size_of_val(&storage);
        // SAFETY: all bit patterns are valid u64; this uniquely borrowed
        // byte slice covers exactly the live storage.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<u8>(), byte_len) };
        for offset in [0, source.dtype.byte_size()] {
            let start = 1 + offset;
            let end = start + source.bytes.len();
            bytes.fill(0xa5);
            bytes[start..end].copy_from_slice(&source.bytes);
            {
                let view = TensorView::new(
                    DevicePtr(bytes.as_ptr().wrapping_add(1).cast()),
                    source.dtype,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                )
                .with_byte_offset(offset);
                let widened = to_dense_f32_widen("unaligned source", &view).unwrap();
                assert!(matches!(widened, Cow::Owned(_)));
                assert_eq!(widened.as_ref(), *values);
                let mut direct = [0.; 4];
                to_dense_f32_widen_into("unaligned source", &view, &mut direct).unwrap();
                assert_eq!(direct, *values);
            }
            bytes[start..end].fill(0);
            {
                let mut out = TensorMut::new(
                    DevicePtrMut(bytes.as_mut_ptr().wrapping_add(1).cast()),
                    source.dtype,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                )
                .with_byte_offset(offset);
                write_dense_f32_narrow("unaligned output", &mut out, values).unwrap();
            }
            assert_eq!(&bytes[start..end], source.bytes.as_slice());
            assert!(bytes[..start].iter().all(|&b| b == 0xa5));
            assert!(bytes[end..].iter().all(|&b| b == 0xa5));
        }
    }

    #[test]
    fn direct_widening_preserves_strides_offsets_and_float_values() {
        use crate::kernels::testutil::Owned;
        let values = [
            0.,
            -0.,
            1.,
            -2.,
            0.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            3.5,
            -0.25,
            16.,
            -8.,
        ];
        for dtype in [
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float32,
            DataType::Float64,
        ] {
            let make = |data: &[f32]| match dtype {
                DataType::Float16 => Owned::f16(&[data.len()], data),
                DataType::BFloat16 => Owned::bf16(&[data.len()], data),
                DataType::Float32 => Owned::f32(&[data.len()], data),
                _ => Owned::f64(
                    &[data.len()],
                    &data.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                ),
            };
            let expected: Vec<f32> = values
                .iter()
                .map(|&value| match dtype {
                    DataType::Float16 => half::f16::from_f32(value).to_f32(),
                    DataType::BFloat16 => half::bf16::from_f32(value).to_f32(),
                    _ => value,
                })
                .collect();
            let padded: Vec<f32> = std::iter::once(99.)
                .chain(values.iter().flat_map(|&v| [v, 77.]))
                .collect();
            let backing = make(&padded);
            let shape = [values.len()];
            let strides = [2];
            let mut view = backing.view();
            view.shape = &shape;
            view.strides = &strides;
            view.byte_offset = dtype.byte_size();
            let mut actual = vec![0.; values.len()];
            to_dense_f32_widen_into("direct fixture", &view, &mut actual).unwrap();
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{dtype:?}"
            );
            let reverse = [-2];
            view.strides = &reverse;
            view.byte_offset = (1 + 2 * (values.len() - 1)) * dtype.byte_size();
            to_dense_f32_widen_into("reverse fixture", &view, &mut actual).unwrap();
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected
                    .iter()
                    .rev()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "reverse {dtype:?}"
            );
        }
    }

    #[test]
    fn direct_widening_refuses_bad_destination_and_nonhost_storage_before_write() {
        use crate::kernels::testutil::Owned;
        let source = Owned::f64(&[3], &[1., 2., 3.]);
        let mut short = [99.; 2];
        let error = to_dense_f32_widen_into("test operand", &source.view(), &mut short)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("test operand")
                && error.contains("2 elements")
                && error.contains("expected 3"),
            "{error}"
        );
        assert_eq!(short, [99.; 2]);
        let mut gpu = source.view();
        gpu.device = nxrt_ir::DeviceId::cuda(0);
        let mut out = [99.; 3];
        assert!(to_dense_f32_widen_into("test operand", &gpu, &mut out).is_err());
        assert_eq!(out, [99.; 3]);
        let empty = Owned::f64(&[0], &[]);
        to_dense_f32_widen_into("empty", &empty.view(), &mut []).unwrap();
    }

    #[test]
    fn f16_roundtrips_through_f32_without_bit_reinterpret() {
        // 1.0 in f16 is 0x3C00; reinterpreting those 2 bytes as an f32 would be
        // a denormal ~1.7e-41, not 1.0 — assert we widen, not bit-cast.
        let h = half::f16::from_f32(1.0);
        assert_eq!(h.to_bits(), 0x3C00);
        assert_eq!(NumericElem::to_acc(h), 1.0f32);
        assert_eq!(half::f16::from_acc(1.0f32).to_bits(), 0x3C00);
    }

    /// The F16C bulk widen/narrow fast paths must produce bit-identical results
    /// to the scalar `half` crate reference across the full f16 bit space and a
    /// representative f32 range (RULES.md §4 parity contract). f16→f32 is exact;
    /// f32→f16 rounds to nearest-even in both, so equality is exact, not
    /// approximate.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn f16c_widen_narrow_bit_identical_to_scalar() {
        if !f16c::available() {
            eprintln!("skipping: host lacks f16c/avx2");
            return;
        }

        // Widen: every one of the 65_536 f16 bit patterns, including NaN/inf,
        // subnormals, and a non-multiple-of-8 tail.
        let src: Vec<u16> = (0u32..=u16::MAX as u32).map(|b| b as u16).collect();
        for len in [0usize, 1, 7, 8, 15, 16, 65_533, src.len()] {
            let s = &src[..len];
            let mut simd = vec![0.0f32; len];
            // SAFETY: guarded by f16c::available(); lengths match.
            unsafe { f16c::widen(s, &mut simd) };
            for (i, &bits) in s.iter().enumerate() {
                let want = half::f16::from_bits(bits).to_f32();
                // NaN compares unequal to itself; compare bit patterns instead.
                assert_eq!(
                    simd[i].to_bits(),
                    want.to_bits(),
                    "widen mismatch at f16 bits {bits:#06x}"
                );
            }
        }

        // Narrow: a spread of f32 values (exact halves, subnormals, overflow to
        // inf, negatives, and ties that exercise round-to-nearest-even).
        let vals: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            2049.0,    // rounds to nearest-even in f16
            65_504.0,  // f16::MAX
            65_520.0,  // overflows to +inf
            -65_520.0, // overflows to -inf
            6.1e-5,    // near f16 subnormal boundary
            1e-8,      // flushes toward zero
            3.140625,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            std::f32::consts::PI,
            123456.0,
        ];
        for len in [0usize, 1, 7, 8, 15, vals.len()] {
            let s = &vals[..len.min(vals.len())];
            let mut simd = vec![0u16; s.len()];
            // SAFETY: guarded by f16c::available(); lengths match.
            unsafe { f16c::narrow_ptr(s, simd.as_mut_ptr()) };
            for (i, &v) in s.iter().enumerate() {
                let want = half::f16::from_f32(v).to_bits();
                let got = simd[i];
                // Both NaN encodings are acceptable only if both are NaN; assert
                // exact equality otherwise. f16 NaN canonicalizes identically.
                if half::f16::from_bits(want).is_nan() {
                    assert!(
                        half::f16::from_bits(got).is_nan(),
                        "narrow NaN mismatch for {v}"
                    );
                } else {
                    assert_eq!(got, want, "narrow mismatch for f32 {v}");
                }
            }
        }
    }

    #[test]
    fn int_div_by_zero_is_zero_not_panic() {
        assert_eq!(5i32.c_div(0), 0);
        assert_eq!(i32::MIN.c_div(-1), i32::MIN); // no overflow panic
    }

    #[test]
    fn float_min_max_propagate_nan() {
        assert!(f32::NAN.c_min(1.0).is_nan());
        assert!(1.0f32.c_max(f32::NAN).is_nan());
        assert_eq!(2.0f32.c_min(3.0), 2.0);
        assert_eq!(2.0f32.c_max(3.0), 3.0);
    }

    #[test]
    fn int_ops_wrap() {
        assert_eq!(i8::MAX.c_add(1), i8::MIN);
        assert_eq!(200u8.c_mul(2), 144); // 400 mod 256
    }

    #[test]
    fn unsupported_dtype_message_has_what_why_how() {
        let e = unsupported_dtype("Add", DataType::Bool);
        let s = format!("{e}");
        assert!(s.contains("WHAT"));
        assert!(s.contains("WHY"));
        assert!(s.contains("HOW"));
    }

    #[test]
    fn direct_write_guard_detects_overlap_and_shape() {
        use nxrt_ep_api::DevicePtrMut;
        use nxrt_ir::{DeviceId, compute_contiguous_strides};

        let mut buf = vec![0.0f32; 10];
        let base = buf.as_ptr() as usize;
        let shape = [2usize, 4];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        let mut out = TensorMut::new(
            DevicePtrMut(buf.as_mut_ptr() as *mut std::ffi::c_void),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );

        // Disjoint input range -> eligible for the direct path.
        let disjoint = (base + 8 * 4)..(base + 8 * 4 + 16);
        assert!(output_direct_write_eligible(&out, 8, &[disjoint]));

        // Overlapping input range -> must reject (fall back to owned buffer).
        let overlap = (base + 4)..(base + 4 + 16);
        assert!(!output_direct_write_eligible(&out, 8, &[overlap]));

        // Wrong element count -> reject even with no aliasing input.
        assert!(!output_direct_write_eligible(&out, 7, &[]));

        // A packed backing may be byte-addressable yet not aligned for f32.
        out.data = DevicePtrMut(unsafe { buf.as_mut_ptr().cast::<u8>().add(1).cast() });
        out.validate().unwrap();
        assert!(!output_direct_write_eligible(&out, 8, &[]));
        out.byte_offset = 4;
        assert!(!output_direct_write_eligible(&out, 8, &[]));
        out.data = DevicePtrMut(std::ptr::null_mut());
        out.byte_offset = 0;
        assert!(!output_direct_write_eligible(&out, 8, &[]));

        // Range helpers.
        let s = [0.0f32; 4];
        let r = slice_byte_range(&s);
        assert_eq!(r.end - r.start, 16);
        assert!(byte_ranges_overlap(&(0..10), &(5..15)));
        assert!(!byte_ranges_overlap(&(0..10), &(10..20)));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_bf16_widen_narrow_bit_identical_to_scalar() {
        let all_bf16: Vec<u16> = (0u32..=u16::MAX as u32).map(|b| b as u16).collect();
        for len in [0usize, 1, 7, 8, 15, 16, 65_533, all_bf16.len()] {
            let s = &all_bf16[..len];
            let mut raw_out = vec![std::mem::MaybeUninit::<f32>::uninit(); len];
            let mut quiet_out = vec![std::mem::MaybeUninit::<f32>::uninit(); len];
            unsafe {
                neon_bf16_to_f32_bulk_ptr(s, raw_out.as_mut_ptr().cast::<f32>());
                neon_bf16_to_f32_quieting_bulk_ptr(s, quiet_out.as_mut_ptr().cast::<f32>());
            }
            for (i, &bits) in s.iter().enumerate() {
                let got_raw = unsafe { raw_out[i].assume_init() }.to_bits();
                let want_raw = (bits as u32) << 16;
                assert_eq!(got_raw, want_raw, "raw widen mismatch at {bits:#06x}");

                let got_quiet = unsafe { quiet_out[i].assume_init() }.to_bits();
                let want_quiet = half::bf16::from_bits(bits).to_f32().to_bits();
                assert_eq!(
                    got_quiet, want_quiet,
                    "quieting widen mismatch at {bits:#06x}"
                );
            }
        }

        // Narrow: exhaustive edge cases (ties, subnormals, overflows, ±Inf, sNaN/qNaN) + sweep.
        let mut vals: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(0x0000_0001), // smallest subnormal
            f32::from_bits(0x0000_8000), // subnormal tie to even (0)
            f32::from_bits(0x0001_8000), // subnormal tie to even (2)
            f32::from_bits(0x3F80_7FFF), // just below tie
            f32::from_bits(0x3F80_8000), // exact tie, even lsb -> round down
            f32::from_bits(0x3F80_8001), // just above tie -> round up
            f32::from_bits(0x3F81_8000), // exact tie, odd lsb -> round up
            f32::MAX,
            f32::MIN,
            f32::from_bits(0x7F7F_7FFF), // largest finite bf16
            f32::from_bits(0x7F7F_8000), // tie overflowing to +Inf
            f32::from_bits(0xFF7F_8000), // tie overflowing to -Inf
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7F80_0001), // smallest +sNaN (low-only payload)
            f32::from_bits(0xFF80_0001), // smallest -sNaN (low-only payload)
            f32::from_bits(0x7FA0_1234), // +sNaN with high payload
            f32::from_bits(0x7FC0_0000), // canonical +qNaN
            f32::from_bits(0xFFFF_FFFF), // -qNaN all ones
        ];
        // Deterministic PRNG sweep across all exponents and rounding fractions.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            vals.push(f32::from_bits(state as u32));
        }
        for len in [0usize, 1, 7, 8, 15, 16, vals.len()] {
            let s = &vals[..len];
            let mut out = vec![std::mem::MaybeUninit::<u16>::uninit(); len];
            unsafe { neon_f32_to_bf16_bulk_ptr(s, out.as_mut_ptr().cast::<u16>()) };
            for (i, &v) in s.iter().enumerate() {
                let got = unsafe { out[i].assume_init() };
                let want = half::bf16::from_f32(v).to_bits();
                assert_eq!(
                    got,
                    want,
                    "narrow mismatch at f32 bits {:#010x}: got {got:#06x}, want {want:#06x}",
                    v.to_bits()
                );
            }
        }
    }

    // ── bulk bf16 ⇄ f32 conversion ────────────────────────────────────────

    /// Every one of the 65 536 bf16 bit patterns must widen to exactly what
    /// `half` produces. This is exhaustive, so there is no input it can miss:
    /// all NaN payloads, both infinities, both zeros and every subnormal.
    #[test]
    fn bf16_widen_is_exhaustively_bit_identical_to_half() {
        use crate::kernels::testutil::Owned;
        let src: Vec<u16> = (0..=u16::MAX).collect();
        let n = src.len();
        let tensor = Owned::bf16_bits(&[n], &src);
        let view = tensor.view();
        let got = to_dense_f32_widen("test", &view).unwrap();
        for (i, (&g, &b)) in got.iter().zip(&src).enumerate() {
            let want = half::bf16::from_bits(b).to_f32();
            assert_eq!(
                g.to_bits(),
                want.to_bits(),
                "bits {b:#06x} at {i}: {:#010x} != {:#010x}",
                g.to_bits(),
                want.to_bits()
            );
        }
    }

    /// `widen_bf16_slice_into` is documented as the *raw* shift and has a caller
    /// (`group_query_attention`) that depends on it. Signalling NaN is the only
    /// input where that differs from `half`, so pin it explicitly — otherwise a
    /// later "simplification" to `half::bf16::to_f32` would look harmless.
    #[test]
    fn bf16_raw_widen_keeps_signalling_nan_signalling() {
        let src: Vec<u16> = (0..=u16::MAX).collect();
        let mut got = vec![0.0f32; src.len()];
        widen_bf16_slice_into(&src, &mut got);
        for (&g, &b) in got.iter().zip(&src) {
            assert_eq!(
                g.to_bits(),
                (b as u32) << 16,
                "bits {b:#06x}: raw widen must not alter any bit"
            );
        }
        // And the two contracts really do diverge, on sNaN only.
        assert_ne!(
            f32::from_bits((0x7F81u32) << 16).to_bits(),
            half::bf16::from_bits(0x7F81).to_f32().to_bits()
        );
    }

    /// The narrow direction cannot be swept exhaustively over 2^32 inputs in a
    /// unit test, so cover it three ways: every value that is *exactly* a
    /// rounding tie (the only place the even-rounding rule is observable),
    /// every special value, and a wide deterministic sweep of ordinary ones.
    #[test]
    fn bf16_narrow_is_bit_identical_to_half() {
        let mut src: Vec<f32> = Vec::new();

        // Exact ties: low 16 bits = 0x8000 selects half-way between two bf16.
        // Both parities of the result LSB appear, so round-half-to-even is
        // actually exercised in both directions.
        for hi in (0u32..=0xFFFF).step_by(37) {
            src.push(f32::from_bits((hi << 16) | 0x8000));
        }
        // Just above and just below a tie — must round away from / toward it.
        for hi in (0u32..=0xFFFF).step_by(53) {
            src.push(f32::from_bits((hi << 16) | 0x8001));
            src.push(f32::from_bits((hi << 16) | 0x7FFF));
        }
        // Specials, including NaNs whose payload lives in bits that survive and
        // NaNs whose payload lives only in bits that are discarded.
        src.extend_from_slice(&[
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(0x0000_0001), // smallest subnormal
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x7F7F_FFFF), // max finite: rounds up to +inf in bf16
            f32::from_bits(0xFF7F_FFFF), // rounds down to -inf
            f32::from_bits(0x7F80_0001), // NaN, payload only in discarded bits
            f32::from_bits(0xFF80_0001),
            f32::from_bits(0x7FC0_0000), // quiet NaN
        ]);
        // Ordinary values across many magnitudes.
        let mut state = 0x243F_6A88u32;
        for _ in 0..20_000 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            src.push(f32::from_bits(state));
        }

        let mut got = vec![0u16; src.len()];
        narrow_bf16_slice_into(&src, &mut got);
        for (i, (&g, &v)) in got.iter().zip(&src).enumerate() {
            let want = half::bf16::from_f32(v).to_bits();
            assert_eq!(
                g,
                want,
                "index {i}, input bits {:#010x}: got {g:#06x} want {want:#06x}",
                v.to_bits()
            );
        }
    }

    /// The vector body handles 8 (widen) and 16 (narrow) elements at a time, so
    /// every length class around those strides has to be checked — a tail bug
    /// is invisible at any single convenient length.
    #[test]
    fn bf16_bulk_conversion_handles_every_tail_length() {
        for n in 0..80usize {
            let bits: Vec<u16> = (0..n).map(|i| (i as u16).wrapping_mul(2477)).collect();
            let mut wide = vec![f32::NAN; n];
            widen_bf16_slice_into(&bits, &mut wide);
            for (i, (&w, &b)) in wide.iter().zip(&bits).enumerate() {
                assert_eq!(
                    w.to_bits(),
                    half::bf16::from_bits(b).to_f32().to_bits(),
                    "widen n={n} i={i}"
                );
            }

            let vals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.37 - 7.0).collect();
            let mut narrow = vec![0u16; n];
            narrow_bf16_slice_into(&vals, &mut narrow);
            for (i, (&g, &v)) in narrow.iter().zip(&vals).enumerate() {
                assert_eq!(g, half::bf16::from_f32(v).to_bits(), "narrow n={n} i={i}");
            }
        }
    }

    /// Round-tripping through the tensor-level entry points must agree with the
    /// slice helpers, which is what proves the `to_dense_f32_widen` /
    /// `write_dense_f32_narrow` hooks are wired to the right dtype.
    #[test]
    fn bf16_tensor_round_trip_matches_scalar_reference() {
        use crate::kernels::testutil::Owned;
        let n = 133;
        let vals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.013 - 0.9).collect();
        let src = Owned::bf16(&[n], &vals);
        let view = src.view();
        let widened = to_dense_f32_widen("test", &view).unwrap();
        for (i, (&g, &v)) in widened.iter().zip(&vals).enumerate() {
            assert_eq!(
                g.to_bits(),
                half::bf16::from_f32(v).to_f32().to_bits(),
                "i={i}"
            );
        }

        let mut out = Owned::bf16(&[n], &vec![0.0f32; n]);
        write_dense_f32_narrow("test", &mut out.view_mut(), &widened).unwrap();
        for (i, (&g, &v)) in out.to_u16_bits().iter().zip(widened.iter()).enumerate() {
            assert_eq!(g, half::bf16::from_f32(v).to_bits(), "i={i}");
        }
    }
    #[test]
    fn scalar_narrow_scatter_preserves_storage_bits_and_checks_count_before_writes() {
        use nxrt_ep_api::DevicePtrMut;
        use nxrt_ir::DeviceId;
        let values = [
            -0.,
            f32::from_bits(1),
            f32::from_bits(0x7fc1_2345),
            f32::NEG_INFINITY,
            1.000_488_3,
            -123.75,
        ];
        for dtype in [
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float32,
            DataType::Float64,
        ] {
            let width = dtype.byte_size();
            let mut storage = vec![0xa5u8; 16 * width + 2];
            let mut expected = storage.clone();
            let mut out = TensorMut::new(
                DevicePtrMut(unsafe { storage.as_mut_ptr().add(1).cast() }),
                dtype,
                &[2, 3],
                &[7, -2],
                DeviceId::cpu(),
            )
            .with_byte_offset(4 * width);
            let error = write_dense_f32_narrow("scatter", &mut out, &values[..5]).unwrap_err();
            assert!(error.to_string().contains("6"), "{error}");
            assert_eq!(storage, expected, "short producer must not write any bytes");
            for (i, &v) in values.iter().enumerate() {
                let offset = 1 + (4 + (i / 3) * 7 - (i % 3) * 2) * width;
                if dtype == DataType::Float64 && v.is_nan() {
                    continue;
                }
                let bits = match dtype {
                    DataType::Float16 => half::f16::from_f32(v).to_bits().to_ne_bytes().to_vec(),
                    DataType::BFloat16 => half::bf16::from_f32(v).to_bits().to_ne_bytes().to_vec(),
                    DataType::Float32 => v.to_ne_bytes().to_vec(),
                    DataType::Float64 => f64::from(v).to_ne_bytes().to_vec(),
                    _ => unreachable!(),
                };
                expected[offset..offset + width].copy_from_slice(&bits);
            }
            write_dense_f32_narrow("scatter", &mut out, &values).unwrap();
            if dtype == DataType::Float64 {
                let nan_index = 2usize;
                let nan_offset = 1 + (4 + (nan_index / 3) * 7 - (nan_index % 3) * 2) * width;
                let nan_bytes: [u8; 8] =
                    storage[nan_offset..nan_offset + width].try_into().unwrap();
                assert!(f64::from_ne_bytes(nan_bytes).is_nan());
                expected[nan_offset..nan_offset + width]
                    .copy_from_slice(&storage[nan_offset..nan_offset + width]);
            }
            assert_eq!(storage, expected, "dtype={dtype:?}");
        }
    }

    #[test]
    fn scalar_integer_reader_preserves_offsets_unaligned_storage_and_signed_values() {
        use nxrt_ep_api::DevicePtr;
        use nxrt_ir::{DeviceId, DeviceType};
        // Byte offset is element aligned, while the backing itself is unaligned.
        let mut backing = [0u8; 24];
        for (dtype, bytes, expected) in [
            (DataType::Int32, (-123i32).to_le_bytes().to_vec(), -123i64),
            (DataType::Int64, i64::MIN.to_le_bytes().to_vec(), i64::MIN),
        ] {
            let width = bytes.len();
            backing[1 + width..1 + width * 2].copy_from_slice(&bytes);
            let view = TensorView::new(
                DevicePtr(unsafe { backing.as_ptr().add(1).cast() }),
                dtype,
                &[],
                &[],
                DeviceId::cpu(),
            )
            .with_byte_offset(width);
            assert_eq!(scalar_i64("DFT", "length", &view).unwrap(), expected);
            let mut unified = view;
            unified.device = DeviceId::new(DeviceType::Mlx, 0);
            assert_eq!(
                scalar_i64("STFT", "frame_step", &unified).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn scalar_integer_reader_names_invalid_controls_without_reading_them() {
        use nxrt_ep_api::DevicePtr;
        use nxrt_ir::DeviceId;
        let value = 7i64;
        let valid = TensorView::new(
            DevicePtr((&value as *const i64).cast()),
            DataType::Int64,
            &[],
            &[],
            DeviceId::cpu(),
        );
        let mut rank = valid;
        rank.shape = &[1];
        rank.strides = &[1];
        let mut malformed = valid;
        malformed.strides = &[1];
        let mut device = valid;
        device.device = DeviceId::cuda(0);
        let mut dtype = valid;
        dtype.dtype = DataType::Float64;
        for (view, reason) in [
            (TensorView::absent(DataType::Int64), "absent"),
            (rank, "must be a scalar"),
            (malformed, "scalar view is invalid"),
            (device, "Host scalar"),
            (dtype, "must be int32 or int64"),
        ] {
            let error = scalar_i64("test op", "runtime length", &view)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("test op")
                    && error.contains("runtime length")
                    && error.contains(reason),
                "{error}"
            );
        }
    }
    #[test]
    fn mapped_half_output_checks_alignment_and_live_input_aliases() {
        use nxrt_ep_api::DevicePtrMut;
        use nxrt_ir::DeviceId;
        let values = (0..64).map(|i| i as f32 * 0.25 - 4.).collect::<Vec<_>>();
        let map = |x: &[f32], y: &mut [f32]| {
            for (x, y) in x.iter().zip(y) {
                *y = *x * 2.;
            }
        };
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let narrow = |v: f32| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(v).to_bits()
                } else {
                    half::bf16::from_f32(v).to_bits()
                }
            };
            let mut backing = [0xa5a5u16; 66];
            let pointer = backing.as_mut_ptr().cast::<u8>();
            let mut out = TensorMut::new(
                DevicePtrMut(unsafe { pointer.add(1).cast() }),
                dtype,
                &[64],
                &[1],
                DeviceId::cpu(),
            );
            out.validate().unwrap();
            crate::kernels::simd_activations::write_mapped!("test", &mut out, &values, map)
                .unwrap();
            for (i, &v) in values.iter().enumerate() {
                assert_eq!(
                    unsafe { pointer.add(1 + i * 2).cast::<u16>().read_unaligned() },
                    narrow(v * 2.)
                );
            }
            let bytes = unsafe { std::slice::from_raw_parts(pointer, 132) };
            assert_eq!(bytes[0], 0xa5);
            assert!(bytes[129..].iter().all(|&b| b == 0xa5));
            let mut shared = values.clone();
            let pointer = shared.as_mut_ptr();
            let input = unsafe { std::slice::from_raw_parts(pointer, 64) };
            let mut out = TensorMut::new(
                DevicePtrMut(pointer.cast()),
                dtype,
                &[64],
                &[1],
                DeviceId::cpu(),
            );
            crate::kernels::simd_activations::write_mapped!("test", &mut out, input, map).unwrap();
            for (i, &v) in values.iter().enumerate() {
                assert_eq!(
                    unsafe { pointer.cast::<u16>().add(i).read_unaligned() },
                    narrow(v * 2.)
                );
            }
            assert_eq!(&shared[32..], &values[32..]);
        }

        #[cfg(all(not(miri), any(target_arch = "x86", target_arch = "x86_64")))]
        {
            let n = crate::kernels::simd_activations::NARROW_CHUNK
                + crate::kernels::simd_activations::SIMD_MIN_LEN
                + 1;
            let output_offset = crate::kernels::simd_activations::NARROW_CHUNK;
            let values = (0..n).map(|i| i as f32 * 0.25 - 4.).collect::<Vec<_>>();
            let mut backing = vec![0.0f32; output_offset + n.div_ceil(2)];
            backing[..n].copy_from_slice(&values);
            let pointer = backing.as_mut_ptr();
            // SAFETY: `pointer` addresses at least the first `n` initialized
            // elements. The macro finishes reading them before publication.
            let input = unsafe { std::slice::from_raw_parts(pointer, n) };
            let shape = [n];
            let strides = [1];
            let mut out = TensorMut::new(
                DevicePtrMut(unsafe { pointer.add(output_offset).cast() }),
                DataType::Float16,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let calls = std::sync::Mutex::new(Vec::new());
            crate::kernels::simd_activations::write_mapped!("test", &mut out, input, |x, y| {
                calls.lock().unwrap().push(x.len());
                for (&x, y) in x.iter().zip(y) {
                    *y = x * 2.;
                }
            },)
            .unwrap();
            assert_eq!(
                calls.lock().unwrap().as_slice(),
                &[n],
                "overlap with a later input chunk must use one complete snapshot"
            );
            for (i, &value) in values.iter().enumerate() {
                assert_eq!(
                    unsafe { pointer.add(output_offset).cast::<u16>().add(i).read() },
                    half::f16::from_f32(value * 2.).to_bits()
                );
            }
        }
    }
    #[test]
    fn write_dense_f32_narrow_handles_uninitialized_outputs_and_unaligned_f32() {
        use nxrt_ep_api::DevicePtrMut;
        use nxrt_ir::DeviceId;
        use std::mem::MaybeUninit;

        let values = [0.0f32, -1.5, 3.25, 42.0, -0.125, 1024.0, 0.5, -7.75, 19.5];
        let shape = [values.len()];
        for (dtype, shift) in [
            (DataType::Float32, 0usize),
            (DataType::Float32, 1usize), // unaligned base pointer for contiguous Float32
            (DataType::Float16, 0usize),
            (DataType::BFloat16, 0usize),
        ] {
            let width = dtype.byte_size();
            let total_bytes = values.len() * width;
            let mut raw = vec![MaybeUninit::<u8>::uninit(); total_bytes + shift];
            let base = unsafe { raw.as_mut_ptr().add(shift) };
            let mut out = TensorMut::new(
                DevicePtrMut(base.cast()),
                dtype,
                &shape,
                &[1],
                DeviceId::cpu(),
            );
            write_dense_f32_narrow("uninit-probe", &mut out, &values).unwrap();
            let written: Vec<u8> = raw[shift..shift + total_bytes]
                .iter()
                .map(|b| unsafe { b.assume_init() })
                .collect();
            for (i, &v) in values.iter().enumerate() {
                let slice = &written[i * width..(i + 1) * width];
                match dtype {
                    DataType::Float32 => assert_eq!(slice, v.to_le_bytes()),
                    DataType::Float16 => {
                        assert_eq!(slice, half::f16::from_f32(v).to_le_bytes())
                    }
                    DataType::BFloat16 => {
                        assert_eq!(slice, half::bf16::from_f32(v).to_le_bytes())
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn output_writers_refuse_device_only_storage_before_any_access() {
        use nxrt_ep_api::DevicePtrMut;
        use nxrt_ir::DeviceId;
        let pointer = DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast());
        for dtype in [
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float32,
            DataType::Float64,
        ] {
            let mut out = TensorMut::new(pointer, dtype, &[2], &[1], DeviceId::cuda(0));
            let error = write_dense_f32_narrow("probe", &mut out, &[1., 2.])
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("probe")
                    && error.contains("Host-accessible")
                    && error.contains("transfer"),
                "{error}"
            );
            let called = std::sync::atomic::AtomicBool::new(false);
            let error = crate::kernels::simd_activations::write_mapped!(
                "mapped probe",
                &mut out,
                &[1., 2.],
                |_, _| called.store(true, std::sync::atomic::Ordering::Relaxed),
            )
            .unwrap_err()
            .to_string();
            assert!(!called.load(std::sync::atomic::Ordering::Relaxed));
            assert!(
                error.contains("mapped probe") && error.contains("Host-accessible"),
                "{error}"
            );
        }
        let mut out = TensorMut::new(pointer, DataType::Int32, &[2], &[1], DeviceId::cuda(0));
        assert!(
            write_dense(&mut out, &[1i32, 2])
                .unwrap_err()
                .to_string()
                .contains("Host-accessible")
        );
    }
    #[test]
    fn admitted_storage_copy_preserves_raw_bits_strides_offsets_and_unaligned_origins() {
        fn check<T: NumericElem + Default>(values: &[T]) {
            let bytes = std::mem::size_of_val(values);
            let raw = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), bytes) };
            let mut packed = vec![0xabu8; bytes + 2];
            packed[1..1 + bytes].copy_from_slice(raw);
            let shape = [2, 3];
            for (strides, offset, indices) in [
                ([3, 1], 0, [0, 1, 2, 3, 4, 5]),
                ([1, 2], 0, [0, 2, 4, 1, 3, 5]),
                ([-3, 1], 3, [3, 4, 5, 0, 1, 2]),
            ] {
                let mut view = TensorView::new(
                    nxrt_ep_api::DevicePtr(unsafe { packed.as_ptr().add(1).cast() }),
                    T::DTYPE,
                    &shape,
                    &strides,
                    nxrt_ir::DeviceId::cpu(),
                );
                view.byte_offset = offset * size_of::<T>();
                let mut out = vec![T::default(); 6];
                to_dense_into("storage fixture", &view, &mut out).unwrap();
                let actual =
                    unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<u8>(), bytes) };
                let expected = indices
                    .into_iter()
                    .flat_map(|i| {
                        raw[i * size_of::<T>()..(i + 1) * size_of::<T>()]
                            .iter()
                            .copied()
                    })
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected);
                let allocated = to_dense::<T>(&view).unwrap();
                assert_eq!(
                    unsafe { std::slice::from_raw_parts(allocated.as_ptr().cast::<u8>(), bytes) },
                    actual
                );
            }
            assert_eq!((packed[0], packed[bytes + 1]), (0xab, 0xab));
        }
        check(&[
            f32::from_bits(0x7f801234),
            -0.,
            0.,
            f32::INFINITY,
            f32::MIN_POSITIVE,
            17.,
        ]);
        check(&[
            f64::from_bits(0x7ff0000012345678),
            -0.,
            0.,
            f64::INFINITY,
            f64::MIN_POSITIVE,
            1e100,
        ]);
        check(&[0x7c01, 0x8000, 0, 0x7c00, 1, 0x3c00].map(half::f16::from_bits));
        check(&[0x7f81, 0x8000, 0, 0x7f80, 1, 0x3f80].map(half::bf16::from_bits));
    }
    #[test]
    fn storage_reads_refuse_bad_destinations_geometry_and_device_before_writes() {
        let x = crate::kernels::testutil::Owned::f32(&[2, 3], &[1.; 6]);
        let mut out = [-123.; 6];
        let error = to_dense_into("X snapshot", &x.view(), &mut out[..5]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("X snapshot: storage destination")
        );
        assert_eq!(out, [-123.; 6]);
        for case in 0..5 {
            let mut view = x.view();
            match case {
                0 => view.dtype = DataType::Float64,
                1 => view.strides = &[],
                2 => {
                    view.device = nxrt_ir::DeviceId::cuda(0);
                    view.data = nxrt_ep_api::DevicePtr(4usize as *const _);
                }
                3 => {
                    view.shape = &[0, usize::MAX, 2];
                    view.strides = &[0, 2, 1];
                }
                _ => {
                    view.shape = &[isize::MAX as usize];
                    view.strides = &[1];
                }
            }
            let error = to_dense_into::<f32>("X snapshot", &view, &mut out).unwrap_err();
            assert!(error.to_string().contains("X snapshot"), "{error}");
            assert_eq!(out, [-123.; 6]);
        }
        let mut gpu = x.view();
        gpu.device = nxrt_ir::DeviceId::cuda(0);
        gpu.data = nxrt_ep_api::DevicePtr(4usize as *const _);
        assert!(
            to_dense::<f32>(&gpu)
                .unwrap_err()
                .to_string()
                .contains("Host-accessible")
        );
        let empty = crate::kernels::testutil::Owned::zeros_f32(&[0]);
        to_dense_into::<f32>("empty", &empty.view(), &mut []).unwrap();
        let mut empty_gpu = empty.view();
        empty_gpu.device = nxrt_ir::DeviceId::cuda(0);
        assert!(to_dense_into::<f32>("empty", &empty_gpu, &mut []).is_err());
        let shape = [0];
        let view = TensorView::new(
            nxrt_ep_api::DevicePtr(std::ptr::null()),
            DataType::Float32,
            &shape,
            &[1],
            nxrt_ir::DeviceId::cpu(),
        );
        assert!(to_dense_into::<f32>("empty", &view, &mut []).is_err());
    }
}
