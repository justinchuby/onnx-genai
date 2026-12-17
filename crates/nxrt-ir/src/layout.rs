//! Physical strided layout on tensor values (see `docs/architecture/ORT2.md` §5).
//!
//! Unlike upstream ONNX / `onnx-ir`, every [`crate::Value`] carries a
//! [`TensorLayout`]. This lets optimization passes track non-contiguous
//! (transposed / broadcast) layouts and eliminate copies at EP boundaries.

use crate::error::IrError;

/// Rejected geometry before an element-offset range can be represented.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ViewElementRangeError {
    #[error(
        "view rank mismatch: shape has {shape_rank} dimensions but strides has {stride_rank}; supply one element stride per dimension"
    )]
    RankMismatch {
        shape_rank: usize,
        stride_rank: usize,
    },
    #[error(
        "view element range overflows signed 128-bit arithmetic at axis {axis} (dimension {dimension}, stride {stride}); reduce the shape or stride extent"
    )]
    Overflow {
        axis: usize,
        dimension: usize,
        stride: i64,
    },
}

/// Inclusive element offsets relative to a view's origin. This proves geometry
/// only, not allocation bounds, element width, initialization or lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewElementRange {
    minimum: i128,
    maximum: i128,
}
impl ViewElementRange {
    /// Empty shapes address no elements, even with otherwise huge extents.
    /// Rank is checked first. All products and sums are checked before narrowing.
    #[inline]
    pub fn new(shape: &[usize], strides: &[i64]) -> Result<Option<Self>, ViewElementRangeError> {
        if shape.len() != strides.len() {
            return Err(ViewElementRangeError::RankMismatch {
                shape_rank: shape.len(),
                stride_rank: strides.len(),
            });
        }
        if shape.contains(&0) {
            return Ok(None);
        }
        let mut result = Self {
            minimum: 0,
            maximum: 0,
        };
        for (axis, (&dimension, &stride)) in shape.iter().zip(strides).enumerate() {
            let error = || ViewElementRangeError::Overflow {
                axis,
                dimension,
                stride,
            };
            let extent = ((dimension - 1) as i128)
                .checked_mul(i128::from(stride))
                .ok_or_else(error)?;
            let bound = if extent < 0 {
                &mut result.minimum
            } else {
                &mut result.maximum
            };
            *bound = bound.checked_add(extent).ok_or_else(error)?;
        }
        Ok(Some(result))
    }
    pub const fn minimum(self) -> i128 {
        self.minimum
    }
    pub const fn maximum(self) -> i128 {
        self.maximum
    }
}

/// A checked contiguous suffix-stride plan borrowing immutable geometry.
/// This owns no buffer. Construction validates before callers resize/publish
/// their reused storage; writing cannot rediscover arithmetic failure.
pub struct ContiguousStridePlan<'a> {
    shape: &'a [usize],
}
impl<'a> ContiguousStridePlan<'a> {
    pub fn new(shape: &'a [usize]) -> Result<Self, IrError> {
        let mut stride = 1u64;
        for axis in (0..shape.len().saturating_sub(1)).rev() {
            let dimension = shape[axis + 1] as u64;
            stride = stride.checked_mul(dimension).filter(|&n| n <= i64::MAX as u64)
                .ok_or_else(|| IrError::InvalidLayout { shape: shape.to_vec(), reason: format!("contiguous axis {axis} needs suffix product {stride} * {dimension}, exceeding i64::MAX; reduce trailing dimensions") })?;
        }
        Ok(Self { shape })
    }
    /// Fill a complete existing buffer. A wrong rank is rejected before writes.
    pub fn write(&self, out: &mut [i64]) -> Result<(), IrError> {
        if out.len() != self.shape.len() {
            return Err(IrError::InvalidLayout {
                shape: self.shape.to_vec(),
                reason: format!(
                    "stride buffer has rank {}, expected {}; resize it before filling",
                    out.len(),
                    self.shape.len()
                ),
            });
        }
        let mut stride = 1u64;
        for axis in (0..self.shape.len()).rev() {
            out[axis] = stride as i64;
            if axis != 0 {
                stride *= self.shape[axis] as u64;
            }
        }
        Ok(())
    }
}

/// Compute row-major strides. Only stored suffix strides must fit i64; total
/// element/byte admission is separate. No wrapped or saturated stride is emitted.
pub fn compute_contiguous_strides(shape: &[usize]) -> Result<Vec<i64>, IrError> {
    let plan = ContiguousStridePlan::new(shape)?;
    let mut strides = vec![0; shape.len()];
    plan.write(&mut strides)?;
    Ok(strides)
}

/// Whether `strides` describe a row-major contiguous layout for `shape`.
pub fn is_contiguous(shape: &[usize], strides: &[i64]) -> bool {
    if shape.len() != strides.len() {
        return false;
    }
    contiguous_relations::<false>(shape, strides)
}

/// Compare only strides that actually exist, never an unused final element
/// total. Density's shortcut additionally requires positive extents; the general
/// density rule below deliberately preserves its distinct empty-layout answers.
#[inline]
fn contiguous_relations<const NONEMPTY: bool>(shape: &[usize], strides: &[i64]) -> bool {
    let mut expected = 1u64;
    for i in (0..shape.len()).rev() {
        if (NONEMPTY && shape[i] == 0) || u64::try_from(strides[i]) != Ok(expected) {
            return false;
        }
        if i != 0 {
            let Some(next) = expected.checked_mul(shape[i] as u64) else {
                return false;
            };
            expected = next;
        }
    }
    true
}

/// Whether a tensor with `shape` and `strides` is **dense**: it occupies a
/// contiguous block of memory (no holes, no overlaps) even though the logical
/// axis order may differ from row-major. This is exactly the condition under
/// which a per-element unary op can process the backing buffer wholesale —
/// every element lives at a unique offset in `[0, numel)` and the operation
/// is order-independent.
///
/// Formally: when dimensions are sorted by ascending absolute stride, each
/// stride must equal the product of all preceding dimensions' sizes. Dimensions
/// of size 0 or 1 are ignored (their stride is unconstrained because they
/// contribute no extent).
///
/// This is strictly weaker than [`is_contiguous`]: every contiguous tensor is
/// dense, but a column-major or NHWC-permuted tensor is dense without being
/// row-major contiguous.
pub fn is_dense(shape: &[usize], strides: &[i64]) -> bool {
    if shape.len() != strides.len() {
        return false;
    }
    // `is_dense` runs once per operand per node on the dispatch path. Collecting
    // into a `Vec` to inspect a handful of numbers put a heap allocation there:
    // perf sampling of a 100-node elementwise chain attributed 5.25% of this
    // EP's dispatch time to this function and the `Vec` it built, against 3%
    // for the arithmetic the whole graph exists to do.
    //
    // Rank <= 8 covers every tensor ONNX produces in practice, so those pairs
    // live on the stack. Higher ranks keep the heap path rather than impose a
    // limit the type system does not have. Both paths hand the same slice to
    // the same routine, so there is one implementation of the predicate.
    // Row-major contiguous with every extent non-empty is the overwhelmingly
    // common case on the dispatch path: every tensor ORT hands this EP is
    // contiguous, and the strides the plugin builds for it are built *as*
    // contiguous by `contiguous_strides`. The fact is therefore proven twice
    // per operand -- once by construction, and once here by re-deriving it
    // through a filter, a copy and a sort.
    //
    // Proving it the cheap way first is exact rather than heuristic: under
    // these conditions the tensor occupies `[0, numel)` with no holes, which is
    // the definition below. A `false` decides nothing and falls through to the
    // general path, so this can only ever save work, never change an answer.
    //
    // The zero-extent test is load-bearing and not defensive. `[2, 0]` with
    // strides `[0, 1]` satisfies the contiguity recurrence -- the accumulator
    // is multiplied by 0 and every later stride matches 0 -- while the general
    // path calls it *not* dense, because dimension 2 has stride 0 and no size-1
    // exemption. `is_contiguous` alone is therefore the wrong predicate to
    // shortcut with, which the differential test against the reference
    // implementation caught immediately.
    if contiguous_relations::<true>(shape, strides) {
        return true;
    }
    const INLINE_RANK: usize = 8;
    let nontrivial = |(&d, &s): (&usize, &i64)| (s.unsigned_abs(), d);
    if shape.len() <= INLINE_RANK {
        let mut pairs = [(0u64, 0usize); INLINE_RANK];
        let mut len = 0;
        for pair in shape
            .iter()
            .zip(strides)
            .filter(|&(&d, _)| d > 1)
            .map(nontrivial)
        {
            pairs[len] = pair;
            len += 1;
        }
        dense_extents(&mut pairs[..len])
    } else {
        let mut pairs: Vec<(u64, usize)> = shape
            .iter()
            .zip(strides)
            .filter(|&(&d, _)| d > 1)
            .map(nontrivial)
            .collect();
        dense_extents(&mut pairs)
    }
}

/// The density predicate over the non-trivial `(abs_stride, size)` extents.
///
/// Sorts `pairs` in place by ascending stride, so the caller owns the storage
/// and `is_dense` can keep it on the stack for ordinary ranks.
fn dense_extents(pairs: &mut [(u64, usize)]) -> bool {
    if pairs.is_empty() {
        return true; // scalar or all-ones shape
    }
    // Sort by stride ascending.
    pairs.sort_unstable_by_key(|&(s, _)| s);
    // The smallest stride must be 1 (element-adjacent). The loop below would
    // reject this case too, on its first iteration, since `expected_stride`
    // starts at 1 -- mutation testing confirms removing this branch changes no
    // result. It is kept as the statement of intent the loop obscures.
    if pairs[0].0 != 1 {
        return false;
    }
    // Each subsequent stride must equal the product of all preceding sizes.
    let mut expected_stride = 1u64;
    for (index, &(stride, size)) in pairs.iter().enumerate() {
        if stride != expected_stride {
            return false;
        }
        if index + 1 != pairs.len() {
            let Some(next) = expected_stride.checked_mul(size as u64) else {
                return false;
            };
            expected_stride = next;
        }
    }
    true
}

/// Compute the output shape of a numpy-style broadcast of `a` and `b`.
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>, IrError> {
    let max_ndim = a.len().max(b.len());
    let mut result = Vec::with_capacity(max_ndim);
    for i in 0..max_ndim {
        let da = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
        let db = if i < b.len() { b[b.len() - 1 - i] } else { 1 };
        if da == db || db == 1 {
            result.push(da);
        } else if da == 1 {
            result.push(db);
        } else {
            return Err(IrError::BroadcastIncompatible {
                a: a.to_vec(),
                b: b.to_vec(),
            });
        }
    }
    result.reverse();
    Ok(result)
}

/// Memory-format hint used to pick vectorized kernels.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum MemoryFormat {
    /// Standard row-major.
    #[default]
    Contiguous,
    /// NHWC channels-last.
    ChannelsLast,
    /// Blocked/tiled format with the given block width (e.g. 16 for VNNI/AMX).
    Blocked(usize),
    /// An arbitrary strided layout that matches none of the named formats.
    Custom,
}

/// First-class strided layout for a value.
///
/// `strides == None` means "contiguous row-major for the value's shape"; this
/// is the common case and avoids materializing strides for every value.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorLayout {
    /// Physical strides in **elements**. `None` == contiguous row-major.
    pub strides: Option<Vec<i64>>,
    /// Memory-format hint.
    pub format: MemoryFormat,
    /// Required alignment in bytes for the backing allocation.
    pub alignment: usize,
}

/// Default alignment (bytes) — 64 covers AVX-512 / cache-line requirements.
pub const DEFAULT_ALIGNMENT: usize = 64;

impl Default for TensorLayout {
    fn default() -> Self {
        Self {
            strides: None,
            format: MemoryFormat::Contiguous,
            alignment: DEFAULT_ALIGNMENT,
        }
    }
}

impl TensorLayout {
    /// A contiguous row-major layout (strides implied by shape).
    pub fn contiguous() -> Self {
        Self::default()
    }

    /// A layout with explicit strides (marked [`MemoryFormat::Custom`]).
    pub fn strided(strides: Vec<i64>) -> Self {
        Self {
            strides: Some(strides),
            format: MemoryFormat::Custom,
            alignment: DEFAULT_ALIGNMENT,
        }
    }

    /// Whether this layout is contiguous row-major for `shape`.
    pub fn is_contiguous(&self, shape: &[usize]) -> bool {
        match &self.strides {
            None => true,
            Some(s) => is_contiguous(shape, s),
        }
    }

    /// The strides for `shape` under this layout, materializing the implied
    /// contiguous strides when `strides == None`.
    pub fn resolved_strides(&self, shape: &[usize]) -> Result<Vec<i64>, IrError> {
        match &self.strides {
            Some(strides) if strides.len() == shape.len() => Ok(strides.clone()),
            Some(strides) => Err(IrError::InvalidLayout {
                shape: shape.to_vec(),
                reason: format!(
                    "explicit strides have rank {}, expected {}",
                    strides.len(),
                    shape.len()
                ),
            }),
            None => compute_contiguous_strides(shape),
        }
    }

    /// Reorder axes without copying data (a lazy transpose).
    pub fn transpose(&self, shape: &[usize], perm: &[usize]) -> Result<Self, IrError> {
        if perm.len() != shape.len()
            || perm
                .iter()
                .enumerate()
                .any(|(i, &p)| p >= shape.len() || perm[..i].contains(&p))
        {
            return Err(IrError::InvalidLayout {
                shape: shape.to_vec(),
                reason: format!("axis permutation {perm:?} must contain every axis exactly once"),
            });
        }
        let base = self.resolved_strides(shape)?;
        let strides = perm.iter().map(|&p| base[p]).collect();
        Ok(Self {
            strides: Some(strides),
            format: MemoryFormat::Custom,
            alignment: self.alignment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pre-optimisation `is_contiguous`, verbatim, as a differential
    /// oracle -- it materialised the full stride vector and compared slices.
    fn is_contiguous_reference(shape: &[usize], strides: &[i64]) -> bool {
        strides
            == compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides")
                .as_slice()
    }

    /// The allocation-free walk must agree with the materialise-and-compare
    /// version on every input. Falsifier — accumulate the product in the wrong
    /// direction, drop the length check, or use `shape[i + 1]` instead of
    /// `shape[i]` when advancing, and this disagrees.
    #[test]
    fn contiguous_walk_agrees_with_the_materialising_implementation() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = |bound: u64| -> u64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % bound
        };

        let mut agreed_true = 0usize;
        for rank in 0..=6usize {
            for _ in 0..500 {
                let shape: Vec<usize> = (0..rank).map(|_| next(4) as usize).collect();
                let strides: Vec<i64> = match next(3) {
                    // Exactly contiguous, so the accepting arm is exercised.
                    0 => compute_contiguous_strides(&shape)
                        .expect("fixture shape has representable contiguous strides"),
                    // Contiguous with one axis disturbed, the near-miss case.
                    1 => {
                        let mut s = compute_contiguous_strides(&shape)
                            .expect("fixture shape has representable contiguous strides");
                        if !s.is_empty() {
                            let i = next(s.len() as u64) as usize;
                            s[i] += next(3) as i64 - 1;
                        }
                        s
                    }
                    _ => (0..rank).map(|_| next(9) as i64 - 4).collect(),
                };
                let got = is_contiguous(&shape, &strides);
                if got && !shape.is_empty() {
                    agreed_true += 1;
                }
                assert_eq!(
                    got,
                    is_contiguous_reference(&shape, &strides),
                    "disagreement for shape {shape:?} strides {strides:?}"
                );

                // Ragged lengths must be rejected identically.
                let mut long = strides.clone();
                long.push(1);
                assert_eq!(
                    is_contiguous(&shape, &long),
                    is_contiguous_reference(&shape, &long),
                    "disagreement for shape {shape:?} strides {long:?}"
                );
            }
        }
        assert!(
            agreed_true > 100,
            "the corpus never reached the accepting arm on a non-empty shape \
             (only {agreed_true} cases), so it proved nothing"
        );
    }

    /// The pre-optimisation `is_dense`, verbatim, as a differential oracle.
    ///
    /// Kept deliberately naive and heap-based: its whole value is that it was
    /// not written by the same edit as the version under test, so a mistake in
    /// the inline-storage path cannot hide behind a matching mistake here.
    fn is_dense_reference(shape: &[usize], strides: &[i64]) -> bool {
        if shape.len() != strides.len() {
            return false;
        }
        let mut pairs: Vec<(i64, usize)> = shape
            .iter()
            .zip(strides)
            .filter(|&(&d, _)| d > 1)
            .map(|(&d, &s)| (s.unsigned_abs() as i64, d))
            .collect();
        if pairs.is_empty() {
            return true;
        }
        pairs.sort_unstable_by_key(|&(s, _)| s);
        if pairs[0].0 != 1 {
            return false;
        }
        let mut expected_stride: i64 = 1;
        for &(stride, size) in &pairs {
            if stride != expected_stride {
                return false;
            }
            expected_stride *= size as i64;
        }
        true
    }

    /// Every rank the inline path serves, plus the ranks that spill to the
    /// heap, must agree with the original implementation on every case --
    /// dense, non-dense, permuted, zero-sized, negative-strided and
    /// mismatched-length. Falsifier — change `INLINE_RANK`, drop the `d > 1`
    /// filter, or forget to truncate the inline array to `len`, and the two
    /// implementations disagree here.
    /// The contiguity shortcut in [`is_dense`] must reject zero extents.
    ///
    /// `[2, 0]` with strides `[0, 1]` satisfies the row-major contiguity
    /// recurrence -- the accumulator hits 0 at the empty axis and every stride
    /// below it matches 0 -- but it is **not** dense: dimension 2 has stride 0.
    /// Shortcutting on `is_contiguous` alone returns `true` here and disagrees
    /// with the reference. Found by the differential test, pinned here so the
    /// specific case survives any future rewrite of the generator.
    #[test]
    fn the_contiguity_shortcut_rejects_zero_extents() {
        assert!(is_contiguous(&[2, 0], &[0, 1]), "premise of this test");
        assert!(!is_dense(&[2, 0], &[0, 1]));
        assert_eq!(
            is_dense(&[2, 0], &[0, 1]),
            is_dense_reference(&[2, 0], &[0, 1])
        );

        // An empty tensor whose layout *is* dense still answers true, via the
        // empty-extents exit rather than the shortcut.
        assert!(is_dense(&[0], &[1]));
        assert!(is_dense(&[0, 3], &[3, 1]));
    }

    /// The shortcut must not fire for a layout that is dense but not row-major
    /// -- those still have to reach the sort. A negative stride is dense by the
    /// absolute-stride rule and is exactly such a case.
    #[test]
    fn the_contiguity_shortcut_does_not_shadow_the_general_path() {
        // Column-major: dense, not contiguous.
        assert!(!is_contiguous(&[4, 3], &[1, 4]));
        assert!(is_dense(&[4, 3], &[1, 4]));
        // Negative innermost stride: dense under the absolute-stride rule.
        assert!(is_dense(&[2, 3], &[3, -1]));
        assert_eq!(
            is_dense(&[2, 3], &[3, -1]),
            is_dense_reference(&[2, 3], &[3, -1])
        );
        // Rank above INLINE_RANK still agrees.
        let shape = [2usize, 1, 2, 1, 2, 1, 2, 1, 2, 2];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        assert!(is_dense(&shape, &strides));
        assert_eq!(
            is_dense(&shape, &strides),
            is_dense_reference(&shape, &strides)
        );
    }

    #[test]
    fn inline_storage_agrees_with_the_original_implementation() {
        // Deterministic pseudo-random cases: a fixed LCG so a failure is
        // reproducible from the printed inputs alone.
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = |bound: u64| -> u64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % bound
        };

        let mut checked_dense = 0usize;
        // Ranks 0..=10 straddle INLINE_RANK (8) in both directions.
        for rank in 0..=10usize {
            for _ in 0..400 {
                let shape: Vec<usize> = (0..rank).map(|_| next(4) as usize).collect();
                // Mix genuinely contiguous layouts (so the dense arm is
                // actually exercised, not just the early rejections) with
                // arbitrary ones.
                let strides: Vec<i64> = if next(2) == 0 {
                    compute_contiguous_strides(&shape)
                        .expect("fixture shape has representable contiguous strides")
                } else {
                    (0..rank)
                        .map(|_| next(9) as i64 - 4) // includes 0 and negatives
                        .collect()
                };
                let got = is_dense(&shape, &strides);
                // Count only cases that actually reached the sort-and-product
                // logic. A shape that is empty or all-ones returns `true` from
                // the empty-extents early exit without exercising anything, so
                // counting those would let this guard be satisfied by rank 0
                // alone and assert nothing about the arm it names.
                if got && shape.iter().any(|&d| d > 1) {
                    checked_dense += 1;
                }
                assert_eq!(
                    got,
                    is_dense_reference(&shape, &strides),
                    "disagreement for shape {shape:?} strides {strides:?}"
                );

                // Dropping a stride makes this a length mismatch for every
                // rank but 0, where both sides see two empty slices.
                let mut short = strides.clone();
                short.pop();
                assert_eq!(
                    is_dense(&shape, &short),
                    is_dense_reference(&shape, &short),
                    "disagreement for shape {shape:?} strides {short:?}"
                );
            }
        }
        assert!(
            checked_dense > 100,
            "the corpus degenerated into rejections and trivial shapes; it proved \
             nothing about the sort-and-product arm (only {checked_dense} dense \
             cases with a dimension above 1)"
        );
    }

    /// A rank of exactly `INLINE_RANK` with every dimension non-trivial is the
    /// one input that fills the stack array completely, so `pairs[..len]` and
    /// the whole array coincide and the truncation is a no-op. Pin it
    /// deterministically rather than relying on the random corpus to land on
    /// it, and cover dense-but-not-row-major while here.
    #[test]
    fn a_completely_full_inline_array_is_handled() {
        let shape = [2usize; 8];
        assert_eq!(shape.len(), 8, "this test must fill the inline array");

        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        assert!(is_dense(&shape, &strides));
        assert!(is_dense_reference(&shape, &strides));

        // Dense without being row-major contiguous: reverse the axis order.
        let mut permuted: Vec<i64> = strides.clone();
        permuted.reverse();
        assert!(!is_contiguous(&shape, &permuted));
        assert_eq!(
            is_dense(&shape, &permuted),
            is_dense_reference(&shape, &permuted)
        );
        assert!(is_dense(&shape, &permuted));

        // One stride off by one is a hole, and must be rejected.
        let mut holed = strides.clone();
        holed[0] += 1;
        assert!(!is_dense(&shape, &holed));
        assert!(!is_dense_reference(&shape, &holed));
    }

    /// The heap fallback must still be reachable and correct: a rank above
    /// `INLINE_RANK` cannot fit the stack array.
    #[test]
    fn ranks_above_the_inline_bound_use_the_heap_path_correctly() {
        let shape = [2usize, 2, 2, 2, 2, 2, 2, 2, 2];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        assert!(shape.len() > 8, "this test must exercise the fallback");
        assert!(is_dense(&shape, &strides));
        assert!(is_dense_reference(&shape, &strides));

        let mut broken = strides.clone();
        broken[0] += 1;
        assert!(!is_dense(&shape, &broken));
        assert!(!is_dense_reference(&shape, &broken));
    }

    #[test]
    fn contiguous_strides_row_major() {
        assert_eq!(
            compute_contiguous_strides(&[2, 3, 4])
                .expect("fixture shape has representable contiguous strides"),
            vec![12, 4, 1]
        );
        assert_eq!(
            compute_contiguous_strides(&[5])
                .expect("fixture shape has representable contiguous strides"),
            vec![1]
        );
        assert_eq!(
            compute_contiguous_strides(&[])
                .expect("fixture shape has representable contiguous strides"),
            Vec::<i64>::new()
        );
    }

    #[test]
    fn is_contiguous_check() {
        assert!(is_contiguous(&[2, 3], &[3, 1]));
        assert!(!is_contiguous(&[2, 3], &[1, 2]));
    }

    #[test]
    fn broadcast_basic() {
        assert_eq!(broadcast_shapes(&[3, 1], &[1, 4]).unwrap(), vec![3, 4]);
        assert_eq!(broadcast_shapes(&[5], &[3, 5]).unwrap(), vec![3, 5]);
        assert_eq!(broadcast_shapes(&[], &[2, 2]).unwrap(), vec![2, 2]);
    }

    #[test]
    fn broadcast_incompatible() {
        assert!(matches!(
            broadcast_shapes(&[3], &[4]),
            Err(IrError::BroadcastIncompatible { .. })
        ));
    }

    #[test]
    fn transpose_swaps_strides() {
        let l = TensorLayout::contiguous();
        let t = l
            .transpose(&[2, 3], &[1, 0])
            .expect("fixture permutation is valid");
        // contiguous [2,3] -> strides [3,1]; transposed -> [1,3]
        assert_eq!(t.strides, Some(vec![1, 3]));
        assert!(!t.is_contiguous(&[3, 2]));
    }
}

#[cfg(test)]
mod geometry_regression {
    use super::*;
    use crate::DataType;
    #[test]
    fn empty_counts_ignore_the_position_of_zero_after_large_prefixes() {
        for shape in [
            vec![usize::MAX, 2, 0],
            vec![0, usize::MAX, 2],
            vec![usize::MAX, 0, 2],
        ] {
            assert_eq!(crate::checked_numel(&shape), Some(0), "{shape:?}");
            assert_eq!(
                crate::checked_expected_bytes(DataType::Float64, &shape),
                Some(0)
            );
        }
        assert_eq!(crate::checked_numel(&[]), Some(1));
        assert_eq!(crate::checked_numel(&[usize::MAX, 2]), None);
    }
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn contiguous_relations_do_not_need_an_i64_element_total() {
        let large = 1usize << 62;
        assert!(is_contiguous(&[2, large], &[large as i64, 1]));
        assert!(is_contiguous(&[usize::MAX], &[1]));
        assert_eq!(
            crate::checked_expected_bytes(DataType::Uint4, &[2, large]),
            Some(large)
        );
        assert!(!is_contiguous(&[0, large, 4], &[0, 4, 1]));
        assert!(!is_contiguous(&[2, usize::MAX], &[-1, 1]));
    }
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn density_uses_unsigned_stride_magnitude_without_a_final_total() {
        let large = 1usize << 62;
        assert!(is_dense(&[2, large], &[large as i64, 1]));
        assert!(is_dense(&[2, large], &[-(large as i64), -1]));
        assert!(is_dense(&[3, large], &[-(large as i64), 1]));
        // Density describes stride relations; count admission is separate.
        assert!(is_dense(&[1usize << 63, 2], &[1, i64::MIN]));
        assert_eq!(crate::checked_numel(&[1usize << 63, 2]), None);
        assert!(!is_dense(&[2, 2], &[i64::MIN, 1]));
        assert!(!is_dense(&[2, 2], &[i64::MAX, 1]));
    }
}

#[cfg(test)]
mod fallible_stride_tests {
    use super::*;
    #[test]
    fn only_stored_suffixes_need_signed_capacity() {
        assert_eq!(compute_contiguous_strides(&[]).unwrap(), Vec::<i64>::new());
        assert_eq!(compute_contiguous_strides(&[usize::MAX]).unwrap(), [1]);
        assert_eq!(
            compute_contiguous_strides(&[usize::MAX, 2]).unwrap(),
            [2, 1]
        );
        assert_eq!(
            compute_contiguous_strides(&[usize::MAX, 2, 0]).unwrap(),
            [0, 0, 1]
        );
        assert_eq!(compute_contiguous_strides(&[2, 0, 3]).unwrap(), [0, 3, 1]);
    }
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn unrepresentable_suffixes_are_errors_even_for_empty_tensors() {
        for shape in [
            vec![0, usize::MAX, 2],
            vec![0, 1usize << 62, 4],
            vec![1, (i64::MAX as usize) + 1],
        ] {
            let error = compute_contiguous_strides(&shape).unwrap_err().to_string();
            assert!(
                error.contains("axis 0")
                    && error.contains("suffix product")
                    && error.contains("reduce trailing"),
                "{error}"
            );
        }
        assert_eq!(
            compute_contiguous_strides(&[2, 1usize << 62]).unwrap(),
            [1i64 << 62, 1]
        );
    }
    #[test]
    fn validated_plan_writes_existing_storage_without_partial_rank_failure() {
        let plan = ContiguousStridePlan::new(&[2, 3, 4]).unwrap();
        let mut wrong = [123i64; 4];
        assert!(
            plan.write(&mut wrong)
                .unwrap_err()
                .to_string()
                .contains("rank 4")
        );
        assert_eq!(wrong, [123; 4]);
        let mut output = [0; 3];
        plan.write(&mut output).unwrap();
        assert_eq!(output, [12, 4, 1]);
        output.fill(99);
        plan.write(&mut output).unwrap();
        assert_eq!(output, [12, 4, 1]);
    }
    #[test]
    fn layout_resolution_and_transpose_reject_bad_rank_and_permutations() {
        assert!(
            TensorLayout::strided(vec![1])
                .resolved_strides(&[2, 3])
                .is_err()
        );
        for perm in [vec![0], vec![0, 0], vec![0, 2]] {
            assert!(
                TensorLayout::contiguous()
                    .transpose(&[2, 3], &perm)
                    .unwrap_err()
                    .to_string()
                    .contains("permutation")
            );
        }
        let value = TensorLayout::contiguous()
            .transpose(&[2, 3], &[1, 0])
            .unwrap();
        assert_eq!(value.resolved_strides(&[3, 2]).unwrap(), [1, 3]);
    }
}

#[cfg(test)]
mod element_range_tests {
    use super::*;

    #[test]
    fn negative_broadcast_and_scalar_geometry_preserve_exact_offsets() {
        let reversed = ViewElementRange::new(&[4], &[-1]).unwrap().unwrap();
        assert_eq!((reversed.minimum(), reversed.maximum()), (-3, 0));
        let broadcast = ViewElementRange::new(&[2, 3], &[0, 1]).unwrap().unwrap();
        assert_eq!((broadcast.minimum(), broadcast.maximum()), (0, 2));
        let scalar = ViewElementRange::new(&[], &[]).unwrap().unwrap();
        assert_eq!((scalar.minimum(), scalar.maximum()), (0, 0));
    }
    #[test]
    fn empty_geometry_precedes_extent_arithmetic_but_not_rank_validation() {
        assert_eq!(
            ViewElementRange::new(&[usize::MAX, usize::MAX, 0], &[i64::MIN; 3]),
            Ok(None)
        );
        assert!(matches!(
            ViewElementRange::new(&[0, 3], &[1]),
            Err(ViewElementRangeError::RankMismatch {
                shape_rank: 2,
                stride_rank: 1
            })
        ));
    }
    #[test]
    fn products_and_sums_above_i64_are_preserved_without_wrapping() {
        let product = ViewElementRange::new(&[3], &[i64::MAX]).unwrap().unwrap();
        let sum = ViewElementRange::new(&[2, 2], &[i64::MAX; 2])
            .unwrap()
            .unwrap();
        assert_eq!(product.maximum(), 2 * i128::from(i64::MAX));
        assert_eq!(sum.maximum(), product.maximum());
        assert_eq!(product.minimum(), 0);
    }
    #[test]
    fn dimensions_above_i64_and_i128_accumulation_overflow_are_explicit() {
        if usize::BITS > 32 {
            let range = ViewElementRange::new(&[usize::MAX], &[1]).unwrap().unwrap();
            assert_eq!(range.maximum(), (usize::MAX - 1) as i128);
            for stride in [i64::MIN, i64::MAX] {
                let error = ViewElementRange::new(&[usize::MAX; 3], &[stride; 3]).unwrap_err();
                assert!(matches!(error, ViewElementRangeError::Overflow { .. }));
                assert!(
                    error
                        .to_string()
                        .contains("reduce the shape or stride extent")
                );
            }
        }
    }
}
