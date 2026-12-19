//! Position planning for an unpadded, single-row decoder using three-axis MRoPE.
//! Inputs are already ordered decoder rows, including any media delimiters in
//! the text spans. This does not tokenize or preprocess media, or admit a model.

use anyhow::{Context, ensure};
use nxrt_preprocess::image::ImageGridPlan;
use std::num::NonZeroUsize;

const AXES: usize = 3;

/// One contiguous span in decoder row order.
#[derive(Clone, Copy, Debug)]
pub enum MropeSpan {
    /// Text tokens, including the model's actual media start/end tokens.
    Text(NonZeroUsize),
    /// One complete projected still image, in raster order of its merged grid.
    /// To split execution inside the image, plan the full span once and slice
    /// each axis of its position IDs. Never replan the remaining image rows.
    StillImage(ImageGridPlan),
    /// Standalone audio with an already resolved, exact projector row count.
    ProjectedAudio(NonZeroUsize),
}

impl MropeSpan {
    fn extents(self) -> (usize, usize) {
        match self {
            Self::Text(count) | Self::ProjectedAudio(count) => (count.get(), count.get()),
            Self::StillImage(grid) => {
                let (width, height) = grid.merged_grid();
                (grid.merged_feature_count(), width.max(height))
            }
        }
    }
}

/// Continuation after an unpadded sequence. KV rows and rotary positions are
/// separate: still images consume one KV row per feature but share coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MropeCursor {
    kv_rows: usize,
    next_rotary: usize,
}

impl MropeCursor {
    pub fn kv_rows(self) -> usize {
        self.kv_rows
    }

    pub fn next_rotary_position(self) -> i64 {
        self.next_rotary as i64
    }

    /// Signed offset added to the unpadded physical cache position for text
    /// continuation. Equivalent to the reference Thinker's RoPE delta.
    pub fn rope_delta(self) -> i64 {
        self.next_rotary_position() - self.kv_rows as i64
    }

    /// Append ordered spans, rejecting the entire append before allocation if
    /// the absolute KV row budget or the INT64 position range would be exceeded.
    pub fn append(
        self,
        spans: &[MropeSpan],
        max_kv_rows: NonZeroUsize,
    ) -> anyhow::Result<MropePositions> {
        self.append_with_admission(spans, max_kv_rows, |_| Ok(()))
    }

    pub(super) fn append_with_admission(
        self,
        spans: &[MropeSpan],
        max_kv_rows: NonZeroUsize,
        admit: impl FnOnce(usize) -> anyhow::Result<()>,
    ) -> anyhow::Result<MropePositions> {
        ensure!(
            !spans.is_empty(),
            "MRoPE position planning needs at least one nonempty decoder span"
        );
        let continuation = spans.iter().enumerate().try_fold(self, |cursor, (index, &span)| {
            let (rows, steps) = span.extents();
            let span_shape = [AXES, 1, rows];
            let kv_rows = cursor.kv_rows.checked_add(rows).with_context(|| {
                format!(
                    "MRoPE span {index} {span:?} with position shape {span_shape:?} overflows the physical decoder row count after {} KV rows; reduce the media or text",
                    cursor.kv_rows,
                )
            })?;
            ensure!(
                kv_rows <= max_kv_rows.get(),
                "MRoPE span {index} {span:?} with position shape {span_shape:?} requires {kv_rows} physical decoder rows, above the {}-row KV budget; reduce the media or text",
                max_kv_rows.get()
            );
            i64::try_from(kv_rows).with_context(|| {
                format!(
                    "MRoPE span {index} {span:?} with position shape {span_shape:?} would exceed INT64 at {kv_rows} physical decoder rows; reduce the media or text",
                )
            })?;
            Ok(MropeCursor {
                kv_rows,
                // Every span advances at most as many rotary positions as KV rows.
                next_rotary: cursor.next_rotary + steps,
            })
        })?;
        admit(continuation.kv_rows)?;
        let rows = continuation.kv_rows - self.kv_rows;
        let shape = [AXES, 1, rows];
        let elements = rows.checked_mul(AXES).with_context(|| {
            format!("MRoPE position tensor shape {shape:?} for {} spans exceeds addressable memory; reduce the media or text", spans.len())
        })?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(elements).with_context(|| {
            format!(
                "allocate MRoPE position tensor shape {shape:?} ({elements} INT64 coordinates across {} spans); reduce the media or text or free Host memory",
                spans.len(),
            )
        })?;
        ids.resize(elements, 0);
        let (temporal, spatial) = ids.split_at_mut(rows);
        let (height, width) = spatial.split_at_mut(rows);
        let mut rotary = self.next_rotary;
        let mut row = 0;
        for &span in spans {
            let (count, steps) = span.extents();
            let image_width = match span {
                MropeSpan::StillImage(grid) => Some(grid.merged_grid().0),
                MropeSpan::Text(_) | MropeSpan::ProjectedAudio(_) => None,
            };
            for offset in 0..count {
                let [t, h, w] = match image_width {
                    Some(columns) => [rotary, rotary + offset / columns, rotary + offset % columns],
                    None => [rotary + offset; AXES],
                };
                temporal[row] = t as i64;
                height[row] = h as i64;
                width[row] = w as i64;
                row += 1;
            }
            rotary += steps;
        }

        Ok(MropePositions {
            ids,
            shape,
            continuation,
        })
    }
}

/// Axis-major INT64 position IDs ordered `[temporal, height, width]`, with
/// shape `[3, 1, decoder_rows]`. No unused fourth GGML lane is emitted.
pub struct MropePositions {
    ids: Vec<i64>,
    shape: [usize; 3],
    continuation: MropeCursor,
}

impl MropePositions {
    pub fn ids(&self) -> &[i64] {
        &self.ids
    }

    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }

    pub fn continuation(&self) -> MropeCursor {
        self.continuation
    }

    /// Admit a complete cold prefill against the actual splice inventory and
    /// the maximum text continuation that may execute after it. This accepts
    /// only a planner-owned tape and continuation, not a caller's seed tensor.
    pub(crate) fn admit_prefill(
        &self,
        lexical_rows: usize,
        feature_rows: usize,
        continuation_rows: usize,
        context: NonZeroUsize,
    ) -> anyhow::Result<()> {
        let rows = lexical_rows
            .checked_add(feature_rows)
            .context("MRoPE text plus projected feature rows exceed addressable context; use less text or a smaller image")?;
        ensure!(
            self.shape[2] == rows && self.continuation.kv_rows == rows,
            "MRoPE cold prefill splice has {rows} rows ({lexical_rows} text + {feature_rows} projected features), but the admitted tape and physical continuation have {} and {} rows; bind the matching complete image span",
            self.shape[2],
            self.continuation.kv_rows
        );
        let rotary = self.continuation.next_rotary_position();
        ensure!(
            i64::try_from(continuation_rows)
                .ok()
                .and_then(|count| rotary.checked_add(count))
                .is_some(),
            "MRoPE rotary continuation from {rotary} with {continuation_rows} text rows exceeds INT64; request fewer output tokens"
        );
        ensure!(
            rows.checked_add(continuation_rows)
                .is_some_and(|total| total <= context.get()),
            "MRoPE prefill {rows} and continuation {continuation_rows} exceed the {}-row physical context; use less text or a smaller image",
            context.get()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    fn image(pixels: (u32, u32)) -> MropeSpan {
        MropeSpan::StillImage(ImageGridPlan::from_resized_dimensions(pixels, 14, 2).unwrap())
    }

    #[test]
    fn row_admission_runs_before_position_tape_sizing() {
        let rows = count(usize::MAX / 2);
        let result =
            MropeCursor::default().append_with_admission(&[MropeSpan::Text(rows)], rows, |total| {
                assert_eq!(total, rows.get());
                anyhow::bail!("KV budget rejects this otherwise in-context request");
            });
        let Err(error) = result else {
            panic!("failed admission must not materialize the tape");
        };
        assert!(error.to_string().contains("KV budget"));
    }

    fn assert_reference(
        spans: &[MropeSpan],
        axes: [&[i64]; 3],
        delta: i64,
        continuation: [i64; 3],
    ) {
        let rows = axes[0].len();
        let budget = count(rows + continuation.len());
        let prefix = MropeCursor::default().append(spans, budget).unwrap();
        assert_eq!(prefix.shape(), [3, 1, rows]);
        assert_eq!(prefix.ids(), axes.concat());
        let cursor = prefix.continuation();
        assert_eq!(cursor.kv_rows(), rows);
        assert_eq!(cursor.rope_delta(), delta);
        assert_eq!(cursor.next_rotary_position(), continuation[0]);
        let suffix = cursor
            .append(&[MropeSpan::Text(count(continuation.len()))], budget)
            .unwrap();
        assert_eq!(suffix.shape(), [3, 1, 3]);
        assert_eq!(suffix.ids(), continuation.repeat(3));
        assert_eq!(suffix.continuation().rope_delta(), delta);
    }

    // Exact CPU get_rope_index vectors from Transformers 51f94ea06d19 and the
    // original Qwen2.5-Omni-3B config f75b40e3da20. The standalone audio spans
    // have two rows at 7 mel frames and one row at 6, after the reference pool.
    #[test]
    fn mrope_mixed_media_matches_original_thinker_axes_and_continuation() {
        assert_reference(
            &[
                MropeSpan::Text(count(3)),
                image((112, 84)),
                MropeSpan::Text(count(2)),
                MropeSpan::ProjectedAudio(count(2)),
                MropeSpan::Text(count(2)),
            ],
            [
                &[
                    0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 7, 8, 9, 10, 11, 12,
                ],
                &[
                    0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 7, 8, 9, 10, 11, 12,
                ],
                &[
                    0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                ],
            ],
            -8,
            [13, 14, 15],
        );
        assert_reference(
            &[
                MropeSpan::Text(count(1)),
                MropeSpan::ProjectedAudio(count(1)),
                MropeSpan::Text(count(3)),
                image((56, 140)),
                MropeSpan::Text(count(3)),
            ],
            [
                &[0, 1, 2, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 10, 11, 12],
                &[0, 1, 2, 3, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 11, 12],
                &[0, 1, 2, 3, 4, 5, 6, 5, 6, 5, 6, 5, 6, 5, 6, 10, 11, 12],
            ],
            -5,
            [13, 14, 15],
        );
    }

    #[test]
    fn mrope_text_and_standalone_audio_match_linear_reference() {
        assert_reference(
            &[MropeSpan::Text(count(4))],
            [&[0, 1, 2, 3]; 3],
            0,
            [4, 5, 6],
        );
        assert_reference(
            &[
                MropeSpan::Text(count(2)),
                MropeSpan::ProjectedAudio(count(2)),
                MropeSpan::Text(count(2)),
            ],
            [&[0, 1, 2, 3, 4, 5]; 3],
            0,
            [6, 7, 8],
        );
    }

    #[test]
    fn mrope_span_boundary_append_matches_one_shot_with_two_images() {
        let spans = [
            MropeSpan::Text(count(3)),
            image((112, 84)),
            MropeSpan::Text(count(2)),
            MropeSpan::ProjectedAudio(count(2)),
            MropeSpan::Text(count(2)),
            MropeSpan::Text(count(1)),
            image((56, 140)),
            MropeSpan::Text(count(2)),
        ];
        let budget = count(34);
        let start = MropeCursor::default();
        let whole = start.append(&spans, budget).unwrap();
        let prefix = start.append(&spans[..5], budget).unwrap();
        assert_eq!(prefix.continuation().kv_rows(), 21);
        assert_eq!(prefix.continuation().next_rotary_position(), 13);
        let suffix = prefix.continuation().append(&spans[5..], budget).unwrap();
        assert_eq!(suffix.shape(), [3, 1, 13]);
        assert_eq!(
            suffix.ids()[1],
            14,
            "second image starts after its BOS at the rotary cursor"
        );
        let stitched: Vec<_> = prefix
            .ids()
            .chunks_exact(21)
            .zip(suffix.ids().chunks_exact(13))
            .flat_map(|(before, after)| before.iter().chain(after).copied())
            .collect();
        assert_eq!(whole.ids(), stitched);
        assert_eq!(whole.continuation(), suffix.continuation());
        assert_eq!(whole.continuation().kv_rows(), 34);
        assert_eq!(whole.continuation().next_rotary_position(), 21);
    }

    #[test]
    fn mrope_continuation_admits_physical_rows_not_rotary_positions() {
        let prefix = MropeCursor::default()
            .append(&[image((112, 84))], count(12))
            .unwrap();
        let cursor = prefix.continuation();
        assert_eq!(cursor.kv_rows(), 12);
        assert_eq!(cursor.next_rotary_position(), 4);
        let Err(error) = cursor.append(&[MropeSpan::Text(count(1))], count(12)) else {
            panic!("rotary position 4 does not make room for a thirteenth KV row");
        };
        assert!(
            error.to_string().contains("13 physical decoder rows"),
            "{error}"
        );
        let Err(error) = cursor.append(&[MropeSpan::Text(count(usize::MAX))], count(13)) else {
            panic!("physical row overflow must fail before building position IDs");
        };
        let detail = error.to_string();
        assert!(
            detail.contains("span 0 Text") && detail.contains(&format!("[3, 1, {}]", usize::MAX)),
            "{error:#}"
        );
        assert!(cursor.append(&[], count(13)).is_err());
        let recovered = cursor
            .append(&[MropeSpan::Text(count(1))], count(13))
            .unwrap();
        assert_eq!(recovered.ids(), [4, 4, 4]);
        assert_eq!(recovered.continuation().kv_rows(), 13);
    }
}
