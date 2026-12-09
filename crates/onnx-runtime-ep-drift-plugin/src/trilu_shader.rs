//! Bit-preserving triangular masking over Drift's integer word buffers.

use std::ptr::NonNull;

use onnx_runtime_ep_api::{EpError, Result};

use crate::region::builder::{self, Api};

pub(super) fn compile(
    api: &Api,
    [matrices, rows, columns]: [i32; 3],
    width: usize,
    upper: bool,
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let invalid = || {
        EpError::KernelFailed("ML Drift Trilu requires nonempty matrices representable as 1-, 2-, 4-, 8- or 16-byte elements".into())
    };
    let elements = matrices
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(columns))
        .filter(|&n| n > 0 && n <= i32::MAX - 3)
        .filter(|_| matrices > 0 && rows > 0 && columns > 0 && matches!(width, 1 | 2 | 4 | 8 | 16))
        .ok_or_else(invalid)?;
    let words = (elements as i64 * width as i64 + 3) / 4;
    if words > i64::from(i32::MAX - 3) {
        return Err(invalid());
    }
    let (shape, source) = if width == 4 {
        ([1, 1, matrices * rows, columns], WORD_ALIGNED)
    } else {
        ([1, 1, 1, words as i32], PACKED)
    };
    let source = source
        .replace("MATRIX_ROWS", &rows.to_string())
        .replace("MATRIX_COLUMNS", &columns.to_string())
        .replace("UPPER_FLAG", if upper { "1" } else { "0" })
        .replace("ELEMENT_COUNT", &elements.to_string())
        .replace("ELEMENTS_PER_WORD", &(4 / width).max(1).to_string())
        .replace("WORDS_PER_ELEMENT", &(width / 4).max(1).to_string())
        .replace("ELEMENT_BITS", &(width * 8).min(32).to_string());
    builder::word_shader(
        api,
        [(c"input", shape), (c"diagonal", [1; 4])],
        shape,
        &source,
    )
}

const WORD_ALIGNED: &str = r#"
MAIN_FUNCTION($0) {
  int matrix_row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (matrix_row >= args.output.Width() || slice >= args.output.Slices()) {
    return;
  }
  int row = matrix_row % MATRIX_ROWS;
  int k = args.diagonal.Read(0, 0, 0).x;
  int difference = slice * 4 - row;
  int4 words = args.input.Read(matrix_row, 0, slice);
  bool upper = UPPER_FLAG != 0;
  if ((upper && difference < k) || (!upper && difference > k)) {
    words.x = 0;
  }
  if ((upper && difference + 1 < k) || (!upper && difference + 1 > k)) {
    words.y = 0;
  }
  if ((upper && difference + 2 < k) || (!upper && difference + 2 > k)) {
    words.z = 0;
  }
  if ((upper && difference + 3 < k) || (!upper && difference + 3 > k)) {
    words.w = 0;
  }
  args.output.Write(words, matrix_row, 0, slice);
}
"#;

const PACKED: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int4 in_words = args.input.Read(0, 0, slice);
  int4 out_words = args.output::zero_value;
  int k = args.diagonal.Read(0, 0, 0).x;
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    uint mask = 0u;
    for (int part = 0; part < ELEMENTS_PER_WORD; ++part) {
      int element = (word / WORDS_PER_ELEMENT) * ELEMENTS_PER_WORD + part;
      if (element >= ELEMENT_COUNT) continue;
      int row = (element / MATRIX_COLUMNS) % MATRIX_ROWS;
      int column = element % MATRIX_COLUMNS;
      int difference = column - row;
      bool keep = UPPER_FLAG != 0 ? difference >= k : difference <= k;
      if (keep) {
        if (ELEMENT_BITS == 32) {
          mask = 0xffffffffu;
        } else {
          uint bits = ucl::Convert<uint>(ELEMENT_BITS);
          uint shift = ucl::Convert<uint>(part * ELEMENT_BITS);
          mask |= ((1u << bits) - 1u) << shift;
        }
      }
    }
    uint bits = ucl::Reinterpret<int, uint>(in_words[lane]);
    out_words[lane] = ucl::Reinterpret<uint, int>(bits & mask);
  }
  args.output.Write(out_words, 0, 0, slice);
}
"#;
