use super::{
    Result,
    builder::{Builder, Reduction, Scalar, Tensor, Value},
    invalid,
};

pub(super) fn emit(
    builder: &mut Builder,
    counts: &Value,
    ranks: &Value,
    count_shape: &[usize],
    rank_shape: &[usize],
    output: Tensor,
) -> Result<Value> {
    let fail = || {
        invalid(
            "rank lookup requires nonempty INT64 [batch,length] counts and matching [batch,ranks]",
        )
    };
    let ([batch, length], [rank_batch, queries]) = (count_shape, rank_shape) else {
        return Err(fail());
    };
    let count = |shape: &[usize]| {
        onnx_runtime_ir::checked_numel(shape)
            .filter(|&size| (1..=(i32::MAX - 3) as usize / 2).contains(&size))
            .map(|size| size as i32)
            .ok_or_else(fail)
    };
    if batch != rank_batch {
        return Err(fail());
    }
    let count_words = count(count_shape)? * 2;
    let rank_words = count(rank_shape)? * 2;
    let counts = builder.reshape(counts, [1, 1, 1, count_words])?;
    let ranks = builder.reshape(ranks, [1, 1, 1, rank_words])?;

    // Mark adjacent inversions in parallel, then reduce once per batch.
    // Arbitrary count rows retain the histogram's semantics.
    let flags = Tensor::new([1, 1, *batch as i32, *length as i32], Scalar::F32)?;
    let bounds = ORDER_CHECK.replace("ROW_LENGTH", &length.to_string());
    // SAFETY: each flag reads only its entry and the previous entry in its row.
    let sorted = unsafe {
        builder.shader(
            &bounds,
            &[(c"counts", &counts)],
            &[(c"output", flags)],
            None,
            None,
        )
    }?;
    let sorted = builder.reduce(Reduction::Max, &sorted[0], 1 << 3)?;

    let grid = crate::region::builder::word_grid(rank_words as usize);
    let lookup = LOOKUP
        .replace("GRID_X", &grid[0].to_string())
        .replace("GRID_Y", &grid[1].to_string())
        .replace("ROW_LENGTH", &length.to_string())
        .replace("ROW_RANKS", &queries.to_string());
    // SAFETY: search entries are bounded by ROW_LENGTH and only logical ranks
    // covered by the exactly sized flat output are processed.
    let result = unsafe {
        builder.shader(
            &lookup,
            &[
                (c"counts", &counts),
                (c"ranks", &ranks),
                (c"unsorted", &sorted),
            ],
            &[(c"output", Tensor::new([1, 1, 1, rank_words], Scalar::I32)?)],
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    builder.reshape(&result[0], output.shape())
}

const ORDER_CHECK: &str = r#"
MAIN_FUNCTION($0) {
  int batch = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (batch >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 flags = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= ROW_LENGTH) break;
    if (index == 0) continue;
    int word = (batch * ROW_LENGTH + index) * 2;
    int previous = word - 2;
    int4 a = args.counts.Read(0, 0, previous / 4);
    int4 b = args.counts.Read(0, 0, word / 4);
    int ah = a[previous % 4 + 1];
    int bh = b[word % 4 + 1];
    uint al = ucl::Reinterpret<int, uint>(a[previous % 4]);
    uint bl = ucl::Reinterpret<int, uint>(b[word % 4]);
    flags[lane] = (ah > bh || (ah == bh && al > bl)) ? 1.0f : 0.0f;
  }
  args.output.Write(flags, batch, 0, slice);
}
"#;

const LOOKUP: &str = r#"
MAIN_FUNCTION($0) {
  int slice = (ucl::GetGlobalId<2>() * GRID_Y + ucl::GetGlobalId<1>()) * GRID_X + ucl::GetGlobalId<0>();
  if (slice >= args.output.Slices()) return;
  int4 ranks = args.ranks.Read(0, 0, slice);
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; lane += 2) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) break;
    int batch = word / 2 / ROW_RANKS;
    int target_high = ranks[lane + 1];
    uint target_low = ucl::Reinterpret<int, uint>(ranks[lane]);
    bool unsorted = args.unsorted.Read(batch, 0, 0).x != 0.0f;
    int first = 0;
    int last = ROW_LENGTH;
    int total = 0;
    for (int step = 0; step < ROW_LENGTH && (unsorted || first < last); ++step) {
      int index = unsorted ? step : first + (last - first) / 2;
      int entry = (batch * ROW_LENGTH + index) * 2;
      int4 words = args.counts.Read(0, 0, entry / 4);
      int high = words[entry % 4 + 1];
      uint low = ucl::Reinterpret<int, uint>(words[entry % 4]);
      bool fits = high < target_high || (high == target_high && low <= target_low);
      if (unsorted) {
        total += fits ? 1 : 0;
      } else if (fits) {
        first = index + 1;
      } else {
        last = index;
      }
    }
    result[lane] = unsorted ? total : first;
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
