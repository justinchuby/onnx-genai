//! FP32 row gather for dynamic and immutable embedding tables.

use std::ptr::NonNull;

use onnx_runtime_ep_api::Result;

use super::region::builder::{Api, Builder};

pub(super) fn compile(
    api: &Api,
    rows: i32,
    columns: i32,
    count: i32,
    constant: Option<&[f32]>,
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let mut builder = Builder::new(api)?;
    let shape = [1, 1, rows, columns];
    let table = match constant {
        Some(data) => builder.float_constant(shape, data)?,
        None => builder.float_input(shape)?,
    };
    let indices = builder.word_input([1, 1, 1, count])?;
    let result = builder.named_shader(
        [(c"table", table), (c"indices", indices)],
        [1, 1, count, columns],
        r#"
MAIN_FUNCTION($0) {
  int column = ucl::GetGlobalId<2>();
  int index = ucl::GetGlobalId<0>();
  if (column >= args.output.Slices() || index >= args.output.Width()) return;
  int row = args.indices.Read(0, 0, index / 4)[index % 4];
  args.output.Write(args.table.Read(row, 0, column), index, 0, column);
}
"#,
    )?;
    builder.finish(&[result])
}
