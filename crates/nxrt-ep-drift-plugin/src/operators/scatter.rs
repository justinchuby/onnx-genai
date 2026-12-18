use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{
    DataType, Node, Shape, checked_numel, compute_contiguous_strides,
    scatter::{ScatterReduction, validate_nd_index_type},
};

use super::{
    Backend, DeviceGraph, diagnostic, normalize_indices, region::builder::word_shader,
    words_per_element,
};

enum Indexing {
    Cache {
        batch: usize,
        prefix: usize,
        capacity: usize,
        sequence: usize,
        inner: usize,
        circular: bool,
    },
    Elements {
        axis: usize,
        update_steps: Vec<i64>,
    },
    Tuples {
        depth: usize,
        count: usize,
        slice_len: usize,
        opset: u64,
    },
}

pub(super) fn is_scatter_elements(node: &Node, opset: u64) -> bool {
    node.is_default_domain() && node.op_type == "ScatterElements" && opset >= 11
}

pub(crate) fn is_tensor_scatter(node: &Node, opset: u64) -> bool {
    node.is_default_domain() && node.op_type == "TensorScatter" && opset >= 24
}

pub(crate) fn tensor_scatter_axis_mode(node: &Node, rank: usize) -> Option<(usize, bool)> {
    if node
        .attributes
        .keys()
        .any(|attr| !matches!(attr.as_str(), "axis" | "mode"))
    {
        return None;
    }
    let raw_axis = match node.attr("axis") {
        Some(axis) => axis.as_int()?,
        None => -2,
    };
    let circular = match node.attr("mode") {
        None => false,
        Some(mode) => match mode.as_str()? {
            "linear" => false,
            "circular" => true,
            _ => return None,
        },
    };
    let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], rank).ok()?[0];
    if axis == 0 {
        return None;
    }
    Some((axis, circular))
}

pub(crate) fn elements_axis(node: &Node, rank: usize) -> Option<usize> {
    let raw_axis = match node.attr("axis") {
        Some(axis) => axis.as_int()?,
        None => 0,
    };
    Some(nxrt_ir::squeeze::normalize_axes(&[raw_axis], rank).ok()?[0])
}

pub(super) fn supports_elements(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    dtypes: &[DataType],
) -> bool {
    let ([source, indices, updates], [data, DataType::Int32 | DataType::Int64, update]) =
        (shapes, dtypes)
    else {
        return false;
    };
    if data != update
        || !matches!(node.inputs(), [Some(_), Some(_), Some(_)])
        || !matches!(node.outputs(), [Some(_)])
        || node
            .attributes
            .keys()
            .any(|attr| !matches!(attr.as_str(), "axis" | "reduction"))
        || source.len() != indices.len()
        || indices.len() != updates.len()
    {
        return false;
    }
    let Some(axis) = elements_axis(node, source.len()) else {
        return false;
    };
    let width = ScatterReduction::parse(node, opset)
        .ok()
        .and_then(|reduction| scatter_word_width(reduction, *data));
    let Some(width) = width else {
        return false;
    };
    let fits = |shape: &Shape| {
        shape
            .iter()
            .filter_map(|dim| dim.as_static())
            .try_fold(width as usize, |words, extent| {
                words
                    .checked_mul(extent)
                    .filter(|&words| words <= (i32::MAX - 3) as usize)
            })
            .is_some()
    };
    indices
        .iter()
        .zip(updates)
        .all(|(i, u)| i.as_static().zip(u.as_static()).is_none_or(|(i, u)| i == u))
        && source.iter().zip(indices).enumerate().all(|(dim, (s, i))| {
            dim == axis || s.as_static().zip(i.as_static()).is_none_or(|(s, i)| i <= s)
        })
        && fits(source)
        && fits(updates)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_checked(
    graph: &mut crate::drift::builder::Builder,
    node: &Node,
    opset: u64,
    inputs: &[crate::drift::builder::Value],
    shapes: &[Vec<usize>],
    dtype: DataType,
    output: crate::drift::builder::Tensor,
    report_invalid: bool,
    narrow_updates: bool,
) -> Result<(
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

    let invalid = || {
        EpError::KernelFailed("Drift ScatterElements requires matching nonempty FP32, INT64 or aligned packed half data and updates, INT64 indices, a valid axis, and bounded geometry".into())
    };
    let ([data, indices, updates], [shape, index_shape, update_shape]) = (inputs, shapes) else {
        return Err(invalid());
    };
    let axis = elements_axis(node, shape.len()).ok_or_else(invalid)?;
    if shape.len() != index_shape.len()
        || index_shape.len() != update_shape.len()
        || index_shape
            .iter()
            .zip(update_shape)
            .any(|(&i, &u)| i != 1 && i != u)
        || shape
            .iter()
            .zip(update_shape)
            .enumerate()
            .any(|(dim, (&extent, &index))| dim != axis && index > extent)
        || node
            .attributes
            .keys()
            .any(|attr| !matches!(attr.as_str(), "axis" | "reduction"))
    {
        return Err(invalid());
    }
    let reduction = ScatterReduction::parse(node, opset)
        .map_err(|error| EpError::KernelFailed(error.to_string()))?;
    let packed_half = matches!(dtype, DataType::Float16 | DataType::BFloat16);
    let packed_fp8 = dtype == DataType::Float8E4M3FN;
    let packed_narrow = packed_half || packed_fp8;
    let packed_shapes;
    let (shape, update_shape) = if packed_narrow {
        let align = if packed_fp8 { 16 } else { 8 };
        let divisor = if packed_fp8 { 4 } else { 2 };
        if reduction != ScatterReduction::None
            || axis + 1 == shape.len()
            || shape.last() != update_shape.last()
            || !shape
                .last()
                .is_some_and(|&n| n > 0 && n.is_multiple_of(align))
            || index_shape.last() != Some(&1)
        {
            return Err(EpError::KernelFailed(
                "packed narrow ScatterElements requires overwrite with a shared index per aligned row".into(),
            ));
        }
        packed_shapes = [shape, update_shape].map(|logical| {
            let mut words = logical.clone();
            *words.last_mut().expect("validated channel axis") /= divisor;
            words
        });
        (&packed_shapes[0], &packed_shapes[1])
    } else {
        (shape, update_shape)
    };
    let (word_width, scalar, ty) = match dtype {
        DataType::Float32 => (1, Scalar::F32, "float4"),
        DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN => (1, Scalar::I32, "int4"),
        DataType::Int64 => (2, Scalar::I32, "int4"),
        _ => return Err(invalid()),
    };
    // A channel-broadcast index selects the same destination for all four
    // words of an aligned FP32 slice.
    let aligned_update = (dtype == DataType::Float32 || packed_narrow)
        && axis + 1 < shape.len()
        && shape
            .last()
            .is_some_and(|channels| channels.is_multiple_of(4))
        && shape.last() == update_shape.last()
        && index_shape.last() == Some(&1);
    let vector_update = aligned_update && reduction == ScatterReduction::None;
    let single_vector_add =
        aligned_update && dtype == DataType::Float32 && reduction == ScatterReduction::Add;
    let update = match (dtype, reduction) {
        (
            DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN,
            ScatterReduction::None,
        ) if vector_update => "result = args.values.Read(0, 0, element / 4);".to_owned(),
        (DataType::Float32, ScatterReduction::None) => {
            "result[lane] = args.values.Read(0, 0, element / 4)[element % 4];".to_owned()
        }
        (DataType::Float32, ScatterReduction::Add) => {
            "result[lane] += args.values.Read(0, 0, element / 4)[element % 4];".to_owned()
        }
        (DataType::Float32, ScatterReduction::Mul) => {
            "result[lane] *= args.values.Read(0, 0, element / 4)[element % 4];".to_owned()
        }
        (DataType::Int64, ScatterReduction::None) => [
            READ_INT64_UPDATE,
            "result[lane] = update[low_lane]; result[lane + 1] = update[low_lane + 1];",
        ]
        .concat(),
        (DataType::Int64, ScatterReduction::Add) => [READ_INT64_UPDATE, ADD_INT64_UPDATE].concat(),
        _ => {
            return Err(EpError::KernelFailed(format!(
                "whole-graph ScatterElements reduction is unsupported for {dtype:?}; use none or add for INT64, or none, add or mul for FP32"
            )));
        }
    };
    let source_shape = super::bhwc(shape).ok_or_else(invalid)?;
    let index_wire = super::bhwc(index_shape).ok_or_else(invalid)?;
    let update_wire = super::bhwc(update_shape).ok_or_else(invalid)?;
    let axis = axis + 4 - shape.len();
    let extent = source_shape[axis];
    let length = update_wire[axis];
    let count = |shape: &[usize], limit| {
        checked_numel(shape)
            .filter(|&n| n > 0 && n <= limit)
            .map(|n| n as i32)
            .ok_or_else(invalid)
    };
    let output_count = count(shape, (i32::MAX - 3) as usize / word_width as usize)?;
    let index_count = count(index_shape, (i32::MAX - 3) as usize / 2)?;
    let update_count = count(update_shape, (i32::MAX - 3) as usize / word_width as usize)?;
    let flat = Tensor::new([1, 1, 1, output_count * word_width], scalar)?;
    let stride_words = source_shape[axis + 1..].iter().product::<i32>() * word_width;
    if (vector_update || single_vector_add)
        && index_count == 1
        && length == 1
        && shape
            .iter()
            .zip(update_shape)
            .enumerate()
            .all(|(dim, (extent, updates))| dim + 4 - shape.len() == axis || extent == updates)
    {
        let data = graph.reshape(data, flat.shape())?;
        let indices = graph.reshape(indices, [1, 1, 1, 2])?;
        let update_width = if narrow_updates {
            let factor = if dtype == DataType::Float8E4M3FN {
                4
            } else {
                2
            };
            update_count
                .checked_mul(factor)
                .filter(|&n| n <= i32::MAX - 3)
                .ok_or_else(invalid)?
        } else {
            update_count
        };
        let stored_updates = updates.storage_view()?;
        let grouped_updates = match stored_updates.shape() {
            [1, 1, rows, channels]
                if rows > 1
                    && channels > 0
                    && channels % 4 == 0
                    && rows.checked_mul(channels) == Some(update_width) =>
            {
                Some(channels / 4)
            }
            _ => None,
        };
        let updates = if grouped_updates.is_some() {
            stored_updates
        } else {
            graph.reshape(updates, [1, 1, 1, update_width])?
        };
        let read_replacement = if narrow_updates {
            let (base, factor) = match dtype {
                DataType::Float16 => (crate::region::word_cast_shader::pack_f16_scatter_slice(), 2),
                DataType::Float8E4M3FN => (
                    crate::region::word_cast_shader::pack_f8e4m3_scatter_slice(),
                    4,
                ),
                _ => return Err(invalid()),
            };
            if let Some(row_slices) = grouped_updates {
                base.replace(
                    &format!("args.values.Read(0, 0, {factor} * source_slice + index / 4)[index % 4]"),
                    &format!(
                        "args.values.Read(({factor} * source_slice + index / 4) / {row_slices}, 0, ({factor} * source_slice + index / 4) % {row_slices})[index % 4]"
                    ),
                )
            } else {
                base
            }
        } else if single_vector_add {
            if let Some(row_slices) = grouped_updates {
                format!(
                    "replacement = args.data.Read(0, 0, slice) + args.values.Read(source_slice / {row_slices}, 0, source_slice % {row_slices});"
                )
            } else {
                "replacement = args.data.Read(0, 0, slice) + args.values.Read(0, 0, source_slice);"
                    .to_owned()
            }
        } else if let Some(row_slices) = grouped_updates {
            format!(
                "replacement = args.values.Read(source_slice / {row_slices}, 0, source_slice % {row_slices});"
            )
        } else {
            "replacement = args.values.Read(0, 0, source_slice);".to_owned()
        };
        let grid = super::region::builder::word_grid(output_count as usize);
        let [gx, gy, _] = grid;
        let stride = stride_words / 4;
        let write_status = if report_invalid {
            "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
        } else {
            ""
        };
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  int4 index = args.indices.Read(0, 0, 0);
  int selected = index.x;
  bool valid = index.y == (selected < 0 ? -1 : 0)
      && selected >= -{extent} && selected < {extent};
  if (valid && selected < 0) selected += {extent};
  {ty} replacement;
  if (valid && (slice / {stride}) % {extent} == selected) {{
    int row = slice / ({stride} * {extent});
    int source_slice = row * {stride} + slice % {stride};
    {read_replacement}
  }} else {{
    replacement = args.data.Read(0, 0, slice);
  }}
  args.output.Write(replacement, 0, 0, slice);
  {write_status}
}}
"#
        );
        let mut outputs = vec![(c"output", flat)];
        if report_invalid {
            outputs.push((c"failed", Tensor::new([1, 1, 1, 1], Scalar::F32)?));
        }
        // SAFETY: every invocation owns one aligned output slice. The
        // replacement read removes exactly the indexed axis from that slice.
        let mut values = unsafe {
            graph.shader(
                &shader,
                &[
                    (c"data", &data),
                    (c"indices", &indices),
                    (c"values", &updates),
                ],
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?;
        let failed = values.pop_if(|_| report_invalid);
        return Ok((graph.reshape(&values[0], output.shape())?, failed));
    }
    if narrow_updates {
        return Err(invalid());
    }
    // Multi-row shared-1D-index fast path: replace O(extent * length) per-slice
    // linear index scans with a single-workgroup O(extent + length) inverse map
    // `(last_i, count, first_i)` + O(1) gather-scatter (with exact sequential
    // fallback only for target slots with duplicate `Add` hits).
    if (vector_update || single_vector_add)
        && length > 1
        && index_count == length
        && index_wire[axis] == length
        && stride_words % 4 == 0
        && extent < i32::MAX - 3
        && shape
            .iter()
            .zip(update_shape)
            .enumerate()
            .all(|(dim, (ext, upd))| dim + 4 - shape.len() == axis || ext == upd)
        && graph.supports_x_workgroup(256)?
    {
        let data = graph.reshape(data, flat.shape())?;
        let indices = graph.reshape(indices, [1, 1, 1, index_count * 2])?;
        let updates = graph.reshape(updates, [1, 1, 1, update_count * word_width])?;
        let inv_shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  device atomic_int* inv = reinterpret_cast<device atomic_int*>(args.inv.GetHandle());
  for (int t = local; t < {extent}; t += 256) {{
    int base = args.inv.GetAddress(t, 0, 0) * 4;
    atomic_store_explicit(&inv[base + 0], -1, memory_order_relaxed);
    atomic_store_explicit(&inv[base + 1], 0, memory_order_relaxed);
    atomic_store_explicit(&inv[base + 2], {length}, memory_order_relaxed);
    atomic_store_explicit(&inv[base + 3], 0, memory_order_relaxed);
  }}
  if (local == 0) {{
    int fbase = args.inv.GetAddress({extent}, 0, 0) * 4;
    atomic_store_explicit(&inv[fbase + 0], 0, memory_order_relaxed);
    atomic_store_explicit(&inv[fbase + 1], 0, memory_order_relaxed);
    atomic_store_explicit(&inv[fbase + 2], 0, memory_order_relaxed);
    atomic_store_explicit(&inv[fbase + 3], 0, memory_order_relaxed);
  }}
  threadgroup_barrier(mem_flags::mem_device);
  int fbase = args.inv.GetAddress({extent}, 0, 0) * 4;
  for (int i = local; i < {length}; i += 256) {{
    int packed = i * 2;
    int4 idx = args.indices.Read(0, 0, packed / 4);
    int sel = idx[packed % 4];
    int hi = idx[(packed + 1) % 4];
    bool valid = (hi == (sel < 0 ? -1 : 0)) && (sel >= -{extent}) && (sel < {extent});
    if (!valid) {{
      atomic_fetch_or_explicit(&inv[fbase + 0], 1, memory_order_relaxed);
    }} else {{
      if (sel < 0) sel += {extent};
      int base = args.inv.GetAddress(sel, 0, 0) * 4;
      atomic_fetch_max_explicit(&inv[base + 0], i, memory_order_relaxed);
      atomic_fetch_add_explicit(&inv[base + 1], 1, memory_order_relaxed);
      atomic_fetch_min_explicit(&inv[base + 2], i, memory_order_relaxed);
    }}
  }}
  threadgroup_barrier(mem_flags::mem_device);
}}
"#
        );
        // SAFETY: `inv` has `extent + 1` int4 slots (`0..extent` for targets, `extent` for
        // out-of-bounds flag); a single 256-thread workgroup initializes and fills it with
        // device-scope barriers before the scatter shader reads it.
        let inv = unsafe {
            graph.shader(
                &inv_shader,
                &[(c"indices", &indices)],
                &[(c"inv", Tensor::new([1, 1, extent + 1, 4], Scalar::I32)?)],
                Some([256, 1, 1]),
                Some([256, 1, 1]),
            )
        }?[0]
            .clone();

        let grid = super::region::builder::word_grid(output_count as usize);
        let [gx, gy, _] = grid;
        let stride = stride_words / 4;
        let write_status = if report_invalid {
            format!(
                "if (slice == 0) {{ args.failed.Write(float4(args.inv.Read({extent}, 0, 0).x != 0 ? 1.0f : 0.0f), 0, 0, 0); }}"
            )
        } else {
            String::new()
        };
        let body = if vector_update {
            format!(
                r#"
  {ty} result;
  if (info.x >= 0) {{
    int outer = slice / ({stride} * {extent});
    int src_slice = outer * ({stride} * {length}) + info.x * {stride} + slice % {stride};
    result = args.values.Read(0, 0, src_slice);
  }} else {{
    result = args.data.Read(0, 0, slice);
  }}
"#
            )
        } else {
            format!(
                r#"
  {ty} result = args.data.Read(0, 0, slice);
  if (info.y == 1) {{
    int outer = slice / ({stride} * {extent});
    int src_slice = outer * ({stride} * {length}) + info.x * {stride} + slice % {stride};
    result += args.values.Read(0, 0, src_slice);
  }} else if (info.y > 1) {{
    int outer = slice / ({stride} * {extent});
    int inner = slice % {stride};
    for (int i = info.z; i <= info.x; ++i) {{
      int packed = i * 2;
      int4 idx = args.indices.Read(0, 0, packed / 4);
      int sel = idx[packed % 4];
      int hi = idx[(packed + 1) % 4];
      if (hi == (sel < 0 ? -1 : 0) && sel >= -{extent} && sel < {extent}) {{
        if (sel < 0) sel += {extent};
        if (sel == target) {{
          result += args.values.Read(0, 0, outer * ({stride} * {length}) + i * {stride} + inner);
        }}
      }}
    }}
  }}
"#
            )
        };
        let scatter_shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  int target = (slice / {stride}) % {extent};
  int4 info = args.inv.Read(target, 0, 0);
  {body}
  args.output.Write(result, 0, 0, slice);
  {write_status}
}}
"#
        );
        let mut outputs = vec![(c"output", flat)];
        if report_invalid {
            outputs.push((c"failed", Tensor::new([1, 1, 1, 1], Scalar::F32)?));
        }
        let mut shader_inputs = vec![(c"data", &data), (c"inv", &inv), (c"values", &updates)];
        if single_vector_add {
            shader_inputs.push((c"indices", &indices));
        }
        // SAFETY: validated flat tensor sizes and shared 1D index bounds; each thread
        // writes one disjoint output slice.
        let mut values = unsafe {
            graph.shader(
                &scatter_shader,
                &shader_inputs,
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?;
        let failed = values.pop_if(|_| report_invalid);
        return Ok((graph.reshape(&values[0], output.shape())?, failed));
    }
    // Every position on the scatter axis checks the same list of indices.
    // If a four-word invocation cannot straddle that axis, only the first
    // position needs to materialize its flags.
    let (status_words, write_status) = if extent > 1 && stride_words % 4 == 0 {
        let stride_slices = stride_words / 4;
        (
            output_count * word_width / extent,
            format!(
                "if ((slice / {stride_slices}) % {extent} == 0) {{\n                   int flag_slice = slice / ({stride_slices} * {extent}) * {stride_slices} + slice % {stride_slices};\n                   args.failed.Write(failed, 0, 0, flag_slice);\n}}"
            ),
        )
    } else {
        (
            output_count * word_width,
            "args.failed.Write(failed, 0, 0, slice);".to_owned(),
        )
    };
    let mut outputs = vec![(c"output", flat)];
    if report_invalid {
        outputs.push((
            c"failed",
            Tensor::new([1, 1, 1, status_words], Scalar::F32)?,
        ));
    }
    let data = graph.reshape(data, flat.shape())?;
    let indices = graph.reshape(indices, [1, 1, 1, index_count * 2])?;
    let updates = graph.reshape(updates, [1, 1, 1, update_count * word_width])?;
    let grid = super::region::builder::word_grid((output_count * word_width) as usize);
    let [gx, gy, _] = grid;
    let [_, h, w, c] = source_shape;
    let [ib, ih, iw, ic] = update_wire;
    let checked_index = super::gather_elements::CHECKED_INDEX;
    let read_index = if index_shape == update_shape {
        checked_index.to_owned()
    } else {
        let [_, h, w, c] = index_wire;
        format!(
            "int index_element = (((index_b % {} * {h} + index_y % {h}) * {w} + index_x % {w}) * {c}) + index_c % {c};\n{}",
            index_wire[0],
            checked_index.replace("element * 2", "index_element * 2"),
        )
    };
    let mut shader = SCATTER_CHECKED
        .replace("READ_INDEX", &read_index)
        .replace("UPDATE_VALUE", &update)
        .replace(
            "WRITE_STATUS",
            if report_invalid { &write_status } else { "" },
        )
        .replace("RESULT_TYPE", ty)
        .replace("WORD_WIDTH", &word_width.to_string())
        .replace(
            "LANE_STEP",
            &(if vector_update { 4 } else { word_width }).to_string(),
        );
    for (name, value) in [
        ("GRID_X", gx),
        ("GRID_Y", gy),
        ("DATA_H", h),
        ("DATA_W", w),
        ("DATA_C", c),
        ("INDEX_B", ib),
        ("INDEX_H", ih),
        ("INDEX_W", iw),
        ("INDEX_C", ic),
        ("SCATTER_AXIS", axis as i32),
        ("AXIS_LENGTH", length),
        ("AXIS_EXTENT", extent),
    ] {
        shader = shader.replace(name, &value.to_string());
    }
    // SAFETY: flat tensor sizes and geometry are validated above. One thread
    // owns each output word, and only validated destinations are matched.
    let values = unsafe {
        graph.shader(
            &shader,
            &[
                (c"data", &data),
                (c"indices", &indices),
                (c"values", &updates),
            ],
            &outputs,
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    let result = graph.reshape(&values[0], output.shape())?;
    let failed = values
        .get(1)
        .map(|status| graph.reduce(Reduction::Max, status, 1 << 3))
        .transpose()?;
    Ok((result, failed))
}

/// In-place `ScatterElements` update into an aliased live Metal buffer (`data`
/// is omitted from shader inputs because `output` already holds the committed
/// cache in unified memory; only the validated `[selected, selected+1)` rows
/// for each of the `length >= 1` update rows are written).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_checked_in_place(
    graph: &mut crate::drift::builder::Builder,
    node: &Node,
    opset: u64,
    indices: &crate::drift::builder::Value,
    updates: &crate::drift::builder::Value,
    shapes: &[Vec<usize>],
    dtype: DataType,
    output: crate::drift::builder::Tensor,
    report_invalid: bool,
    narrow_updates: bool,
) -> Result<(
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

    let invalid = || {
        EpError::KernelFailed(
            "Drift in-place ScatterElements requires contiguous 1D-indexed vector-aligned overwrite"
                .into(),
        )
    };
    let [shape, index_shape, update_shape] = shapes else {
        return Err(invalid());
    };
    let axis = elements_axis(node, shape.len()).ok_or_else(invalid)?;
    let reduction = ScatterReduction::parse(node, opset).map_err(EpError::KernelFailed)?;
    let (scalar, ty, elem_align, elem_div) = match dtype {
        DataType::Float32 if !narrow_updates => (Scalar::F32, "float4", 4i32, 1i32),
        DataType::Float16 if narrow_updates => (Scalar::I32, "int4", 8i32, 2i32),
        DataType::Float8E4M3FN if narrow_updates => (Scalar::I32, "int4", 16i32, 4i32),
        _ => return Err(invalid()),
    };
    let source_shape = super::bhwc(shape).ok_or_else(invalid)?;
    let update_wire = super::bhwc(update_shape).ok_or_else(invalid)?;
    let axis_bhwc = axis + 4 - shape.len();
    let extent = source_shape[axis_bhwc];
    let length = update_wire[axis_bhwc];
    let count = |s: &[usize], limit| {
        checked_numel(s)
            .filter(|&n| n > 0 && n <= limit)
            .map(|n| n as i32)
            .ok_or_else(invalid)
    };
    let output_count = {
        let n = count(shape, (i32::MAX - 3) as usize)?;
        if n % elem_align != 0 {
            return Err(invalid());
        }
        n / elem_div
    };
    let index_count = count(index_shape, (i32::MAX - 3) as usize / 2)?;
    let update_count = {
        let n = count(update_shape, (i32::MAX - 3) as usize)?;
        if n % elem_align != 0 {
            return Err(invalid());
        }
        n / elem_div
    };
    if reduction != ScatterReduction::None
        || length < 1
        || index_count != length
        || !shape
            .iter()
            .zip(update_shape)
            .enumerate()
            .all(|(dim, (ext, upd))| dim + 4 - shape.len() == axis_bhwc || ext == upd)
    {
        return Err(invalid());
    }
    let flat = Tensor::new([1, 1, 1, output_count], scalar)?;
    let stride_words = {
        let raw_stride = source_shape[axis_bhwc + 1..].iter().product::<i32>();
        if raw_stride % elem_align != 0 {
            return Err(invalid());
        }
        raw_stride / elem_div
    };
    let stride = stride_words / 4;
    let total_slices = update_count / 4;
    let indices = graph.reshape(indices, [1, 1, 1, 2 * length])?;
    let update_width = if narrow_updates {
        update_count
            .checked_mul(elem_div)
            .filter(|&n| n <= i32::MAX - 3)
            .ok_or_else(invalid)?
    } else {
        update_count
    };
    let stored = updates.storage_view()?;
    let grouped = match stored.shape() {
        [1, 1, rows, channels]
            if rows > 1
                && channels > 0
                && channels % 4 == 0
                && rows.checked_mul(channels) == Some(update_width) =>
        {
            Some(channels / 4)
        }
        _ => None,
    };
    let upd_port = if grouped.is_some() {
        stored
    } else {
        graph.reshape(updates, [1, 1, 1, update_width])?
    };
    let read_replacement = if narrow_updates {
        let base = if dtype == DataType::Float8E4M3FN {
            crate::region::word_cast_shader::pack_f8e4m3_scatter_slice()
        } else {
            crate::region::word_cast_shader::pack_f16_scatter_slice()
        };
        if let Some(row_ch_slices) = grouped {
            base.replace(
                &format!(
                    "args.values.Read(0, 0, {elem_div} * source_slice + index / 4)[index % 4]"
                ),
                &format!(
                    "args.values.Read(({elem_div} * source_slice + index / 4) / {row_ch_slices}, 0, ({elem_div} * source_slice + index / 4) % {row_ch_slices})[index % 4]"
                ),
            )
        } else {
            base
        }
    } else if let Some(row_ch_slices) = grouped {
        format!(
            "replacement = args.values.Read(source_slice / {row_ch_slices}, 0, source_slice % {row_ch_slices});"
        )
    } else {
        "replacement = args.values.Read(0, 0, source_slice);".to_owned()
    };
    let grid = super::region::builder::word_grid(update_count as usize);
    let [gx, gy, _] = grid;
    let write_status = if !report_invalid {
        ""
    } else if length == 1 {
        "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
    } else {
        "if (head == 0 && inner == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, u);"
    };
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= {total_slices}) return;
  int inner = slice % {stride};
  int row_and_head = slice / {stride};
  int u = row_and_head % {length};
  int head = row_and_head / {length};
  int4 idx_vec = args.indices.Read(0, 0, u / 2);
  int selected = (u % 2 == 0) ? idx_vec.x : idx_vec.z;
  int hi = (u % 2 == 0) ? idx_vec.y : idx_vec.w;
  bool valid = hi == (selected < 0 ? -1 : 0)
      && selected >= -{extent} && selected < {extent};
  if (valid && selected < 0) selected += {extent};
  if (valid) {{
    int target_slice = (head * {extent} + selected) * {stride} + inner;
    int source_slice = slice;
    {ty} replacement;
    {read_replacement}
    args.output.Write(replacement, 0, 0, target_slice);
  }}
  {write_status}
}}
"#
    );
    let mut outputs = vec![(c"output", flat)];
    if report_invalid {
        let failed_channels = if length == 1 { 1 } else { length * 4 };
        outputs.push((
            c"failed",
            Tensor::new([1, 1, 1, failed_channels], Scalar::F32)?,
        ));
    }
    // SAFETY: `output` aliases the caller's live MetalSharedTensor; only the
    // validated rows `[selected, selected+1)` are written on success, and zero
    // bytes are written for any out-of-bounds index.
    let mut values = unsafe {
        graph.shader(
            &shader,
            &[(c"indices", &indices), (c"values", &upd_port)],
            &outputs,
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    let status = if report_invalid {
        let raw = values.pop().expect("in-place scatter status output");
        Some(if length == 1 {
            raw
        } else {
            graph.reduce(Reduction::Max, &raw, 1 << 3)?
        })
    } else {
        None
    };
    let res = graph.reshape(&values[0], output.shape())?;
    Ok((res, status))
}

/// Fuse two single-index `ScatterElements` updates sharing identical geometry,
/// axis, dtype, and index tensor (e.g. QSA K and V cache updates) into one
/// 2-output shader, cutting KV scatter dispatches in half (`-10` dispatches).
/// When `data_a` / `data_b` are `None` (`in_place`), writes only the single
/// updated row directly into the caller's aliased `MetalSharedTensor` outputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_checked_pair(
    graph: &mut crate::drift::builder::Builder,
    node_a: &Node,
    opset: u64,
    data_a: Option<&crate::drift::builder::Value>,
    data_b: Option<&crate::drift::builder::Value>,
    indices: &crate::drift::builder::Value,
    updates_a: &crate::drift::builder::Value,
    updates_b: &crate::drift::builder::Value,
    shapes: &[Vec<usize>],
    dtype: DataType,
    output_a: crate::drift::builder::Tensor,
    output_b: crate::drift::builder::Tensor,
    report_invalid: bool,
    narrow_updates: bool,
) -> Result<(
    crate::drift::builder::Value,
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

    let invalid = || {
        EpError::KernelFailed(
            "Drift paired ScatterElements requires matching 1D-indexed vector-aligned caches"
                .into(),
        )
    };
    let [shape, index_shape, update_shape] = shapes else {
        return Err(invalid());
    };
    let axis = elements_axis(node_a, shape.len()).ok_or_else(invalid)?;
    let reduction = ScatterReduction::parse(node_a, opset).map_err(EpError::KernelFailed)?;
    let (scalar, word_width, ty) = match dtype {
        DataType::Float32 if !narrow_updates => (Scalar::F32, 1_i32, "float4"),
        DataType::Float16 | DataType::Float8E4M3FN if narrow_updates => {
            (Scalar::I32, 1_i32, "int4")
        }
        _ => return Err(invalid()),
    };
    let source_shape = super::bhwc(shape).ok_or_else(invalid)?;
    let update_wire = super::bhwc(update_shape).ok_or_else(invalid)?;
    let axis_bhwc = axis + 4 - shape.len();
    let extent = source_shape[axis_bhwc];
    let length = update_wire[axis_bhwc];
    let count = |s: &[usize], limit| {
        checked_numel(s)
            .filter(|&n| n > 0 && n <= limit)
            .map(|n| n as i32)
            .ok_or_else(invalid)
    };
    let (elem_align, elem_div) = match dtype {
        DataType::Float8E4M3FN => (16, 4),
        DataType::Float16 => (8, 2),
        _ => (4, 1),
    };
    let output_count = {
        let n = count(shape, (i32::MAX - 3) as usize)?;
        if n % elem_align != 0 {
            return Err(invalid());
        }
        n / elem_div
    };
    let index_count = count(index_shape, (i32::MAX - 3) as usize / 2)?;
    let update_count = {
        let n = count(update_shape, (i32::MAX - 3) as usize)?;
        if n % elem_align != 0 {
            return Err(invalid());
        }
        n / elem_div
    };
    let in_place = data_a.is_none() && data_b.is_none();
    if data_a.is_some() != data_b.is_some() {
        return Err(invalid());
    }
    if reduction != ScatterReduction::None
        || length < 1
        || index_count != length
        || (!in_place && length != 1)
        || !shape
            .iter()
            .zip(update_shape)
            .enumerate()
            .all(|(dim, (ext, upd))| dim + 4 - shape.len() == axis_bhwc || ext == upd)
    {
        return Err(invalid());
    }
    let flat = Tensor::new([1, 1, 1, output_count * word_width], scalar)?;
    let stride_words = {
        let raw_stride = source_shape[axis_bhwc + 1..].iter().product::<i32>();
        if raw_stride % elem_align != 0 {
            return Err(invalid());
        }
        raw_stride / elem_div
    };
    let indices = graph.reshape(indices, [1, 1, 1, 2 * length])?;
    let update_width = if narrow_updates {
        update_count
            .checked_mul(elem_div)
            .filter(|&n| n <= i32::MAX - 3)
            .ok_or_else(invalid)?
    } else {
        update_count
    };
    let bind_upd = |graph: &mut crate::drift::builder::Builder,
                    upd: &crate::drift::builder::Value,
                    port_name: &str|
     -> Result<(crate::drift::builder::Value, String)> {
        let stored = upd.storage_view()?;
        let grouped = match stored.shape() {
            [1, 1, rows, channels]
                if rows > 1
                    && channels > 0
                    && channels % 4 == 0
                    && rows.checked_mul(channels) == Some(update_width) =>
            {
                Some(channels / 4)
            }
            _ => None,
        };
        let port_val = if grouped.is_some() {
            stored
        } else {
            graph.reshape(upd, [1, 1, 1, update_width])?
        };
        let expr = if narrow_updates {
            let base = if dtype == DataType::Float8E4M3FN {
                crate::region::word_cast_shader::pack_f8e4m3_scatter_slice()
            } else {
                crate::region::word_cast_shader::pack_f16_scatter_slice()
            }
            .replace("args.values", &format!("args.{port_name}"));
            if let Some(row_slices) = grouped {
                base.replace(
                    &format!(
                        "args.{port_name}.Read(0, 0, {elem_div} * source_slice + index / 4)[index % 4]"
                    ),
                    &format!(
                        "args.{port_name}.Read(({elem_div} * source_slice + index / 4) / {row_slices}, 0, ({elem_div} * source_slice + index / 4) % {row_slices})[index % 4]"
                    ),
                )
            } else {
                base
            }
        } else if let Some(row_slices) = grouped {
            format!(
                "replacement = args.{port_name}.Read(source_slice / {row_slices}, 0, source_slice % {row_slices});"
            )
        } else {
            format!("replacement = args.{port_name}.Read(0, 0, source_slice);")
        };
        Ok((port_val, expr))
    };
    let (upd_a, read_a) = bind_upd(graph, updates_a, "values_a")?;
    let (upd_b, read_b) = bind_upd(graph, updates_b, "values_b")?;
    let stride = stride_words / 4;
    let write_status = if !report_invalid {
        ""
    } else if !in_place || length == 1 {
        "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
    } else {
        "if (head == 0 && inner == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, u);"
    };
    let mut outputs = vec![(c"output_a", flat), (c"output_b", flat)];
    if report_invalid {
        let failed_channels = if in_place && length > 1 {
            length * 4
        } else {
            1
        };
        outputs.push((
            c"failed",
            Tensor::new([1, 1, 1, failed_channels], Scalar::F32)?,
        ));
    }
    let mut values = if in_place {
        let total_slices = update_count / 4;
        let grid = super::region::builder::word_grid(update_count as usize);
        let [gx, gy, _] = grid;
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= {total_slices}) return;
  int inner = slice % {stride};
  int row_and_head = slice / {stride};
  int u = row_and_head % {length};
  int head = row_and_head / {length};
  int4 idx_vec = args.indices.Read(0, 0, u / 2);
  int selected = (u % 2 == 0) ? idx_vec.x : idx_vec.z;
  int hi = (u % 2 == 0) ? idx_vec.y : idx_vec.w;
  bool valid = hi == (selected < 0 ? -1 : 0)
      && selected >= -{extent} && selected < {extent};
  if (valid && selected < 0) selected += {extent};
  if (valid) {{
    int target_slice = (head * {extent} + selected) * {stride} + inner;
    int source_slice = slice;
    {ty} rep_a;
    {ty} rep_b;
    {{
      {ty} replacement;
      {read_a}
      rep_a = replacement;
    }}
    {{
      {ty} replacement;
      {read_b}
      rep_b = replacement;
    }}
    args.output_a.Write(rep_a, 0, 0, target_slice);
    args.output_b.Write(rep_b, 0, 0, target_slice);
  }}
  {write_status}
}}
"#
        );
        // SAFETY: `output_a` and `output_b` alias the caller's live MetalSharedTensor
        // buffers; only validated rows are written on success and 0 bytes on OOB.
        unsafe {
            graph.shader(
                &shader,
                &[
                    (c"indices", &indices),
                    (c"values_a", &upd_a),
                    (c"values_b", &upd_b),
                ],
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?
    } else {
        let data_a = graph.reshape(data_a.expect("data_a"), flat.shape())?;
        let data_b = graph.reshape(data_b.expect("data_b"), flat.shape())?;
        let grid = super::region::builder::word_grid(output_count as usize);
        let [gx, gy, _] = grid;
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output_a.Slices()) return;
  int4 index = args.indices.Read(0, 0, 0);
  int selected = index.x;
  bool valid = index.y == (selected < 0 ? -1 : 0)
      && selected >= -{extent} && selected < {extent};
  if (valid && selected < 0) selected += {extent};
  bool hit = valid && (slice / {stride}) % {extent} == selected;
  {ty} rep_a;
  {ty} rep_b;
  if (hit) {{
    int row = slice / ({stride} * {extent});
    int source_slice = row * {stride} + slice % {stride};
    {{
      {ty} replacement;
      {read_a}
      rep_a = replacement;
    }}
    {{
      {ty} replacement;
      {read_b}
      rep_b = replacement;
    }}
  }} else {{
    rep_a = args.data_a.Read(0, 0, slice);
    rep_b = args.data_b.Read(0, 0, slice);
  }}
  args.output_a.Write(rep_a, 0, 0, slice);
  args.output_b.Write(rep_b, 0, 0, slice);
  {write_status}
}}
"#
        );
        // SAFETY: validated matched flat cache extents; every thread writes one disjoint slice of both caches.
        unsafe {
            graph.shader(
                &shader,
                &[
                    (c"data_a", &data_a),
                    (c"data_b", &data_b),
                    (c"indices", &indices),
                    (c"values_a", &upd_a),
                    (c"values_b", &upd_b),
                ],
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?
    };
    let status = if report_invalid {
        let raw = values.pop().expect("scatter pair status output");
        Some(if in_place && length > 1 {
            graph.reduce(Reduction::Max, &raw, 1 << 3)?
        } else {
            raw
        })
    } else {
        None
    };
    let res_a = graph.reshape(&values[0], output_a.shape())?;
    let res_b = graph.reshape(&values[1], output_b.shape())?;
    Ok((res_a, res_b, status))
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TensorScatterBounds {
    pub(crate) capacity: usize,
    pub(crate) sequence: usize,
    pub(crate) circular: bool,
}

impl TensorScatterBounds {
    fn start(self, row: usize, index: i64) -> Result<usize> {
        let Self {
            capacity,
            sequence,
            circular,
        } = self;
        let start = u64::try_from(index).map_err(|_| {
            EpError::KernelFailed(format!(
                "ML Drift TensorScatter: write_indices[{row}]={index} must be nonnegative"
            ))
        })?;
        if circular {
            Ok((start % capacity as u64) as usize)
        } else if start <= (capacity - sequence) as u64 {
            Ok(start as usize)
        } else {
            Err(EpError::KernelFailed(format!(
                "ML Drift TensorScatter: write_indices[{row}]={index} with update length {sequence} exceeds linear cache capacity {capacity}; use a smaller index or circular mode"
            )))
        }
    }

    pub(crate) fn validate(self, input: &TensorView<'_>) -> Result<()> {
        for (row, index) in nxrt_ep_api::tensor::host::to_dense_i64(input)?
            .into_iter()
            .enumerate()
        {
            self.start(row, index)?;
        }
        Ok(())
    }
}

struct TensorScatterGeometry {
    batch: i32,
    prefix: i32,
    capacity: i32,
    sequence: i32,
    inner_words: i32,
    output_words: i32,
    update_words: i32,
    word_width: i32,
    elem_div: i32,
    scalar: crate::drift::builder::Scalar,
    ty: &'static str,
    aligned_vector: bool,
    circular: bool,
}

fn parse_tensor_scatter_geometry(
    node: &Node,
    shape: &[usize],
    update_shape: &[usize],
    index_shape: Option<&[usize]>,
    dtype: DataType,
    narrow_updates: bool,
) -> Result<TensorScatterGeometry> {
    use crate::drift::builder::Scalar;

    let invalid = || {
        EpError::KernelFailed(
            "Drift TensorScatter requires matching past_cache and update ranks/dtypes, a non-batch axis, 0 < sequence <= capacity, optional [batch] INT64 write_indices, and bounded geometry"
                .into(),
        )
    };
    let (axis, circular) = tensor_scatter_axis_mode(node, shape.len()).ok_or_else(invalid)?;
    if shape.len() != update_shape.len()
        || shape[axis] == 0
        || update_shape[axis] == 0
        || update_shape[axis] > shape[axis]
        || shape
            .iter()
            .zip(update_shape)
            .enumerate()
            .any(|(d, (a, b))| d != axis && a != b)
        || index_shape.is_some_and(|idx| idx != [shape[0]])
    {
        return Err(invalid());
    }
    let packed_narrow = matches!(
        dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN
    );
    if narrow_updates && !matches!(dtype, DataType::Float16 | DataType::Float8E4M3FN) {
        return Err(invalid());
    }
    let (word_width, elem_align, elem_div, scalar, ty) = match dtype {
        DataType::Float32 => (1i32, 4usize, 1i32, Scalar::F32, "float4"),
        DataType::Float16 | DataType::BFloat16 => (1, 8, 2, Scalar::I32, "int4"),
        DataType::Float8E4M3FN => (1, 16, 4, Scalar::I32, "int4"),
        DataType::Int64 => (2, 1, 1, Scalar::I32, "int4"),
        _ => return Err(invalid()),
    };
    let inner_elems = checked_numel(&shape[axis + 1..]).ok_or_else(invalid)?;
    if packed_narrow && (axis + 1 >= shape.len() || !inner_elems.is_multiple_of(elem_align)) {
        return Err(EpError::KernelFailed(
            "packed narrow TensorScatter requires an aligned non-final sequence axis".into(),
        ));
    }
    let total_elems = checked_numel(shape).ok_or_else(invalid)?;
    let upd_elems = checked_numel(update_shape).ok_or_else(invalid)?;
    if total_elems == 0 || upd_elems == 0 {
        return Err(invalid());
    }
    let to_i32 = |n: usize| {
        i32::try_from(n)
            .ok()
            .filter(|&v| v > 0 && v <= i32::MAX - 3)
            .ok_or_else(invalid)
    };
    let output_words = to_i32((total_elems / elem_div as usize) * word_width as usize)?;
    let update_words = to_i32((upd_elems / elem_div as usize) * word_width as usize)?;
    let inner_words = to_i32((inner_elems / elem_div as usize) * word_width as usize)?;
    let batch = to_i32(shape[0])?;
    let prefix = to_i32(checked_numel(&shape[1..axis]).ok_or_else(invalid)?)?;
    let capacity = to_i32(shape[axis])?;
    let sequence = to_i32(update_shape[axis])?;
    let aligned_vector = (dtype == DataType::Float32 || packed_narrow)
        && inner_words % 4 == 0
        && output_words % 4 == 0;
    Ok(TensorScatterGeometry {
        batch,
        prefix,
        capacity,
        sequence,
        inner_words,
        output_words,
        update_words,
        word_width,
        elem_div,
        scalar,
        ty,
        aligned_vector,
        circular,
    })
}

fn tensor_scatter_read_start_snippet(
    has_indices: bool,
    circular: bool,
    capacity: i32,
    sequence: i32,
    batch_var: &str,
) -> String {
    if !has_indices {
        return "bool valid = true; int start = 0;".to_owned();
    }
    let read_lo_hi = format!(
        "int4 idx_vec = args.indices.Read(0, 0, ({batch_var}) / 2);\n  \
         int lo = (({batch_var}) % 2 == 0) ? idx_vec.x : idx_vec.z;\n  \
         int hi = (({batch_var}) % 2 == 0) ? idx_vec.y : idx_vec.w;"
    );
    if circular {
        format!(
            "{read_lo_hi}\n  \
             bool valid = (hi >= 0);\n  \
             uint u_lo = ucl::Reinterpret<int, uint>(lo);\n  \
             uint u_hi = ucl::Reinterpret<int, uint>(hi);\n  \
             uint rem = u_lo % {capacity}u;\n  \
             if (valid && u_hi != 0u) {{\n    \
               uint r = u_hi % {capacity}u;\n    \
               for (int bit = 0; bit < 32; ++bit) {{\n      \
                 r = (r >= {capacity}u - r) ? (r - ({capacity}u - r)) : (r + r);\n    \
               }}\n    \
               rem = (rem >= {capacity}u - r) ? (rem - ({capacity}u - r)) : (rem + r);\n  \
             }}\n  \
             int start = valid ? int(rem) : 0;"
        )
    } else {
        let max_start = (capacity - sequence) as u32;
        format!(
            "{read_lo_hi}\n  \
             bool valid = (hi == 0) && (ucl::Reinterpret<int, uint>(lo) <= {max_start}u);\n  \
             int start = valid ? lo : 0;"
        )
    }
}

fn bind_tensor_scatter_update(
    graph: &mut crate::drift::builder::Builder,
    updates: &crate::drift::builder::Value,
    port_name: &str,
    dtype: DataType,
    narrow_updates: bool,
    update_words: i32,
    elem_div: i32,
) -> Result<(crate::drift::builder::Value, String)> {
    let invalid = || EpError::KernelFailed("Drift TensorScatter update size overflow".into());
    let update_width = if narrow_updates {
        update_words
            .checked_mul(elem_div)
            .filter(|&n| n <= i32::MAX - 3)
            .ok_or_else(invalid)?
    } else {
        update_words
    };
    let stored = updates.storage_view()?;
    let grouped = match stored.shape() {
        [1, 1, rows, channels]
            if rows > 1
                && channels > 0
                && channels % 4 == 0
                && rows.checked_mul(channels) == Some(update_width) =>
        {
            Some(channels / 4)
        }
        _ => None,
    };
    let port_val = if grouped.is_some() {
        stored
    } else {
        graph.reshape(updates, [1, 1, 1, update_width])?
    };
    let expr = if narrow_updates {
        let base = if dtype == DataType::Float8E4M3FN {
            crate::region::word_cast_shader::pack_f8e4m3_scatter_slice()
        } else {
            crate::region::word_cast_shader::pack_f16_scatter_slice()
        }
        .replace("args.values", &format!("args.{port_name}"));
        if let Some(row_slices) = grouped {
            base.replace(
                &format!(
                    "args.{port_name}.Read(0, 0, {elem_div} * source_slice + index / 4)[index % 4]"
                ),
                &format!(
                    "args.{port_name}.Read(({elem_div} * source_slice + index / 4) / {row_slices}, 0, ({elem_div} * source_slice + index / 4) % {row_slices})[index % 4]"
                ),
            )
        } else {
            base
        }
    } else if let Some(row_slices) = grouped {
        format!(
            "replacement = args.{port_name}.Read(source_slice / {row_slices}, 0, source_slice % {row_slices});"
        )
    } else {
        format!("replacement = args.{port_name}.Read(0, 0, source_slice);")
    };
    Ok((port_val, expr))
}

/// Whole-graph `TensorScatter` (ai.onnx opset 24+) lowering with O(1) per-slot
/// linear or circular write addressing, optional `write_indices`, and optional
/// fused FP32 -> FP16/FP8 narrowing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tensor_scatter_checked(
    graph: &mut crate::drift::builder::Builder,
    node: &Node,
    data: &crate::drift::builder::Value,
    updates: &crate::drift::builder::Value,
    write_indices: Option<&crate::drift::builder::Value>,
    shape: &[usize],
    update_shape: &[usize],
    index_shape: Option<&[usize]>,
    dtype: DataType,
    output: crate::drift::builder::Tensor,
    report_invalid: bool,
    narrow_updates: bool,
) -> Result<(
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

    let geom = parse_tensor_scatter_geometry(
        node,
        shape,
        update_shape,
        index_shape,
        dtype,
        narrow_updates,
    )?;
    let report_invalid = report_invalid && write_indices.is_some();
    let flat = Tensor::new([1, 1, 1, geom.output_words], geom.scalar)?;
    let data = graph.reshape(data, flat.shape())?;
    let indices = write_indices
        .map(|idx| graph.reshape(idx, [1, 1, 1, 2 * geom.batch]))
        .transpose()?;
    let read_start = tensor_scatter_read_start_snippet(
        indices.is_some(),
        geom.circular,
        geom.capacity,
        geom.sequence,
        "b",
    );
    let hit_expr = if geom.circular {
        format!(
            "int dist = pos - start; if (dist < 0) dist += {}; bool hit = valid && (dist < {}); int u = dist;",
            geom.capacity, geom.sequence
        )
    } else {
        format!(
            "bool hit = valid && (pos >= start) && (pos < start + {}); int u = pos - start;",
            geom.sequence
        )
    };

    if geom.aligned_vector {
        let (upd_port, read_replacement) = bind_tensor_scatter_update(
            graph,
            updates,
            "values",
            dtype,
            narrow_updates,
            geom.update_words,
            geom.elem_div,
        )?;
        let stride = geom.inner_words / 4;
        let grid = super::region::builder::word_grid(geom.output_words as usize);
        let [gx, gy, _] = grid;
        let write_status = if !report_invalid {
            ""
        } else if geom.batch == 1 {
            "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
        } else {
            "if (pos == 0 && inner == 0 && (group % PREFIX) == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, b);"
        }
        .replace("PREFIX", &geom.prefix.to_string());
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  int inner = slice % {stride};
  int pos_and_group = slice / {stride};
  int pos = pos_and_group % {capacity};
  int group = pos_and_group / {capacity};
  int b = group / {prefix};
  {read_start}
  {hit_expr}
  {ty} replacement;
  if (hit) {{
    int source_slice = (group * {sequence} + u) * {stride} + inner;
    {read_replacement}
  }} else {{
    replacement = args.data.Read(0, 0, slice);
  }}
  args.output.Write(replacement, 0, 0, slice);
  {write_status}
}}
"#,
            capacity = geom.capacity,
            prefix = geom.prefix,
            sequence = geom.sequence,
            ty = geom.ty,
        );
        let mut shader_inputs = vec![(c"data", &data), (c"values", &upd_port)];
        if let Some(idx) = &indices {
            shader_inputs.push((c"indices", idx));
        }
        let mut outputs = vec![(c"output", flat)];
        if report_invalid {
            let failed_ch = if geom.batch == 1 { 1 } else { geom.batch * 4 };
            outputs.push((c"failed", Tensor::new([1, 1, 1, failed_ch], Scalar::F32)?));
        }
        // SAFETY: validated contiguous flat cache/update extents; each thread writes one disjoint output slice.
        let mut values = unsafe {
            graph.shader(
                &shader,
                &shader_inputs,
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?;
        let status = if report_invalid {
            let raw = values.pop().expect("tensor_scatter status output");
            Some(if geom.batch == 1 {
                raw
            } else {
                graph.reduce(Reduction::Max, &raw, 1 << 3)?
            })
        } else {
            None
        };
        return Ok((graph.reshape(&values[0], output.shape())?, status));
    }

    if narrow_updates {
        return Err(EpError::KernelFailed(
            "packed narrow TensorScatter requires vector-aligned inner dimension".into(),
        ));
    }
    // General scalar/unaligned elementwise fallback (FP32 unaligned or INT64).
    let upd_port = graph.reshape(updates, [1, 1, 1, geom.update_words])?;
    let grid = super::region::builder::word_grid(geom.output_words as usize);
    let [gx, gy, _] = grid;
    let inner_elems = geom.inner_words / geom.word_width;
    let total_elems = geom.output_words / geom.word_width;
    let copy_lane = if geom.word_width == 2 {
        "int src_word = src_elem * 2;\n      \
         int4 uv = args.values.Read(0, 0, src_word / 4);\n      \
         result[lane] = uv[src_word % 4];\n      \
         result[lane + 1] = uv[(src_word % 4) + 1];"
    } else {
        "result[lane] = args.values.Read(0, 0, src_elem / 4)[src_elem % 4];"
    };
    let write_status = if report_invalid {
        "args.failed.Write(failed, 0, 0, slice);"
    } else {
        ""
    };
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  {ty} result = args.data.Read(0, 0, slice);
  float4 failed = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; lane += {word_width}) {{
    int elem = (slice * 4 + lane) / {word_width};
    if (elem >= {total_elems}) continue;
    int inner = elem % {inner_elems};
    int pos_and_group = elem / {inner_elems};
    int pos = pos_and_group % {capacity};
    int group = pos_and_group / {capacity};
    int b = group / {prefix};
    {read_start}
    if (!valid) failed[lane] = 1.0f;
    {hit_expr}
    if (hit) {{
      int src_elem = (group * {sequence} + u) * {inner_elems} + inner;
      {copy_lane}
    }}
  }}
  args.output.Write(result, 0, 0, slice);
  {write_status}
}}
"#,
        ty = geom.ty,
        word_width = geom.word_width,
        capacity = geom.capacity,
        prefix = geom.prefix,
        sequence = geom.sequence,
    );
    let mut shader_inputs = vec![(c"data", &data), (c"values", &upd_port)];
    if let Some(idx) = &indices {
        shader_inputs.push((c"indices", idx));
    }
    let mut outputs = vec![(c"output", flat)];
    if report_invalid {
        outputs.push((
            c"failed",
            Tensor::new([1, 1, 1, geom.output_words], Scalar::F32)?,
        ));
    }
    // SAFETY: validated flat tensor bounds; each thread owns one disjoint output slice.
    let mut values = unsafe {
        graph.shader(
            &shader,
            &shader_inputs,
            &outputs,
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    let status = if report_invalid {
        let raw = values.pop().expect("tensor_scatter scalar status output");
        Some(graph.reduce(Reduction::Max, &raw, 1 << 3)?)
    } else {
        None
    };
    Ok((graph.reshape(&values[0], output.shape())?, status))
}

/// In-place `TensorScatter` into an aliased live `MetalSharedTensor` (`data` is
/// omitted because `output` already backs the cache; writes only the `sequence`
/// updated rows per batch/head in O(update_numel)).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tensor_scatter_checked_in_place(
    graph: &mut crate::drift::builder::Builder,
    node: &Node,
    updates: &crate::drift::builder::Value,
    write_indices: Option<&crate::drift::builder::Value>,
    shape: &[usize],
    update_shape: &[usize],
    index_shape: Option<&[usize]>,
    dtype: DataType,
    output: crate::drift::builder::Tensor,
    report_invalid: bool,
    narrow_updates: bool,
) -> Result<(
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

    let geom = parse_tensor_scatter_geometry(
        node,
        shape,
        update_shape,
        index_shape,
        dtype,
        narrow_updates,
    )?;
    if !geom.aligned_vector {
        return Err(EpError::KernelFailed(
            "Drift in-place TensorScatter requires vector-aligned inner dimension".into(),
        ));
    }
    let report_invalid = report_invalid && write_indices.is_some();
    let flat = Tensor::new([1, 1, 1, geom.output_words], geom.scalar)?;
    let indices = write_indices
        .map(|idx| graph.reshape(idx, [1, 1, 1, 2 * geom.batch]))
        .transpose()?;
    let (upd_port, read_replacement) = bind_tensor_scatter_update(
        graph,
        updates,
        "values",
        dtype,
        narrow_updates,
        geom.update_words,
        geom.elem_div,
    )?;
    let read_start = tensor_scatter_read_start_snippet(
        indices.is_some(),
        geom.circular,
        geom.capacity,
        geom.sequence,
        "b",
    );
    let target_pos_expr = if geom.circular {
        format!(
            "int target_pos = (start >= {cap} - u) ? (start - ({cap} - u)) : (start + u);",
            cap = geom.capacity
        )
    } else {
        "int target_pos = start + u;".to_owned()
    };
    let stride = geom.inner_words / 4;
    let total_slices = geom.update_words / 4;
    let grid = super::region::builder::word_grid(geom.update_words as usize);
    let [gx, gy, _] = grid;
    let write_status = if !report_invalid {
        ""
    } else if geom.batch == 1 {
        "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
    } else {
        "if (u == 0 && inner == 0 && (group % PREFIX) == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, b);"
    }
    .replace("PREFIX", &geom.prefix.to_string());
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= {total_slices}) return;
  int inner = slice % {stride};
  int u_and_group = slice / {stride};
  int u = u_and_group % {sequence};
  int group = u_and_group / {sequence};
  int b = group / {prefix};
  {read_start}
  if (valid) {{
    {target_pos_expr}
    int target_slice = (group * {capacity} + target_pos) * {stride} + inner;
    int source_slice = slice;
    {ty} replacement;
    {read_replacement}
    args.output.Write(replacement, 0, 0, target_slice);
  }}
  {write_status}
}}
"#,
        sequence = geom.sequence,
        prefix = geom.prefix,
        capacity = geom.capacity,
        ty = geom.ty,
    );
    let mut shader_inputs = vec![(c"values", &upd_port)];
    if let Some(idx) = &indices {
        shader_inputs.push((c"indices", idx));
    }
    let mut outputs = vec![(c"output", flat)];
    if report_invalid {
        let failed_ch = if geom.batch == 1 { 1 } else { geom.batch * 4 };
        outputs.push((c"failed", Tensor::new([1, 1, 1, failed_ch], Scalar::F32)?));
    }
    // SAFETY: `output` aliases the caller's live MetalSharedTensor; only validated
    // `[target_pos]` rows are written, and 0 bytes are written on out-of-bounds indices.
    let mut values = unsafe {
        graph.shader(
            &shader,
            &shader_inputs,
            &outputs,
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    let status = if report_invalid {
        let raw = values.pop().expect("in-place tensor_scatter status output");
        Some(if geom.batch == 1 {
            raw
        } else {
            graph.reduce(Reduction::Max, &raw, 1 << 3)?
        })
    } else {
        None
    };
    Ok((graph.reshape(&values[0], output.shape())?, status))
}

/// Fuse two `TensorScatter` K+V cache updates sharing identical geometry, axis,
/// mode, dtype, and `write_indices` into one 2-output shader (works both
/// in-place and out-of-place for any `sequence >= 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tensor_scatter_checked_pair(
    graph: &mut crate::drift::builder::Builder,
    node_a: &Node,
    data_a: Option<&crate::drift::builder::Value>,
    data_b: Option<&crate::drift::builder::Value>,
    write_indices: Option<&crate::drift::builder::Value>,
    updates_a: &crate::drift::builder::Value,
    updates_b: &crate::drift::builder::Value,
    shape: &[usize],
    update_shape: &[usize],
    index_shape: Option<&[usize]>,
    dtype: DataType,
    output_a: crate::drift::builder::Tensor,
    output_b: crate::drift::builder::Tensor,
    report_invalid: bool,
    narrow_updates: bool,
) -> Result<(
    crate::drift::builder::Value,
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

    let geom = parse_tensor_scatter_geometry(
        node_a,
        shape,
        update_shape,
        index_shape,
        dtype,
        narrow_updates,
    )?;
    let in_place = data_a.is_none() && data_b.is_none();
    if data_a.is_some() != data_b.is_some() || !geom.aligned_vector {
        return Err(EpError::KernelFailed(
            "Drift paired TensorScatter requires matching aligned caches".into(),
        ));
    }
    let report_invalid = report_invalid && write_indices.is_some();
    let flat = Tensor::new([1, 1, 1, geom.output_words], geom.scalar)?;
    let indices = write_indices
        .map(|idx| graph.reshape(idx, [1, 1, 1, 2 * geom.batch]))
        .transpose()?;
    let (upd_a, read_a) = bind_tensor_scatter_update(
        graph,
        updates_a,
        "values_a",
        dtype,
        narrow_updates,
        geom.update_words,
        geom.elem_div,
    )?;
    let (upd_b, read_b) = bind_tensor_scatter_update(
        graph,
        updates_b,
        "values_b",
        dtype,
        narrow_updates,
        geom.update_words,
        geom.elem_div,
    )?;
    let read_start = tensor_scatter_read_start_snippet(
        indices.is_some(),
        geom.circular,
        geom.capacity,
        geom.sequence,
        "b",
    );
    let stride = geom.inner_words / 4;
    let mut outputs = vec![(c"output_a", flat), (c"output_b", flat)];
    if report_invalid {
        let failed_ch = if geom.batch == 1 { 1 } else { geom.batch * 4 };
        outputs.push((c"failed", Tensor::new([1, 1, 1, failed_ch], Scalar::F32)?));
    }
    let mut values = if in_place {
        let total_slices = geom.update_words / 4;
        let grid = super::region::builder::word_grid(geom.update_words as usize);
        let [gx, gy, _] = grid;
        let target_pos_expr = if geom.circular {
            format!(
                "int target_pos = (start >= {cap} - u) ? (start - ({cap} - u)) : (start + u);",
                cap = geom.capacity
            )
        } else {
            "int target_pos = start + u;".to_owned()
        };
        let write_status = if !report_invalid {
            ""
        } else if geom.batch == 1 {
            "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
        } else {
            "if (u == 0 && inner == 0 && (group % PREFIX) == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, b);"
        }
        .replace("PREFIX", &geom.prefix.to_string());
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= {total_slices}) return;
  int inner = slice % {stride};
  int u_and_group = slice / {stride};
  int u = u_and_group % {sequence};
  int group = u_and_group / {sequence};
  int b = group / {prefix};
  {read_start}
  if (valid) {{
    {target_pos_expr}
    int target_slice = (group * {capacity} + target_pos) * {stride} + inner;
    int source_slice = slice;
    {ty} rep_a;
    {ty} rep_b;
    {{ {ty} replacement; {read_a} rep_a = replacement; }}
    {{ {ty} replacement; {read_b} rep_b = replacement; }}
    args.output_a.Write(rep_a, 0, 0, target_slice);
    args.output_b.Write(rep_b, 0, 0, target_slice);
  }}
  {write_status}
}}
"#,
            sequence = geom.sequence,
            prefix = geom.prefix,
            capacity = geom.capacity,
            ty = geom.ty,
        );
        let mut shader_inputs = vec![(c"values_a", &upd_a), (c"values_b", &upd_b)];
        if let Some(idx) = &indices {
            shader_inputs.push((c"indices", idx));
        }
        // SAFETY: `output_a`/`output_b` alias live MetalSharedTensors; only validated rows are written.
        unsafe {
            graph.shader(
                &shader,
                &shader_inputs,
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?
    } else {
        let data_a = graph.reshape(data_a.expect("data_a"), flat.shape())?;
        let data_b = graph.reshape(data_b.expect("data_b"), flat.shape())?;
        let grid = super::region::builder::word_grid(geom.output_words as usize);
        let [gx, gy, _] = grid;
        let hit_expr = if geom.circular {
            format!(
                "int dist = pos - start; if (dist < 0) dist += {}; bool hit = valid && (dist < {}); int u = dist;",
                geom.capacity, geom.sequence
            )
        } else {
            format!(
                "bool hit = valid && (pos >= start) && (pos < start + {}); int u = pos - start;",
                geom.sequence
            )
        };
        let write_status = if !report_invalid {
            ""
        } else if geom.batch == 1 {
            "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
        } else {
            "if (pos == 0 && inner == 0 && (group % PREFIX) == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, b);"
        }
        .replace("PREFIX", &geom.prefix.to_string());
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output_a.Slices()) return;
  int inner = slice % {stride};
  int pos_and_group = slice / {stride};
  int pos = pos_and_group % {capacity};
  int group = pos_and_group / {capacity};
  int b = group / {prefix};
  {read_start}
  {hit_expr}
  {ty} rep_a;
  {ty} rep_b;
  if (hit) {{
    int source_slice = (group * {sequence} + u) * {stride} + inner;
    {{ {ty} replacement; {read_a} rep_a = replacement; }}
    {{ {ty} replacement; {read_b} rep_b = replacement; }}
  }} else {{
    rep_a = args.data_a.Read(0, 0, slice);
    rep_b = args.data_b.Read(0, 0, slice);
  }}
  args.output_a.Write(rep_a, 0, 0, slice);
  args.output_b.Write(rep_b, 0, 0, slice);
  {write_status}
}}
"#,
            capacity = geom.capacity,
            prefix = geom.prefix,
            sequence = geom.sequence,
            ty = geom.ty,
        );
        let mut shader_inputs = vec![
            (c"data_a", &data_a),
            (c"data_b", &data_b),
            (c"values_a", &upd_a),
            (c"values_b", &upd_b),
        ];
        if let Some(idx) = &indices {
            shader_inputs.push((c"indices", idx));
        }
        // SAFETY: validated matched flat cache extents; each thread writes one disjoint slice of both caches.
        unsafe {
            graph.shader(
                &shader,
                &shader_inputs,
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?
    };
    let status = if report_invalid {
        let raw = values.pop().expect("paired tensor_scatter status output");
        Some(if geom.batch == 1 {
            raw
        } else {
            graph.reduce(Reduction::Max, &raw, 1 << 3)?
        })
    } else {
        None
    };
    let res_a = graph.reshape(&values[0], output_a.shape())?;
    let res_b = graph.reshape(&values[1], output_b.shape())?;
    Ok((res_a, res_b, status))
}

pub(super) fn prepare_elements(node: &Node, opset: u64, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(DynamicElements {
        node: node.clone(),
        opset,
        backend,
        compiled: Mutex::new(None),
    })
}

struct DynamicElements {
    node: Node,
    opset: u64,
    backend: Arc<Backend>,
    compiled: Mutex<Option<ScatterKernel>>,
}

impl Kernel for DynamicElements {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift ScatterElements specialization lock is poisoned".into())
        })?;
        if let Some(kernel) = compiled.as_ref().filter(|kernel| {
            kernel
                .spec
                .shapes
                .iter()
                .map(Vec::as_slice)
                .eq(inputs.iter().map(|input| input.shape))
        }) {
            return kernel.execute(inputs, outputs);
        }
        let shapes: Vec<_> = inputs.iter().map(|input| input.shape.to_vec()).collect();
        let spec = Scatter::parse(&self.node, self.opset, &shapes).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift ScatterElements cannot bind actual input shapes {shapes:?}; check axis, index and update dimensions"
            ))
        })?;
        compiled
            .insert(spec.kernel(Arc::clone(&self.backend)))
            .execute(inputs, outputs)
    }
}

pub(super) struct Scatter {
    name: &'static str,
    shapes: Vec<Vec<usize>>,
    counts: [i32; 2],
    data_steps: Vec<i64>,
    indexing: Indexing,
    reduction: ScatterReduction,
}

impl Scatter {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type == "TensorScatter" {
            return Self::parse_cache(node, opset, shapes);
        }
        let (name, minimum_opset, allowed_attributes): (_, _, &[_]) = match node.op_type.as_str() {
            "Scatter" => ("Scatter", 9, &["axis"]),
            "ScatterElements" => ("ScatterElements", 11, &["axis", "reduction"]),
            "ScatterND" => ("ScatterND", 11, &["reduction"]),
            _ => return None,
        };
        if !node.is_default_domain()
            || opset < minimum_opset
            || !matches!(node.inputs(), [Some(_), Some(_), Some(_)])
            || !matches!(node.outputs(), [Some(_)])
            || node
                .attributes
                .keys()
                .any(|attr| !allowed_attributes.contains(&attr.as_str()))
        {
            return None;
        }
        let [data, indices, updates] = shapes else {
            return None;
        };
        let reduction = ScatterReduction::parse(node, opset).ok()?;
        if reduction == ScatterReduction::Mean {
            return None;
        }
        let indexing = if name != "ScatterND" {
            let axis = elements_axis(node, data.len())?;
            if indices != updates
                || indices.len() != data.len()
                || indices
                    .iter()
                    .zip(data)
                    .enumerate()
                    .any(|(d, (rows, bound))| d != axis && rows > bound)
                || data[axis] > i32::MAX as usize
            {
                return None;
            }
            Indexing::Elements {
                axis,
                update_steps: compute_contiguous_strides(updates).ok()?,
            }
        } else {
            let (&depth, prefix) = indices.split_last()?;
            if data.is_empty()
                || depth > data.len()
                || data[..depth]
                    .iter()
                    .any(|&extent| extent > i64::MAX as usize)
                || !updates
                    .iter()
                    .copied()
                    .eq(prefix.iter().chain(&data[depth..]).copied())
            {
                return None;
            }
            Indexing::Tuples {
                depth,
                count: checked_numel(prefix)?,
                slice_len: checked_numel(&data[depth..])?,
                opset,
            }
        };
        Self::with_indexing(name, shapes, data, updates, indexing, reduction)
    }

    fn parse_cache(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || opset < 24
            || !matches!(
                node.inputs(),
                [Some(_), Some(_)] | [Some(_), Some(_), Some(_)]
            )
            || !matches!(node.outputs(), [Some(_)])
            || node
                .attributes
                .keys()
                .any(|attr| !matches!(attr.as_str(), "axis" | "mode"))
        {
            return None;
        }
        let [data, update, write_indices @ ..] = shapes else {
            return None;
        };
        let raw_axis = match node.attr("axis") {
            Some(axis) => axis.as_int()?,
            None => -2,
        };
        let circular = match node.attr("mode") {
            None => false,
            Some(mode) => match mode.as_str()? {
                "linear" => false,
                "circular" => true,
                _ => return None,
            },
        };
        let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], data.len()).ok()?[0];
        if axis == 0
            || data.len() != update.len()
            || data[axis] == 0
            || update[axis] > data[axis]
            || data
                .iter()
                .zip(update)
                .enumerate()
                .any(|(dim, (a, b))| dim != axis && a != b)
            || !matches!(write_indices, [] | [_])
            || write_indices
                .first()
                .is_some_and(|indices| indices.as_slice() != [data[0]])
        {
            return None;
        }
        let indexing = Indexing::Cache {
            batch: data[0],
            prefix: checked_numel(&data[1..axis])?,
            capacity: data[axis],
            sequence: update[axis],
            inner: checked_numel(&data[axis + 1..])?,
            circular,
        };
        Self::with_indexing(
            "TensorScatter",
            shapes,
            data,
            update,
            indexing,
            ScatterReduction::None,
        )
    }

    fn with_indexing(
        name: &'static str,
        shapes: &[Vec<usize>],
        data: &[usize],
        updates: &[usize],
        indexing: Indexing,
        reduction: ScatterReduction,
    ) -> Option<Self> {
        let count = |shape: &[usize]| {
            i32::try_from(checked_numel(shape)?)
                .ok()
                .filter(|&n| n <= i32::MAX - 3)
        };
        Some(Self {
            name,
            shapes: shapes.to_vec(),
            counts: [count(data)?, count(updates)?],
            data_steps: compute_contiguous_strides(data).ok()?,
            indexing,
            reduction,
        })
    }

    fn word_counts(&self, dtype: DataType) -> Option<[i32; 2]> {
        let width = scatter_word_width(self.reduction, dtype)?;
        let [data, updates] = self.counts;
        let counts = [data.checked_mul(width)?, updates.checked_mul(width)?];
        counts
            .iter()
            .all(|&count| count <= i32::MAX - 3)
            .then_some(counts)
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        if matches!(self.indexing, Indexing::Cache { .. }) {
            return matches!(dtypes, [data, update] | [data, update, DataType::Int64]
                if data == update && self.word_counts(*data).is_some());
        }
        if let Indexing::Tuples { opset, .. } = self.indexing
            && dtypes
                .get(1)
                .is_none_or(|&dtype| validate_nd_index_type("ScatterND", opset, dtype).is_err())
        {
            return false;
        }
        matches!(dtypes, [data, DataType::Int32 | DataType::Int64, updates]
            if data == updates && self.word_counts(*data).is_some())
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(self.kernel(backend))
    }

    fn kernel(self, backend: Arc<Backend>) -> ScatterKernel {
        ScatterKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        }
    }
}

struct ScatterKernel {
    spec: Scatter,
    backend: Arc<Backend>,
    graph: Mutex<Option<([i32; 2], DataType, DeviceGraph)>>,
}

impl Kernel for ScatterKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let failure =
            |reason: &str| EpError::KernelFailed(format!("ML Drift {}: {reason}", self.spec.name));
        let [output] = outputs else {
            return Err(failure("expected one output"));
        };
        let (data, updates, indices) = match (&self.spec.indexing, inputs) {
            (Indexing::Cache { .. }, [data, updates]) => (data, updates, None),
            (Indexing::Cache { .. }, [data, updates, indices]) => (data, updates, Some(indices)),
            (_, [data, indices, updates]) => (data, updates, Some(indices)),
            _ => {
                return Err(failure(
                    "input count does not match the compiled index operation",
                ));
            }
        };
        let mut dtypes = [DataType::Undefined; 3];
        for (slot, input) in dtypes.iter_mut().zip(inputs) {
            *slot = input.dtype;
        }
        if inputs.len() != self.spec.shapes.len()
            || !self.spec.supports(&dtypes[..inputs.len()])
            || inputs.iter().zip(&self.spec.shapes).any(|(input, shape)| {
                input.shape != shape
                    || input.is_absent()
                    || !input.is_contiguous()
                    || !input.device.device_type.is_host_accessible()
            })
            || output.shape != data.shape
            || output.dtype != data.dtype
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || output.is_absent()
        {
            return Err(failure(
                "expected dense host tensors matching compiled shapes and supported dtypes",
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        output.validate()?;
        let [count, update_count] = self
            .spec
            .word_counts(data.dtype)
            .ok_or_else(|| failure("tensor exceeds the backend word capacity"))?;
        let width = words_per_element(data.dtype)
            .ok_or_else(|| failure("unsupported data width"))? as usize;
        let mut heads = vec![-1i32; count as usize];
        let mut next = vec![-1i32; update_count.max(1) as usize];
        let mut link_update = |target, update| {
            for word in 0..width {
                let destination = target * width + word;
                let source = update * width + word;
                next[source] = std::mem::replace(&mut heads[destination], source as i32);
            }
        };
        // Push updates in reverse so each reduction walks them in source order.
        match &self.spec.indexing {
            Indexing::Cache {
                batch,
                prefix,
                capacity,
                sequence,
                inner,
                circular,
            } if update_count != 0 => {
                let bounds = TensorScatterBounds {
                    capacity: *capacity,
                    sequence: *sequence,
                    circular: *circular,
                };
                for row in 0..*batch {
                    let start = indices.map_or(0, |view| {
                        // SAFETY: the validated INT64 vector has one entry per batch row.
                        unsafe { view.data_ptr::<i64>().add(row).read_unaligned() }
                    });
                    let start = bounds.start(row, start)?;
                    for group in row * prefix..(row + 1) * prefix {
                        for step in 0..*sequence {
                            let position = (start + step) % capacity;
                            let source = (group * sequence + step) * inner;
                            let destination = (group * capacity + position) * inner;
                            for offset in 0..*inner {
                                link_update(destination + offset, source + offset);
                            }
                        }
                    }
                }
            }
            Indexing::Cache { .. } => {}
            Indexing::Elements { axis, update_steps } if update_count != 0 => {
                let selected = normalize_indices(
                    indices.ok_or_else(|| failure("missing element indices"))?,
                    data.shape[*axis] as i32,
                )
                .map_err(|err| failure(&err.to_string()))?;
                for (linear, &index) in selected.iter().enumerate().rev() {
                    let mut remaining = linear as i64;
                    let mut target = 0;
                    for (dim, (&src_step, &dst_step)) in
                        update_steps.iter().zip(&self.spec.data_steps).enumerate()
                    {
                        let coord = remaining / src_step;
                        remaining %= src_step;
                        target += (if dim == *axis {
                            i64::from(index)
                        } else {
                            coord
                        }) * dst_step;
                    }
                    link_update(target as usize, linear);
                }
            }
            Indexing::Elements { .. } => {}
            Indexing::Tuples {
                depth,
                count,
                slice_len,
                ..
            } => {
                let indices = indices.ok_or_else(|| failure("missing tuple indices"))?;
                let read = |index| {
                    // SAFETY: indices is a validated dense tensor and each index lies within its tuple.
                    unsafe {
                        if indices.dtype == DataType::Int64 {
                            indices.data_ptr::<i64>().add(index).read_unaligned()
                        } else {
                            i64::from(indices.data_ptr::<i32>().add(index).read_unaligned())
                        }
                    }
                };
                for tuple in (0..*count).rev() {
                    let mut target = 0;
                    for axis in 0..*depth {
                        let raw = read(tuple * depth + axis);
                        let bound = data.shape[axis] as i64;
                        let coord = if raw < 0 { raw + bound } else { raw };
                        if coord < 0 || coord >= bound {
                            return Err(failure(&format!(
                                "index {raw} in tuple {tuple} at axis {axis} is outside [{}, {bound})",
                                -bound
                            )));
                        }
                        target += coord * self.spec.data_steps[axis];
                    }
                    for offset in 0..*slice_len {
                        let linear = tuple * slice_len + offset;
                        link_update(target as usize + offset, linear);
                    }
                }
            }
        }
        if count == 0 {
            return Ok(());
        }
        let mut graph = self
            .graph
            .lock()
            .map_err(|_| failure("graph cache lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match graph.as_ref() {
            Some((cached, dtype, graph))
                if *cached == [count, update_count] && *dtype == data.dtype =>
            {
                graph
            }
            _ => {
                let shape = [1, 1, 1, count];
                let updates = [1, 1, 1, update_count.max(1)];
                let source = scatter_source(self.spec.reduction, data.dtype)?;
                let handle = word_shader(
                    &self.backend.builder_api,
                    [
                        (c"data", shape),
                        (c"values", updates),
                        (c"heads", shape),
                        (c"next", updates),
                    ],
                    shape,
                    &source,
                )?;
                &graph
                    .insert((
                        [count, update_count],
                        data.dtype,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .2
            }
        };
        let dummy = 0u32;
        let update = if update_count == 0 {
            &dummy
        } else {
            updates.data_ptr::<u32>()
        };
        // SAFETY: all source arrays and the output match the graph's validated shape.
        let status = unsafe {
            graph.handle.run(
                &[
                    data.data_ptr::<u32>().cast(),
                    update.cast(),
                    heads.as_ptr().cast(),
                    next.as_ptr().cast(),
                ],
                &[output.data_ptr_mut::<u32>().cast()],
                &mut error,
            )
        };
        if status != 0 {
            return Err(diagnostic(&format!("execute {}", self.spec.name), &error));
        }
        Ok(())
    }
}

fn scatter_word_width(reduction: ScatterReduction, dtype: DataType) -> Option<i32> {
    match (reduction, dtype) {
        (ScatterReduction::None, _) => words_per_element(dtype),
        (ScatterReduction::Mean, _) => None,
        (ScatterReduction::Add, DataType::Int64) => Some(2),
        (_, DataType::Float32) => Some(1),
        _ => None,
    }
}

fn scatter_source(reduction: ScatterReduction, dtype: DataType) -> Result<String> {
    if reduction == ScatterReduction::Add && dtype == DataType::Int64 {
        return Ok(ADD_INT64.to_owned());
    }
    let mut source = START.to_owned();
    match reduction {
        ScatterReduction::None => source.push_str("        bits = update;\n"),
        ScatterReduction::Add | ScatterReduction::Mul => {
            let arithmetic = if reduction == ScatterReduction::Add {
                '+'
            } else {
                '*'
            };
            source.push_str(&format!(
                "        float value = ucl::Reinterpret<int, float>(bits) {arithmetic} ucl::Reinterpret<int, float>(update);\n        bits = ucl::Reinterpret<float, int>(value);\n"
            ));
        }
        ScatterReduction::Max | ScatterReduction::Min => {
            source.push_str(COMPARE);
            let comparison = if reduction == ScatterReduction::Max {
                '>'
            } else {
                '<'
            };
            source.push_str(&format!(
                "          if (right {comparison} left) {{ bits = update; }}\n        }}\n"
            ));
        }
        ScatterReduction::Mean => {
            return Err(EpError::KernelFailed(
                "ML Drift scatter does not support mean reduction".into(),
            ));
        }
    }
    source.push_str(END);
    Ok(source)
}

// Drift word buffers carry INT64 as adjacent low/high 32-bit lanes. Follow
// the low lane's update chain and propagate carry without converting to float.
const ADD_INT64: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int4 result = args.data.Read(0, 0, slice);
  int4 starts = args.heads.Read(0, 0, slice);
  for (int lane = 0; lane < 4; lane += 2) {
    if (slice * 4 + lane >= args.output.Channels()) break;
    int index = starts[lane];
    uint low = ucl::Reinterpret<int, uint>(result[lane]);
    uint high = ucl::Reinterpret<int, uint>(result[lane + 1]);
    while (index >= 0) {
      int position = index % 4;
      int4 update = args.values.Read(0, 0, index / 4);
      uint sum = low + ucl::Reinterpret<int, uint>(update[position]);
      uint carry = sum < low ? 1u : 0u;
      high += ucl::Reinterpret<int, uint>(update[position + 1]) + carry;
      low = sum;
      index = args.next.Read(0, 0, index / 4)[position];
    }
    result[lane] = ucl::Reinterpret<uint, int>(low);
    result[lane + 1] = ucl::Reinterpret<uint, int>(high);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const START: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int4 result = args.data.Read(0, 0, slice);
  int4 starts = args.heads.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    if (slice * 4 + lane < args.output.Channels()) {
      int index = starts[lane];
      int bits = result[lane];
      while (index >= 0) {
        int4 packed_lanes = args.values.Read(0, 0, index / 4);
        int update = packed_lanes[index % 4];
"#;

const COMPARE: &str = r#"
        uint a = ucl::Reinterpret<int, uint>(bits);
        uint b = ucl::Reinterpret<int, uint>(update);
        if ((a & 0x7fffffffu) > 0x7f800000u || (b & 0x7fffffffu) > 0x7f800000u) {
          bits = 2143289344;
        } else {
          float left = ucl::Reinterpret<int, float>(bits);
          float right = ucl::Reinterpret<int, float>(update);
"#;

const END: &str = r#"
        int4 links = args.next.Read(0, 0, index / 4);
        index = links[index % 4];
      }
      result[lane] = bits;
    }
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const SCATTER_CHECKED: &str = r#"
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= GRID_X || gy >= GRID_Y) return;
  int slice = (ucl::GetGlobalId<2>() * GRID_Y + gy) * GRID_X + gx;
  if (slice >= args.output.Slices()) return;
  RESULT_TYPE result = args.data.Read(0, 0, slice);
  float4 failed = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; lane += LANE_STEP) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) break;
    int offset = word / WORD_WIDTH;
    int c = offset % DATA_C;
    int x = (offset / DATA_C) % DATA_W;
    int y = (offset / DATA_C / DATA_W) % DATA_H;
    int b = offset / DATA_C / DATA_W / DATA_H;
    if ((SCATTER_AXIS != 0 && b >= INDEX_B) || (SCATTER_AXIS != 1 && y >= INDEX_H) ||
        (SCATTER_AXIS != 2 && x >= INDEX_W) || (SCATTER_AXIS != 3 && c >= INDEX_C)) continue;
    int target = SCATTER_AXIS == 0 ? b : (SCATTER_AXIS == 1 ? y : (SCATTER_AXIS == 2 ? x : c));
    for (int i = 0; i < AXIS_LENGTH; ++i) {
      int index_b = SCATTER_AXIS == 0 ? i : b;
      int index_y = SCATTER_AXIS == 1 ? i : y;
      int index_x = SCATTER_AXIS == 2 ? i : x;
      int index_c = SCATTER_AXIS == 3 ? i : c;
      int element = ((index_b * INDEX_H + index_y) * INDEX_W + index_x) * INDEX_C + index_c;
      READ_INDEX
      if (selected == target) {
        UPDATE_VALUE
      }
    }
  }
  args.output.Write(result, 0, 0, slice);
  WRITE_STATUS
}
"#;

const READ_INT64_UPDATE: &str = r#"
        int packed_word = element * 2;
        int low_lane = packed_word % 4;
        int4 update = args.values.Read(0, 0, packed_word / 4);
"#;

const ADD_INT64_UPDATE: &str = r#"
        uint low = ucl::Reinterpret<int, uint>(result[lane]);
        uint high = ucl::Reinterpret<int, uint>(result[lane + 1]);
        uint sum = low + ucl::Reinterpret<int, uint>(update[low_lane]);
        high += ucl::Reinterpret<int, uint>(update[low_lane + 1]) + (sum < low ? 1u : 0u);
        result[lane] = ucl::Reinterpret<uint, int>(sum);
        result[lane + 1] = ucl::Reinterpret<uint, int>(high);
"#;
