//! Bit-preserving axis gather, with -1 selecting an all-zero output slot.

use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Result};

use super::{Backend, DeviceGraph, diagnostic, region::builder, word_buffer::with_word_buffers};

pub(super) struct WordGather {
    backend: Arc<Backend>,
    graph: Mutex<Option<([i32; 5], DeviceGraph)>>,
}

impl WordGather {
    pub(super) fn new(backend: Arc<Backend>) -> Self {
        Self {
            backend,
            graph: Mutex::new(None),
        }
    }

    pub(super) fn run(
        &self,
        input: &[u8],
        output: &mut [u8],
        shape: [usize; 3],
        lookup: &[i32],
        width: usize,
    ) -> Result<()> {
        if output.is_empty() {
            return Ok(());
        }
        let failure =
            |reason: &str| EpError::KernelFailed(format!("ML Drift word gather: {reason}"));
        let [outer, rows, inner] = shape;
        let checked_count = |dims: [usize; 3]| -> Option<usize> {
            if dims.contains(&0) {
                return Some(0);
            }
            dims.into_iter()
                .try_fold(1usize, |count, extent| count.checked_mul(extent))
                .filter(|&count| count <= (i32::MAX - 3) as usize)
        };
        let input_count =
            checked_count(shape).ok_or_else(|| failure("input exceeds GPU indexing limits"))?;
        let output_count = checked_count([outer, lookup.len(), inner])
            .ok_or_else(|| failure("output exceeds GPU indexing limits"))?;
        let input_words = input.len().div_ceil(4).max(1);
        let output_words = output.len().div_ceil(4);
        let mut key = [0; 5];
        for (value, extent) in key
            .iter_mut()
            .zip([outer, rows, inner, lookup.len(), width])
        {
            *value =
                i32::try_from(extent).map_err(|_| failure("extent exceeds GPU indexing limits"))?;
        }
        if !matches!(width, 1 | 2 | 4 | 8)
            || input_count.checked_mul(width) != Some(input.len())
            || output_count.checked_mul(width) != Some(output.len())
            || input_words.max(output_words) > (i32::MAX - 3) as usize
            || lookup.iter().any(|&index| index < -1 || index >= key[1])
        {
            return Err(failure(
                "storage length, element width or row index does not match the GPU gather geometry",
            ));
        }

        let mut error = [0; 1024];
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                let grid = builder::word_grid(output_words);
                let [gx, gy, _] = grid;
                let shader = SOURCE
                    .replace("GRID_X", &gx.to_string())
                    .replace("GRID_Y", &gy.to_string())
                    .replace("WIDTH_BYTES", &width.to_string())
                    .replace("ELEMENTS", &output_count.to_string())
                    .replace("INPUT_ROWS", &rows.to_string())
                    .replace("INNER", &inner.to_string());
                let handle = builder::word_shader_grid(
                    &self.backend.builder_api,
                    [
                        (c"input", [1, 1, 1, input_words as i32]),
                        (c"lookup", [1, 1, 1, key[3]]),
                    ],
                    [1, 1, 1, output_words as i32],
                    Some(grid),
                    &shader,
                )?;
                &cache
                    .insert((
                        key,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let run = |source: *const u32, destination: *mut u32| {
            // SAFETY: buffers span the compiled ports and stay live through synchronous completion.
            let status = unsafe {
                (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [source.cast(), lookup.as_ptr().cast()].as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if status != 0 {
                return Err(diagnostic("execute word gather", &error));
            }
            Ok(())
        };
        // SAFETY: the mutable slice covers the dense result and does not alias the input.
        unsafe { with_word_buffers(input, output.as_mut_ptr(), output.len(), run) }
    }
}

const SOURCE: &str = r#"
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= GRID_X || gy >= GRID_Y) return;
  int slice = (ucl::GetGlobalId<2>() * GRID_Y + gy) * GRID_X + gx;
  if (slice >= args.output.Slices()) return;
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    int width = WIDTH_BYTES;
    if (width < 4) {
      uint packed_bits = 0u;
      int per_word = 4 / width;
      uint bits_per_element = ucl::Convert<uint>(8 * width);
      uint mask = (1u << bits_per_element) - 1u;
      for (int part = 0; part < per_word; ++part) {
        int element = word * per_word + part;
        if (element >= ELEMENTS) continue;
        int flat_row = element / INNER;
        int row = flat_row % args.lookup.Channels();
        int selected = args.lookup.Read(0, 0, row / 4)[row % 4];
        if (selected < 0) continue;
        int batch = flat_row / args.lookup.Channels();
        int source = (batch * INPUT_ROWS + selected) * INNER + element % INNER;
        int source_word = source / per_word;
        int bits = args.input.Read(0, 0, source_word / 4)[source_word % 4];
        uint shift = ucl::Convert<uint>(source % per_word) * bits_per_element;
        uint value = (ucl::Reinterpret<int, uint>(bits) >> shift) & mask;
        packed_bits |= value << (ucl::Convert<uint>(part) * bits_per_element);
      }
      result[lane] = ucl::Reinterpret<uint, int>(packed_bits);
    } else {
      int words_per_element = width / 4;
      int element = word / words_per_element;
      int flat_row = element / INNER;
      int row = flat_row % args.lookup.Channels();
      int selected = args.lookup.Read(0, 0, row / 4)[row % 4];
      if (selected < 0) continue;
      int batch = flat_row / args.lookup.Channels();
      int source = (batch * INPUT_ROWS + selected) * INNER + element % INNER;
      int source_word = source * words_per_element + word % words_per_element;
      result[lane] = args.input.Read(0, 0, source_word / 4)[source_word % 4];
    }
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    #[ignore = "requires a built Drift Metal backend and a Metal device"]
    fn word_gather_rolls_over_into_third_dispatch_axis() {
        let path =
            PathBuf::from(std::env::var_os(crate::BACKEND_PATH).expect("select the Metal backend"));
        let kernel = WordGather::new(Arc::new(Backend::load(&path).unwrap()));
        // Four words per slice, two words per element. One slice beyond the XY plane.
        let elements = 2 * (1024 * 1024 + 1);
        let input: Vec<_> = (0..elements as u64)
            .flat_map(|i| (i ^ 0xfedc_ba98_7654_3210).to_le_bytes())
            .collect();
        let mut output = vec![0; input.len()];
        kernel
            .run(&input, &mut output, [1, 1, elements], &[0], 8)
            .unwrap();
        assert_eq!(output, input);
    }
}
