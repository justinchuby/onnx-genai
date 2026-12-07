//! Raw tensor transfers through backends with word-aligned buffer ports.

use onnx_runtime_ep_api::Result;

/// Pad partial or unaligned words without converting element values.
/// The empty source still provides a zero word for GPU fill operations.
///
/// # Safety
///
/// The destination must be writable for `output_bytes` bytes for the duration
/// of the call and must not alias the input. The callback must not retain pointers.
pub(super) unsafe fn with_word_buffers(
    input: &[u8],
    output: *mut u8,
    output_bytes: usize,
    run: impl FnOnce(*const u32, *mut u32) -> Result<()>,
) -> Result<()> {
    let input_words = input.len().div_ceil(4).max(1);
    let output_words = output_bytes.div_ceil(4);
    let mut staged_input = Vec::<u32>::new();
    let source =
        if input.is_empty() || input.len() % 4 != 0 || !input.as_ptr().cast::<u32>().is_aligned() {
            staged_input.resize(input_words, 0);
            // SAFETY: staging holds every input byte, plus any tail padding.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    input.as_ptr(),
                    staged_input.as_mut_ptr().cast(),
                    input.len(),
                );
            }
            staged_input.as_ptr()
        } else {
            input.as_ptr().cast()
        };
    let mut staged_output = Vec::<u32>::new();
    let destination = if output_bytes % 4 != 0 || !output.cast::<u32>().is_aligned() {
        staged_output.resize(output_words, 0);
        staged_output.as_mut_ptr()
    } else {
        output.cast()
    };
    run(source, destination)?;
    if !staged_output.is_empty() {
        // SAFETY: both buffers span the logical output byte range.
        unsafe {
            std::ptr::copy_nonoverlapping(
                staged_output.as_ptr().cast::<u8>(),
                output,
                output_bytes,
            );
        }
    }
    Ok(())
}
