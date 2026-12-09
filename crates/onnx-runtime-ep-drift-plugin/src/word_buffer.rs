//! Raw tensor transfers through backends with word-aligned buffer ports.

use onnx_runtime_ep_api::Result;

pub(super) struct WordInput<'a> {
    bytes: &'a [u8],
    staging: Vec<u32>,
}

impl<'a> WordInput<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        let mut staging = Vec::new();
        if bytes.is_empty()
            || !bytes.len().is_multiple_of(4)
            || !bytes.as_ptr().cast::<u32>().is_aligned()
        {
            staging.resize(bytes.len().div_ceil(4).max(1), 0);
            // SAFETY: staging holds every input byte and any required padding.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    staging.as_mut_ptr().cast(),
                    bytes.len(),
                );
            }
        }
        Self { bytes, staging }
    }

    pub(super) fn words(&self) -> &[u32] {
        if !self.staging.is_empty() {
            return &self.staging;
        }
        // SAFETY: construction stages empty, partial or unaligned input. The
        // remaining input spans complete aligned words and is borrowed here.
        unsafe { std::slice::from_raw_parts(self.bytes.as_ptr().cast(), self.bytes.len() / 4) }
    }

    pub(super) fn as_ptr(&self) -> *const u32 {
        if self.staging.is_empty() {
            self.bytes.as_ptr().cast()
        } else {
            self.staging.as_ptr()
        }
    }
}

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
    let source = WordInput::new(input);
    // SAFETY: the caller guarantees writable, disjoint output for this call.
    unsafe { with_word_output(output, output_bytes, |dst| run(source.as_ptr(), dst)) }
}

/// # Safety
/// The destination must be writable for `output_bytes` bytes for the duration
/// of the call. The callback may only write the supplied word array and must
/// complete all accesses before returning.
pub(super) unsafe fn with_word_output(
    output: *mut u8,
    output_bytes: usize,
    run: impl FnOnce(*mut u32) -> Result<()>,
) -> Result<()> {
    let output_words = output_bytes.div_ceil(4);
    let mut staged_output = Vec::<u32>::new();
    let destination = if !output_bytes.is_multiple_of(4) || !output.cast::<u32>().is_aligned() {
        staged_output.resize(output_words, 0);
        staged_output.as_mut_ptr()
    } else {
        output.cast()
    };
    run(destination)?;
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
