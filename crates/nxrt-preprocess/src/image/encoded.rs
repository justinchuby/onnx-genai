//! Explicit byte boundaries for ordered encoded images, independent of format.
use std::num::NonZeroUsize;

use anyhow::{Context, ensure};

use super::MAX_IMAGE_COUNT;

/// An owned concatenation with one start offset per image and a final end.
///
/// Offsets describe original encoded files; they are not dimensions, frame
/// indices, or image-format signatures. The constructor checks the complete
/// byte/count budget before allocating the concatenation.
#[derive(Debug)]
pub struct EncodedImageBatch {
    bytes: Vec<u8>,
    offsets: Vec<i64>,
}

impl EncodedImageBatch {
    /// Preserve file order and exact bytes within a caller-owned input budget.
    pub fn from_images<B: AsRef<[u8]>>(
        images: &[B],
        max_encoded_bytes: NonZeroUsize,
    ) -> anyhow::Result<Self> {
        ensure!(
            !images.is_empty() && images.len() <= MAX_IMAGE_COUNT,
            "encoded image batch contains {} images; provide between 1 and {MAX_IMAGE_COUNT} images",
            images.len()
        );
        let mut total = 0usize;
        for (index, image) in images.iter().enumerate() {
            let bytes = image.as_ref();
            ensure!(
                !bytes.is_empty(),
                "encoded image {index} is empty; provide a complete encoded image file"
            );
            total = total.checked_add(bytes.len()).context(
                "encoded image batch byte extent overflows; reduce the number or size of files",
            )?;
            ensure!(
                total <= max_encoded_bytes.get(),
                "encoded image batch needs {total} bytes, above its {}-byte request budget; reduce the files or raise the explicit input budget",
                max_encoded_bytes.get()
            );
        }
        i64::try_from(total).context(
            "encoded image batch cannot fit its int64 offset contract; reduce the files",
        )?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(total).context(
            "allocate admitted encoded image concatenation; free Host memory or reduce the batch",
        )?;
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(images.len() + 1).context(
            "allocate bounded encoded image offsets; free Host memory or reduce the batch",
        )?;
        offsets.push(0);
        for image in images {
            bytes.extend_from_slice(image.as_ref());
            offsets.push(i64::try_from(bytes.len())?);
        }
        Ok(Self { bytes, offsets })
    }

    /// Transfer both required parts to the declared byte and offset inputs.
    pub fn into_parts(self) -> (Vec<u8>, Vec<i64>) {
        (self.bytes, self.offsets)
    }
}

/// Validate all boundaries and borrow each complete file without copying bytes.
pub fn indexed_encoded_images<'a>(
    bytes: &'a [u8],
    offsets: &[i64],
) -> anyhow::Result<Vec<&'a [u8]>> {
    ensure!(
        (2..=MAX_IMAGE_COUNT + 1).contains(&offsets.len()),
        "encoded image offsets contain {} boundaries; provide one start per image and a final end for 1 through {MAX_IMAGE_COUNT} images",
        offsets.len()
    );
    ensure!(
        offsets[0] == 0,
        "encoded image offsets must start at zero, observed {}; correct the declared offset input",
        offsets[0]
    );
    let final_offset = i64::try_from(bytes.len())
        .context("encoded image bytes exceed the int64 offset contract")?;
    ensure!(
        offsets.last() == Some(&final_offset),
        "encoded image offsets must end at the exact byte extent {final_offset}; correct the declared offset input"
    );
    for (index, pair) in offsets.windows(2).enumerate() {
        ensure!(
            pair[0] >= 0 && pair[0] < pair[1] && pair[1] <= final_offset,
            "encoded image {index} has invalid boundaries [{}, {}); use strictly increasing nonempty ranges within {final_offset} bytes",
            pair[0],
            pair[1]
        );
    }
    let mut images = Vec::new();
    images.try_reserve_exact(offsets.len() - 1).context(
        "allocate bounded encoded image views; free Host memory or reduce the image count",
    )?;
    for pair in offsets.windows(2) {
        images.push(&bytes[usize::try_from(pair[0])?..usize::try_from(pair[1])?]);
    }
    Ok(images)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoded_files_keep_exact_bytes_order_and_borrow_original_storage() {
        let files: [&[u8]; 3] = [b"\x89PNG\r\n", b"RIFF\0\xff", b"\xff\xd8\xff"];
        let budget = NonZeroUsize::new(files.iter().map(|file| file.len()).sum()).unwrap();
        let (bytes, offsets) = EncodedImageBatch::from_images(&files, budget)
            .unwrap()
            .into_parts();
        let views = indexed_encoded_images(&bytes, &offsets).unwrap();
        assert_eq!(views, files);
        assert_eq!(offsets, [0, 6, 12, 15]);
        for (view, offset) in views.iter().zip(&offsets) {
            assert_eq!(view.as_ptr(), bytes[*offset as usize..].as_ptr());
        }
    }

    #[test]
    fn malformed_boundaries_refuse_without_slicing_or_format_guessing() {
        for offsets in [
            vec![],
            vec![0],
            vec![1, 4],
            vec![0, 3],
            vec![0, 0, 4],
            vec![0, -1, 4],
            vec![0, 5, 4],
        ] {
            let error = indexed_encoded_images(b"abcd", &offsets).unwrap_err();
            assert!(error.to_string().contains("encoded image"), "{error:#}");
        }
        assert!(indexed_encoded_images(b"", &[0, 0]).is_err());
        assert!(indexed_encoded_images(b"x", &vec![0; MAX_IMAGE_COUNT + 2]).is_err());
    }

    #[test]
    fn complete_batch_budget_and_nonempty_count_are_checked() {
        let budget = NonZeroUsize::new(3).unwrap();
        let error = EncodedImageBatch::from_images(&[b"ab", b"cd"], budget).unwrap_err();
        assert!(error.to_string().contains("4 bytes"), "{error:#}");
        assert!(EncodedImageBatch::from_images(&[b""], budget).is_err());
        assert!(EncodedImageBatch::from_images::<&[u8]>(&[], budget).is_err());
        assert!(EncodedImageBatch::from_images(&vec![b"x"; MAX_IMAGE_COUNT + 1], budget).is_err());
        let batch = EncodedImageBatch::from_images(&[b"abc"], budget).unwrap();
        let (bytes, offsets) = batch.into_parts();
        assert_eq!(indexed_encoded_images(&bytes, &offsets).unwrap(), [b"abc"]);
    }
}
