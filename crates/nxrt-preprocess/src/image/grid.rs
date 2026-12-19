use anyhow::{Context, ensure};
use std::{borrow::Cow, num::NonZeroUsize};

use super::{
    Interpolation, MAX_IMAGE_PIXELS, Normalization,
    decode::ImageDecodeBudget,
    program::{ValueOp, validate_image_dimensions},
    transform::{normalize_tile, pixel_area_dimensions, resize_rgb},
};

/// One encoded image and its aligned, no-padding resize. The bytes cannot be
/// replaced after planning; callers can admit the grid before decoding pixels.
pub struct PlannedEncodedImage<'a> {
    bytes: Cow<'a, [u8]>,
    grid: ImageGridPlan,
}

impl<'a> PlannedEncodedImage<'a> {
    pub fn for_pixel_area_resize(
        bytes: &'a [u8],
        max_encoded_bytes: NonZeroUsize,
        patch_size: usize,
        merge_size: usize,
        min_pixels: usize,
        max_pixels: usize,
    ) -> anyhow::Result<Self> {
        Self::for_pixel_area_resize_with_bytes(
            Cow::Borrowed(bytes),
            max_encoded_bytes,
            patch_size,
            merge_size,
            min_pixels,
            max_pixels,
        )
    }

    /// Plan owned or borrowed bytes without copying them.
    pub fn for_pixel_area_resize_with_bytes(
        bytes: Cow<'a, [u8]>,
        max_encoded_bytes: NonZeroUsize,
        patch_size: usize,
        merge_size: usize,
        min_pixels: usize,
        max_pixels: usize,
    ) -> anyhow::Result<Self> {
        ensure!(
            !bytes.is_empty() && bytes.len() <= max_encoded_bytes.get(),
            "encoded image needs {} bytes, outside its nonempty {}-byte input budget; supply a smaller complete file",
            bytes.len(),
            max_encoded_bytes.get(),
        );
        ensure!(
            min_pixels > 0 && min_pixels <= max_pixels && max_pixels <= MAX_IMAGE_PIXELS,
            "planned image pixel area {min_pixels}..={max_pixels} must be nonempty and within 1..={MAX_IMAGE_PIXELS}; use a supported pixel range",
        );
        let source = ImageDecodeBudget::new().dimensions(&bytes)?;
        let grid = ImageGridPlan::for_pixel_area_resize(
            source, patch_size, merge_size, min_pixels, max_pixels,
        )?;
        Ok(Self { bytes, grid })
    }

    pub fn grid(&self) -> ImageGridPlan {
        self.grid
    }

    /// Decode this image into a single RGB Float32 NCHW tensor at the plan's
    /// exact pixel dimensions, with no crop, tiling, padding, or second resize.
    pub fn into_nchw(
        self,
        interpolation: Interpolation,
        normalization: &Normalization,
    ) -> anyhow::Result<([usize; 4], Vec<f32>)> {
        let operations = match *normalization {
            Normalization::ZeroToOne => vec![ValueOp::Divide(255.0)],
            Normalization::MeanStd { mean, std } => {
                ensure!(
                    mean.into_iter().all(f32::is_finite)
                        && std.into_iter().all(|n| n.is_finite() && n > 0.0),
                    "planned image normalization requires finite RGB means and positive finite standard deviations"
                );
                vec![ValueOp::Divide(255.0), ValueOp::Normalize { mean, std }]
            }
        };
        let (width, height) = self.grid.pixel_dimensions();
        let decoded = ImageDecodeBudget::new().decode(&self.bytes, 0)?;
        let resized = resize_rgb(&decoded.to_rgb8(), width, height, interpolation)?;
        let (width, height) = (width as usize, height as usize);
        let pixels = normalize_tile(&resized, width, height, &operations)?;
        Ok(([1, super::CHANNELS, height, width], pixels))
    }
}

/// Spatial geometry of one resized image, before any temporal packing or padding.
///
/// Pixel and grid dimensions are ordered `(width, height)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGridPlan {
    pixels: (u32, u32),
    patches: (usize, usize),
    merged: (usize, usize),
}

impl ImageGridPlan {
    /// Fit without padding: cap the longest edge, then round each edge up to a
    /// whole merge group. The declared edge limit must itself be aligned.
    pub fn for_longest_edge_resize(
        source_pixels: (u32, u32),
        patch_size: usize,
        merge_size: usize,
        max_edge: u32,
    ) -> anyhow::Result<Self> {
        let (width, height) = source_pixels;
        validate_image_dimensions(width, height, "source image grid")?;
        let alignment = patch_size
            .checked_mul(merge_size)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .context(
                "longest-edge resize requires a positive patch/merge alignment within uint32",
            )?;
        ensure!(
            max_edge > 0 && max_edge.is_multiple_of(alignment),
            "longest-edge limit {max_edge} must be a positive multiple of the {alignment}-pixel patch/merge alignment"
        );
        let longest = u64::from(width.max(height));
        let scale = longest.min(u64::from(max_edge));
        let alignment = u64::from(alignment);
        let align =
            |n: u32| ((u64::from(n) * scale).div_ceil(longest * alignment) * alignment) as u32;
        Self::from_resized_dimensions((align(width), align(height)), patch_size, merge_size)
    }

    /// Validate already-resolved pixels against the projector's spatial layout.
    pub fn from_resized_dimensions(
        pixels: (u32, u32),
        patch_size: usize,
        merge_size: usize,
    ) -> anyhow::Result<Self> {
        let (width, height) = pixels;
        validate_image_dimensions(width, height, "resized image grid")?;
        ensure!(
            patch_size > 0,
            "image grid patch_size must be greater than zero"
        );
        ensure!(
            merge_size > 0,
            "image grid merge_size must be greater than zero"
        );
        let (width, height) = (width as usize, height as usize);
        ensure!(
            width.is_multiple_of(patch_size) && height.is_multiple_of(patch_size),
            "image dimensions {width}x{height} are not divisible by declared patch_size {patch_size}; align both pixel dimensions before patchification"
        );
        let (patches_w, patches_h) = (width / patch_size, height / patch_size);
        ensure!(
            patches_w.is_multiple_of(merge_size) && patches_h.is_multiple_of(merge_size),
            "image patch grid {patches_w}x{patches_h} is not divisible by merge_size {merge_size}; resize to whole spatial merge groups"
        );
        Ok(Self {
            pixels,
            patches: (patches_w, patches_h),
            merged: (patches_w / merge_size, patches_h / merge_size),
        })
    }

    /// Resolve the existing pixel-area resize with alignment derived from the
    /// patch and merge sizes. Attention windows do not change this alignment.
    pub fn for_pixel_area_resize(
        source_pixels: (u32, u32),
        patch_size: usize,
        merge_size: usize,
        min_pixels: usize,
        max_pixels: usize,
    ) -> anyhow::Result<Self> {
        let (width, height) = source_pixels;
        validate_image_dimensions(width, height, "source image grid")?;
        ensure!(
            patch_size > 0 && merge_size > 0,
            "image grid requires positive patch_size and merge_size; got {patch_size} and {merge_size}"
        );
        ensure!(
            min_pixels > 0 && min_pixels <= max_pixels && min_pixels <= MAX_IMAGE_PIXELS,
            "image grid requires 0 < min_pixels <= max_pixels and min_pixels <= {MAX_IMAGE_PIXELS}; got {min_pixels} and {max_pixels}"
        );
        let alignment = patch_size.checked_mul(merge_size).with_context(|| {
            format!("image grid alignment overflows for patch_size {patch_size} and merge_size {merge_size}; reduce either size")
        })?;
        let pixel_limit = max_pixels.min(MAX_IMAGE_PIXELS);
        ensure!(
            alignment <= pixel_limit / alignment,
            "image grid alignment {alignment} cannot fit a single merge group within the {pixel_limit}-pixel limit; use a larger pixel budget or smaller patch/merge sizes"
        );
        let area = |(width, height)| u64::from(width) * u64::from(height);
        let original = pixel_area_dimensions(width, height, min_pixels, max_pixels, alignment)?;
        // A tighter resize budget can round down to a different grid below the minimum.
        let pixels = if max_pixels > pixel_limit && area(original) > pixel_limit as u64 {
            pixel_area_dimensions(width, height, min_pixels, pixel_limit, alignment)?
        } else {
            original
        };
        let area = area(pixels);
        ensure!(
            (min_pixels as u64..=pixel_limit as u64).contains(&area),
            "image grid aligned resize of {width}x{height} produced {}x{} ({area} pixels), outside {min_pixels}..={pixel_limit}; adjust the pixel budget or resize the source image",
            pixels.0,
            pixels.1
        );
        Self::from_resized_dimensions(pixels, patch_size, merge_size)
    }

    pub fn pixel_dimensions(&self) -> (u32, u32) {
        self.pixels
    }

    pub fn patch_grid(&self) -> (usize, usize) {
        self.patches
    }

    pub fn patch_count(&self) -> usize {
        // Grid products cannot exceed the validated pixel area.
        self.patches.0 * self.patches.1
    }

    pub fn merged_grid(&self) -> (usize, usize) {
        self.merged
    }

    /// Number of projector feature rows for this image's spatial grid.
    pub fn merged_feature_count(&self) -> usize {
        self.merged.0 * self.merged.1
    }
}
