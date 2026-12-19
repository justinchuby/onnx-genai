//! Metadata-driven RGB image preprocessing.

mod config;
mod decode;
pub use decode::{InvalidEncodedImage, encoded_image_dimensions};
mod encoded;
mod grid;
mod grouped;
pub mod packed;
mod unpadded;

pub use config::{
    ImageLayout, ImagePreprocessConfig, ImageTilingConfig, ImageTilingSummary, Interpolation,
    Normalization, ResizeMode, ThumbnailPosition, TileGrid, TilingMode, TokenExpansionConfig,
    expand_image_placeholders,
};
pub use encoded::{EncodedImageBatch, indexed_encoded_images};
pub use grid::{ImageGridPlan, PlannedEncodedImage};
pub use grouped::{GroupedVisionBundle, GroupedVisionPreprocessor, MediaItem, MediaRequest};
pub use packed::{
    ImageExpansionSummary, ImageTensorBundle, ImageTensorDType, ImageTensorData, NamedImageTensor,
};
const CHANNELS: usize = 3;
/// Maximum images in one preprocessing batch, checked before decoding files.
pub const MAX_IMAGE_COUNT: usize = 1_024;
/// Hard ceiling for decoded and resized image area, in pixels.
pub const MAX_IMAGE_PIXELS: usize = 16 * 1024 * 1024;
pub(super) const MAX_TENSOR_ELEMENTS: usize = 64 * 1024 * 1024;
const MAX_IMAGE_OUTPUTS: usize = 64;
const MAX_IMAGE_TRANSFORMS: usize = 64;
const MAX_TILES_PER_IMAGE: usize = 4_096;
const MAX_ASPECT_RATIOS: usize = 4_096;

mod tiling;

mod pillow;
mod transform;

mod program;
pub use program::ImagePreprocessor;
use program::{CoordinateOrder, PatchChannelOrder, PatchTemporalOrder, PatchifySpec};
