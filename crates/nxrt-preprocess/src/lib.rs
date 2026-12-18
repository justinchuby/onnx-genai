//! Native model input preprocessing and media output encoding.
//!
//! This crate implements reusable image and audio preprocessing in Rust without
//! requiring ONNX Runtime Extensions. Model servers, CLIs, and other frontends
//! can share the same metadata-driven input transformations and output encoders.
//!
//! ## Prompt token expansion seam
//!
//! Image preprocessing returns an [`image::ImageTensorBundle`] containing every
//! metadata-declared named tensor and one expansion summary per source image.
//! After prompt tokenization, callers can pass
//! [`image::ImageTensorBundle::tiling_summary`] to
//! [`image::expand_image_placeholders`]. This replaces one placeholder per image
//! before the engine computes sequence length and allocates KV cache pages.

pub mod audio;
pub mod batching;
pub mod image;
pub mod video;
