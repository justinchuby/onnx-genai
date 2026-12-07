//! Shared pixel format contract for ONNX ImageDecoder.

use crate::{Attribute, Node};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PixelFormat {
    Rgb,
    Bgr,
    Grayscale,
}

impl PixelFormat {
    pub fn from_node(node: &Node) -> Result<Self, String> {
        match node.attr("pixel_format") {
            None => Ok(Self::Rgb),
            Some(Attribute::String(format)) => match format.as_slice() {
                b"RGB" => Ok(Self::Rgb),
                b"BGR" => Ok(Self::Bgr),
                b"Grayscale" => Ok(Self::Grayscale),
                _ => Err(format!(
                    "pixel_format {:?} must be RGB, BGR, or Grayscale",
                    String::from_utf8_lossy(format)
                )),
            },
            Some(other) => Err(format!("pixel_format must be a string, got {other:?}")),
        }
    }

    pub fn channels(self) -> usize {
        match self {
            Self::Rgb | Self::Bgr => 3,
            Self::Grayscale => 1,
        }
    }
}
