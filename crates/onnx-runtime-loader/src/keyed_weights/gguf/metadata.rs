//! Borrowed GGUF facts. Reading an array never materializes its elements.
use super::{Reader, header};
use crate::LoaderError;

/// Scalar wire types supported as array elements by this reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufScalarType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}
impl GgufScalarType {
    fn from_wire(kind: u32) -> Result<Self, String> {
        Ok(match kind {
            0 => Self::Uint8,
            1 => Self::Int8,
            2 => Self::Uint16,
            3 => Self::Int16,
            4 => Self::Uint32,
            5 => Self::Int32,
            6 => Self::Float32,
            7 => Self::Bool,
            8 => Self::String,
            10 => Self::Uint64,
            11 => Self::Int64,
            12 => Self::Float64,
            _ => {
                return Err(format!(
                    "invalid GGUF scalar/array element type {kind}; use a defined scalar type, not nested arrays"
                ));
            }
        })
    }
    pub const fn wire_type(self) -> u32 {
        self as u32
    }
}

/// Exact wire values borrowed from the caller's admitted header. Semantics
/// (e.g. finite positive dimensions or scales) are checked by their consumers.
#[derive(Debug, Clone, Copy)]
pub enum GgufMetadataValue<'a> {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(&'a str),
    Array(GgufMetadataArray<'a>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}
impl GgufMetadataValue<'_> {
    pub const fn wire_type(self) -> u32 {
        match self {
            Self::Uint8(_) => 0,
            Self::Int8(_) => 1,
            Self::Uint16(_) => 2,
            Self::Int16(_) => 3,
            Self::Uint32(_) => 4,
            Self::Int32(_) => 5,
            Self::Float32(_) => 6,
            Self::Bool(_) => 7,
            Self::String(_) => 8,
            Self::Array(_) => 9,
            Self::Uint64(_) => 10,
            Self::Int64(_) => 11,
            Self::Float64(_) => 12,
        }
    }
}

/// A validated typed span, including the type of an empty array. Fields are
/// private so neither nested element types nor unvalidated spans can be made.
#[derive(Clone, Copy)]
pub struct GgufMetadataArray<'a> {
    element_type: GgufScalarType,
    count: usize,
    data: &'a [u8],
}
impl std::fmt::Debug for GgufMetadataArray<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufMetadataArray")
            .field("element_type", &self.element_type)
            .field("len", &self.count)
            .finish_non_exhaustive()
    }
}
impl<'a> GgufMetadataArray<'a> {
    pub const fn element_type(self) -> GgufScalarType {
        self.element_type
    }
    pub const fn len(self) -> usize {
        self.count
    }
    pub const fn is_empty(self) -> bool {
        self.count == 0
    }
    /// Decode borrowed elements in order without allocating an element vector.
    /// A malformed element is an error item, never normal iterator exhaustion.
    pub fn iter(self) -> impl Iterator<Item = Result<GgufMetadataValue<'a>, LoaderError>> {
        let mut reader = Reader {
            rest: self.data,
            length: self.data.len(),
        };
        let mut next = 0usize;
        std::iter::from_fn(move || {
            if next == self.count {
                return None;
            }
            let index = next;
            next += 1;
            let result = reader.scalar(self.element_type).map_err(|error| {
                LoaderError::GraphBuild(format!(
                    "GGUF {:?} array element {index}: {error}; restore the original validated header",
                    self.element_type
                ))
            });
            if result.is_err() {
                next = self.count;
            }
            Some(result)
        })
    }
}

impl<'a> Reader<'a> {
    fn fixed<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.take(N)?
            .try_into()
            .map_err(|_| "GGUF scalar width differs from its declared wire type".into())
    }
    fn boolean(value: u8) -> Result<bool, String> {
        match value {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(format!(
                "GGUF BOOL byte {value} is not 0 or 1; re-export a valid boolean"
            )),
        }
    }
    fn scalar(&mut self, kind: GgufScalarType) -> Result<GgufMetadataValue<'a>, String> {
        use GgufMetadataValue as V;
        Ok(match kind {
            GgufScalarType::Uint8 => V::Uint8(u8::from_le_bytes(self.fixed()?)),
            GgufScalarType::Int8 => V::Int8(i8::from_le_bytes(self.fixed()?)),
            GgufScalarType::Uint16 => V::Uint16(u16::from_le_bytes(self.fixed()?)),
            GgufScalarType::Int16 => V::Int16(i16::from_le_bytes(self.fixed()?)),
            GgufScalarType::Uint32 => V::Uint32(u32::from_le_bytes(self.fixed()?)),
            GgufScalarType::Int32 => V::Int32(i32::from_le_bytes(self.fixed()?)),
            GgufScalarType::Float32 => V::Float32(f32::from_le_bytes(self.fixed()?)),
            GgufScalarType::Bool => V::Bool(Self::boolean(self.fixed::<1>()?[0])?),
            GgufScalarType::String => V::String(self.string()?),
            GgufScalarType::Uint64 => V::Uint64(u64::from_le_bytes(self.fixed()?)),
            GgufScalarType::Int64 => V::Int64(i64::from_le_bytes(self.fixed()?)),
            GgufScalarType::Float64 => V::Float64(f64::from_le_bytes(self.fixed()?)),
        })
    }
    pub(super) fn value(&mut self, kind: u32) -> Result<GgufMetadataValue<'a>, String> {
        if kind != 9 {
            return self.scalar(GgufScalarType::from_wire(kind)?);
        }
        let element_type = GgufScalarType::from_wire(self.u32()?)?;
        let count = self.size()?;
        let start = self.rest;
        let data = if let Some(width) = header::scalar_width(element_type.wire_type()) {
            let bytes = count
                .checked_mul(width)
                .ok_or("GGUF metadata array size overflows; reduce its element count")?;
            let data = self.take(bytes)?;
            if element_type == GgufScalarType::Bool {
                for (index, &value) in data.iter().enumerate() {
                    Self::boolean(value)
                        .map_err(|error| format!("array element {index}: {error}"))?;
                }
            }
            data
        } else {
            for _ in 0..count {
                self.string()?;
            }
            &start[..start.len() - self.rest.len()]
        };
        Ok(GgufMetadataValue::Array(GgufMetadataArray {
            element_type,
            count,
            data,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn array_iterator_propagates_a_decode_error_after_a_successful_element() {
        // Deliberately violate the private constructor invariant to pin the
        // iterator's error protocol independently of header validation.
        let bytes = 7u64.to_le_bytes();
        let array = GgufMetadataArray {
            element_type: GgufScalarType::Uint64,
            count: 2,
            data: &bytes,
        };
        let mut values = array.iter();
        assert!(matches!(
            values.next().unwrap().unwrap(),
            GgufMetadataValue::Uint64(7)
        ));
        let error = values.next().unwrap().unwrap_err().to_string();
        assert!(
            error.contains("array element 1") && error.contains("truncated"),
            "{error}"
        );
        assert!(values.next().is_none());
    }
}
