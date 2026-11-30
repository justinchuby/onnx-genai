use onnx_runtime_loader::{
    GgufHeaderSource, GgufMetadataValue, gguf_index, gguf_views, scan_gguf_header,
};
use std::io;

fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}
fn tensor(bytes: &mut Vec<u8>, name: &str, dimensions: &[u64], encoding: u32, offset: u64) {
    string(bytes, name);
    bytes.extend_from_slice(&(dimensions.len() as u32).to_le_bytes());
    for dimension in dimensions {
        bytes.extend_from_slice(&dimension.to_le_bytes());
    }
    bytes.extend_from_slice(&encoding.to_le_bytes());
    bytes.extend_from_slice(&offset.to_le_bytes());
}
fn fixture(packed: bool) -> (Vec<u8>, usize) {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(if packed { 1u64 } else { 2 }).to_le_bytes());
    bytes.extend_from_slice(&5u64.to_le_bytes());
    for (name, value) in [("general.type", "adapter"), ("adapter.type", "lora")] {
        string(&mut bytes, name);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        string(&mut bytes, value);
    }
    string(&mut bytes, "adapter.lora.alpha");
    bytes.extend_from_slice(&6u32.to_le_bytes());
    bytes.extend_from_slice(&(-2f32).to_le_bytes());
    string(&mut bytes, "general.alignment");
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&64u32.to_le_bytes());
    string(&mut bytes, "general.quantization_version");
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&2u32.to_le_bytes());
    if packed {
        tensor(&mut bytes, "projection.weight.lora_a", &[32, 2], 2, 0);
    } else {
        tensor(&mut bytes, "projection.weight.lora_a", &[3, 2], 0, 0);
        tensor(&mut bytes, "projection.weight.lora_b", &[2, 4], 1, 64);
    }
    let header = bytes.len();
    bytes.resize(header.next_multiple_of(64), 0);
    bytes.resize(bytes.len() + if packed { 36 } else { 80 }, 0);
    (bytes, header)
}
#[derive(Debug)]
struct Refused;
impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("header staging admission refused before read")
    }
}
impl std::error::Error for Refused {}
struct Source<'a> {
    bytes: &'a [u8],
    position: usize,
    ceiling: usize,
}
impl GgufHeaderSource for Source<'_> {
    fn read_exact_bytes(&mut self, length: usize) -> io::Result<&[u8]> {
        let end = self
            .position
            .checked_add(length)
            .ok_or_else(|| io::Error::other("source position overflow"))?;
        if end > self.ceiling {
            return Err(io::Error::other(Refused));
        }
        let slice = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        self.position = end;
        Ok(slice)
    }
    fn position(&self) -> usize {
        self.position
    }
}

#[test]
fn gguf_framing_and_index_read_no_alignment_or_payload_and_match_real_views() {
    for packed in [false, true] {
        let (bytes, header_len) = fixture(packed);
        let mut source = Source {
            bytes: &bytes,
            position: 0,
            ceiling: header_len,
        };
        assert_eq!(scan_gguf_header(&mut source).unwrap(), header_len);
        assert_eq!(
            source.position, header_len,
            "framing must stop before padding/payload"
        );
        let index = gguf_index(&bytes[..header_len], bytes.len() as u64).unwrap();
        let views = gguf_views(&bytes).unwrap();
        assert_eq!(index.tensors.len(), views.tensors.len());
        let GgufMetadataValue::Float32(alpha) = index.adapter_metadata["adapter.lora.alpha"] else {
            panic!("alpha wire type was lost")
        };
        assert_eq!(alpha, -2.0);
        for (name, metadata) in &index.tensors {
            let view = &views.tensors[name];
            assert_eq!(metadata.storage.dtype, view.dtype);
            assert_eq!(metadata.storage.shape, view.shape);
            assert_eq!(metadata.packed_format, view.packed_format);
            assert_eq!(metadata.decoded_shape, view.decoded_shape);
            assert_eq!(metadata.storage.bytes, view.data.len());
            assert_eq!(
                metadata.storage.offset,
                view.data.as_ptr() as usize - bytes.as_ptr() as usize
            );
        }
        let first = &index.tensors["projection.weight.lora_a"];
        if packed {
            assert_eq!(first.decoded_shape.as_deref(), Some([2, 32].as_slice()));
            assert_eq!(first.packed_format, Some("gguf:q4_0"));
        } else {
            assert_eq!(first.storage.shape, [2, 3]);
        }
        assert!(
            gguf_index(&bytes[..header_len], bytes.len() as u64 - 1).is_err(),
            "opened-file range, not prefix length, must bound all payloads"
        );
        assert!(gguf_index(&bytes[..header_len - 1], bytes.len() as u64).is_err());
    }
}

#[test]
fn gguf_framing_preserves_pre_read_refusal_and_requires_explicit_restart() {
    let (bytes, header_len) = fixture(false);
    let mut source = Source {
        bytes: &bytes,
        position: 0,
        ceiling: 16,
    };
    let error = scan_gguf_header(&mut source).unwrap_err();
    assert!(error.get_ref().unwrap().downcast_ref::<Refused>().is_some());
    assert_eq!(
        source.position, 16,
        "the refused demand must not advance source position"
    );
    source.ceiling = header_len;
    let error = scan_gguf_header(&mut source).unwrap_err();
    assert!(error.to_string().contains("begin at byte zero"));
    source.position = 0;
    assert_eq!(scan_gguf_header(&mut source).unwrap(), header_len);
}
