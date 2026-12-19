//! Explicit immutable source configuration, never a generic metadata override map.
use crate::{MobiusError, Result};
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};
use std::fmt;
/// A caller-selected original model configuration. Only a source frontend may
/// interpret its facts; passing this object never changes the GGUF header.
/// File admission, raw-byte fingerprinting and retention belong to the caller.
#[derive(Debug)]
pub struct CompanionModelConfig {
    object: Map<String, Value>,
    origin: String,
}
struct UniqueValue(Value);
impl<'de> Deserialize<'de> for UniqueValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct ValueVisitor;
        impl<'de> Visitor<'de> for ValueVisitor {
            type Value = UniqueValue;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("JSON with unique keys in every object")
            }
            fn visit_bool<E: serde::de::Error>(
                self,
                value: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::Bool(value)))
            }
            fn visit_i64<E: serde::de::Error>(
                self,
                value: i64,
            ) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::Number(value.into())))
            }
            fn visit_u64<E: serde::de::Error>(
                self,
                value: u64,
            ) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::Number(value.into())))
            }
            fn visit_f64<E: serde::de::Error>(
                self,
                value: f64,
            ) -> std::result::Result<Self::Value, E> {
                serde_json::Number::from_f64(value)
                    .map(|n| UniqueValue(Value::Number(n)))
                    .ok_or_else(|| E::custom("configuration numbers must be finite"))
            }
            fn visit_str<E: serde::de::Error>(
                self,
                value: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::String(value.into())))
            }
            fn visit_string<E: serde::de::Error>(
                self,
                value: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::String(value)))
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::Null))
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut access: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut values = Vec::new();
                while let Some(UniqueValue(value)) = access.next_element::<UniqueValue>()? {
                    values.push(value);
                }
                Ok(UniqueValue(Value::Array(values)))
            }
            fn visit_map<M: MapAccess<'de>>(
                self,
                mut access: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                let mut object = Map::new();
                while let Some((key, UniqueValue(value))) =
                    access.next_entry::<String, UniqueValue>()?
                {
                    if object.contains_key(&key) {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate configuration field {key:?}; keep one authoritative declaration at every object depth"
                        )));
                    }
                    object.insert(key, value);
                }
                Ok(UniqueValue(Value::Object(object)))
            }
        }
        deserializer.deserialize_any(ValueVisitor)
    }
}
impl CompanionModelConfig {
    /// Parse one bounded caller-admitted byte snapshot. A source frontend will
    /// separately validate model type, geometry and every fact it consumes.
    pub fn parse(bytes: &[u8], origin: impl Into<String>, max_bytes: usize) -> Result<Self> {
        let origin = origin.into();
        let invalid = |why: &str| {
            MobiusError::InvalidArgument(format!(
                "companion model configuration {origin:?}: {why}; select the matching original config.json or omit the explicit companion"
            ))
        };
        if origin.is_empty() {
            return Err(invalid("an inspectable source origin is required"));
        }
        if bytes.len() > max_bytes {
            return Err(invalid(
                "JSON bytes exceed the configured construction bound; raise the coarse bound or use the original small configuration",
            ));
        }
        let UniqueValue(value) = serde_json::from_slice(bytes)
            .map_err(|error| invalid(&format!("parse original JSON object: {error}")))?;
        let Value::Object(object) = value else {
            return Err(invalid(
                "the root must be an original model configuration JSON object",
            ));
        };
        Ok(Self { object, origin })
    }
    pub(crate) fn object(&self) -> &Map<String, Value> {
        &self.object
    }
    pub fn origin(&self) -> &str {
        &self.origin
    }

    /// Resolve the image boundary roles declared by the original decoder
    /// configuration. An enclosing model may place the decoder in
    /// `thinker_config`; another component's delimiter fields are not evidence.
    pub fn vision_delimiter_ids(&self) -> Result<(u32, u32)> {
        let invalid = |why: &str| {
            MobiusError::InvalidArgument(format!(
                "companion model configuration {:?}: {why}; select the original decoder configuration with one complete vision delimiter declaration",
                self.origin
            ))
        };
        let start = "vision_start_token_id";
        let end = "vision_end_token_id";
        let (decoder, location) = match self.object.get("thinker_config") {
            Some(thinker) => {
                if self.object.contains_key(start) || self.object.contains_key(end) {
                    return Err(invalid(
                        "vision delimiter roles are ambiguous between root and thinker_config",
                    ));
                }
                (
                    thinker
                        .as_object()
                        .ok_or_else(|| invalid("thinker_config must be an object"))?,
                    "thinker_config",
                )
            }
            None => (&self.object, "root decoder"),
        };
        let read = |key| {
            decoder
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| invalid(&format!("{location}.{key} must declare a UINT32 token ID")))
        };
        let (start, end) = (read(start)?, read(end)?);
        if start == end {
            return Err(invalid(&format!(
                "both vision delimiter roles refer to token ID {start}"
            )));
        }
        Ok((start, end))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_companion_is_immutable_bounded_object_with_unique_root_facts() {
        let source = CompanionModelConfig::parse(
            br#"{"model_type":"gemma2","query_pre_attn_scalar":144}"#,
            "original/config.json",
            4096,
        )
        .unwrap();
        assert_eq!(source.origin(), "original/config.json");
        assert_eq!(source.object()["query_pre_attn_scalar"], 144);
        for bytes in [
            br#"[]"#.as_slice(),
            br#"null"#,
            br#"{"query_pre_attn_scalar":144,"query_pre_attn_scalar":256}"#,
            br#"{"model_type":"gemma2"} trailing"#,
            br#"{"rope_parameters":{"rope_theta":1,"rope_theta":10000}}"#,
            br#"{"objects":[{"nested":{"same":1,"same":1}}]}"#,
        ] {
            let error =
                CompanionModelConfig::parse(bytes, "original/config.json", 4096).unwrap_err();
            assert!(error.to_string().contains("original/config.json"));
            assert!(
                CompanionModelConfig::parse(
                    br#"{"valid":{"nested":[1,true,null,{"name":"value"}]}}"#,
                    "healthy/config.json",
                    4096
                )
                .is_ok(),
                "healthy unique nested JSON retries after a rejected source"
            );
        }
        assert!(CompanionModelConfig::parse(b"{}", "source", 1).is_err());
        assert!(CompanionModelConfig::parse(b"{}", "", 100).is_err());
    }

    #[test]
    fn vision_delimiters_require_one_complete_decoder_declaration() {
        let ids = |source| {
            CompanionModelConfig::parse(source, "original/config.json", 4096)?
                .vision_delimiter_ids()
        };
        assert_eq!(
            ids(br#"{"thinker_config":{"vision_start_token_id":3,"vision_end_token_id":4},"talker_config":{"vision_start_token_id":5,"vision_end_token_id":6}}"#).unwrap(),
            (3, 4)
        );
        assert_eq!(
            ids(br#"{"vision_start_token_id":3,"vision_end_token_id":4}"#).unwrap(),
            (3, 4)
        );
        for (source, error) in [
            (
                br#"{"thinker_config":{},"talker_config":{"vision_start_token_id":3,"vision_end_token_id":4}}"#.as_slice(),
                "thinker_config.vision_start_token_id",
            ),
            (
                br#"{"vision_start_token_id":8,"thinker_config":{"vision_start_token_id":3,"vision_end_token_id":4}}"#,
                "ambiguous",
            ),
            (br#"{"vision_start_token_id":3}"#, "vision_end_token_id"),
            (
                br#"{"vision_start_token_id":3,"vision_end_token_id":3}"#,
                "both vision delimiter roles refer to token ID 3",
            ),
        ] {
            assert!(ids(source).unwrap_err().to_string().contains(error));
        }
    }
}
