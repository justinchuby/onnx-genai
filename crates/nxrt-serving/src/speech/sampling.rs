//! Speech request controls select the canonical runtime token-policy chain.
//! This boundary parses wire values; the Engine proves actual host capability.
use crate::prompt::InputError;
use nxrt_engine::GenerateOptions;
use serde_json::{Map, Value};

#[derive(Debug, Default)]
pub struct SpeechSampling {
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    seed: Option<u64>,
    repetition_penalty: Option<f32>,
}
impl SpeechSampling {
    pub fn extract(body: &mut Map<String, Value>) -> Result<Self, InputError> {
        fn number(value: Option<Value>, field: &str) -> Result<Option<f32>, InputError> {
            match value.filter(|v| !v.is_null()) {
                None => Ok(None),
                Some(Value::Number(n)) => n
                    .as_f64()
                    .map(|n| n as f32)
                    .filter(|n| n.is_finite())
                    .map(Some)
                    .ok_or_else(|| {
                        InputError::invalid_request(format!(
                            "speech field {field:?} must be a finite representable number"
                        ))
                    }),
                Some(_) => Err(InputError::invalid_request(format!(
                    "speech field {field:?} must be a number or null"
                ))),
            }
        }
        let temperature = number(body.remove("temperature"), "temperature")?;
        if temperature.is_some_and(|v| v < 0.0) {
            return Err(InputError::invalid_request(
                "speech temperature must be non-negative",
            ));
        }
        let top_p = number(body.remove("top_p"), "top_p")?;
        if top_p.is_some_and(|v| !(0.0..=1.0).contains(&v)) {
            return Err(InputError::invalid_request(
                "speech top_p must be between 0 and 1",
            ));
        }
        let top_k = match body.remove("top_k").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        InputError::invalid_request(
                            "speech top_k must be an addressable non-negative integer or null",
                        )
                    })?,
            ),
        };
        let seed = match body.remove("seed").filter(|v| !v.is_null()) {
            None => None,
            Some(v) if v.as_i64() == Some(-1) => None,
            Some(v) => Some(v.as_u64().ok_or_else(|| {
                InputError::invalid_request(
                    "speech seed must be -1 (runtime default), a non-negative u64 integer, or null",
                )
            })?),
        };
        let canonical = body.remove("repeat_penalty").filter(|v| !v.is_null());
        let alias = body.remove("repetition_penalty");
        let (field, value) = if canonical.is_some() {
            ("repeat_penalty", canonical)
        } else {
            ("repetition_penalty", alias)
        };
        let repetition_penalty = number(value, field)?;
        if repetition_penalty.is_some_and(|v| v <= 0.0) {
            return Err(InputError::invalid_request(format!(
                "speech {field} must be greater than zero"
            )));
        }
        Ok(Self {
            temperature,
            top_k,
            top_p,
            seed,
            repetition_penalty,
        })
    }
    pub fn apply(self, options: &mut GenerateOptions) {
        // Any requested stochastic selector uses the actual categorical path;
        // temperature zero still yields its canonical point mass. Penalty alone
        // keeps the package's existing greedy/categorical choice.
        if self.temperature.is_some()
            || self.top_k.is_some()
            || self.top_p.is_some()
            || self.seed.is_some()
        {
            options.greedy = false;
        }
        if let Some(v) = self.temperature {
            options.temperature = v;
        }
        if let Some(v) = self.top_k {
            options.top_k = v;
        }
        if let Some(v) = self.top_p {
            options.top_p = v;
        }
        if let Some(v) = self.seed {
            options.seed = Some(v);
        }
        if let Some(v) = self.repetition_penalty {
            options.repetition_penalty = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn speech_sampling_canonical_nonnull_shadows_alias_and_null_falls_through() {
        for (body, expected) in [
            (
                json!({"repeat_penalty":2,"repetition_penalty":"ignored"}),
                2.0,
            ),
            (json!({"repeat_penalty":null,"repetition_penalty":1.5}), 1.5),
        ] {
            let mut body = body.as_object().unwrap().clone();
            let sampling = SpeechSampling::extract(&mut body).unwrap();
            let mut options = GenerateOptions::default();
            sampling.apply(&mut options);
            assert_eq!(options.repetition_penalty, expected);
            assert!(body.is_empty());
        }
        for body in [
            json!({"temperature":-1}),
            json!({"top_p":1.1}),
            json!({"top_k":-1}),
            json!({"seed":-2}),
            json!({"repeat_penalty":0}),
            json!({"repeat_penalty":[],"repetition_penalty":2}),
        ] {
            assert!(SpeechSampling::extract(&mut body.as_object().unwrap().clone()).is_err());
        }
    }
}
