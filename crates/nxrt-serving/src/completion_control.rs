use crate::{prompt::InputError, registry::ModelHandle};
use nxrt_engine::reasoning::ReasoningControl;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

#[derive(Clone)]
pub struct CompletionControls(Arc<Inner>);
struct Inner {
    entries: Mutex<HashMap<String, ActiveCompletion>>,
    limit: usize,
}
/// A live control belongs to an admitted model, never a request-supplied name.
pub struct ActiveCompletion {
    model_id: String,
    control: Option<ReasoningControl>,
}
impl ActiveCompletion {
    pub fn unarmed(model_id: &str) -> Self {
        Self {
            model_id: model_id.into(),
            control: None,
        }
    }
    pub fn new(model: &ModelHandle, control: Option<ReasoningControl>) -> Self {
        Self {
            model_id: model.id.clone(),
            control,
        }
    }
}
pub struct Registration {
    registry: CompletionControls,
    id: String,
}
impl CompletionControls {
    pub fn new(limit: usize) -> Self {
        Self(Arc::new(Inner {
            entries: Mutex::new(HashMap::new()),
            limit,
        }))
    }
    pub fn register_request(
        &self,
        id: &str,
        model: &ModelHandle,
        request: &crate::types::ChatCompletionRequest,
        options: &nxrt_engine::GenerateOptions,
    ) -> Result<Registration, InputError> {
        let controls =
            crate::reasoning_request::ReasoningRequest::extract(request).map_err(|error| {
                InputError::invalid_request(format!("invalid reasoning controls: {error:#}"))
            })?;
        let control = if controls.reasoning_control {
            options
                .reasoning_budget
                .as_ref()
                .map(|budget| budget.control())
        } else {
            None
        };
        self.register(id, ActiveCompletion::new(model, control))
    }
    pub fn register(
        &self,
        id: &str,
        completion: ActiveCompletion,
    ) -> Result<Registration, InputError> {
        let mut entries = self.0.entries.lock().map_err(|_| {
            InputError::internal(
                "live completion control registry lock poisoned; restart the server",
            )
        })?;
        if entries.len() >= self.0.limit {
            return Err(InputError::too_many_requests(format!(
                "live completion registry reached its {} request limit; retry after an active completion ends",
                self.0.limit
            )));
        }
        if entries.contains_key(id) {
            return Err(InputError::internal(
                "completion ID collision; retry this request to generate a new identifier",
            ));
        }
        entries.insert(id.to_owned(), completion);
        Ok(Registration {
            registry: self.clone(),
            id: id.to_owned(),
        })
    }
    pub fn end_reasoning(&self, id: &str, model: Option<&str>) -> Result<Value, InputError> {
        let entries = self.0.entries.lock().map_err(|_| {
            InputError::internal(
                "live completion control registry lock poisoned; restart the server",
            )
        })?;
        match entries
            .get(id)
            .filter(|entry| model.is_none_or(|model| entry.model_id == model))
        {
            None => Ok(json!({"success":false,"message":"no active completion for this id"})),
            Some(ActiveCompletion { control: None, .. }) => Ok(
                json!({"success":false,"message":"reasoning control not enabled for this completion"}),
            ),
            Some(ActiveCompletion {
                control: Some(control),
                ..
            }) => {
                control.request_end().map_err(|error| {
                    InputError::internal(format!(
                        "request reasoning_end for completion {id:?}: {error:#}"
                    ))
                })?;
                Ok(json!({"success":true}))
            }
        }
    }
}
impl Drop for Registration {
    fn drop(&mut self) {
        // Cleanup remains possible after poison; admission still reports poison.
        let mut entries = self
            .registry
            .0
            .entries
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        entries.remove(&self.id);
    }
}

pub fn new_id(prefix: &str) -> Result<String, InputError> {
    let mut bytes = [0_u8; 16];
    getrandom::fill(&mut bytes).map_err(|error| InputError::internal(format!("generate completion ID from operating-system randomness: {error}; restore the host random source and retry")))?;
    use std::fmt::Write;
    let mut id = String::with_capacity(prefix.len() + 32);
    id.push_str(prefix);
    for byte in bytes {
        write!(&mut id, "{byte:02x}").expect("writing to String is infallible");
    }
    Ok(id)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn completion_control_lifetime_capacity_and_isolation() {
        let registry = CompletionControls::new(2);
        let first = registry
            .register(
                "first",
                ActiveCompletion {
                    model_id: "model-a".into(),
                    control: Some(ReasoningControl::default()),
                },
            )
            .unwrap();
        let second = registry
            .register(
                "second",
                ActiveCompletion {
                    model_id: "model-b".into(),
                    control: None,
                },
            )
            .unwrap();
        assert!(
            registry
                .register(
                    "third",
                    ActiveCompletion {
                        model_id: "model-b".into(),
                        control: None
                    }
                )
                .is_err()
        );
        assert_eq!(
            registry.end_reasoning("first", None).unwrap(),
            json!({"success":true})
        );
        assert_eq!(
            registry.end_reasoning("first", None).unwrap(),
            json!({"success":true})
        );
        assert_eq!(
            registry.end_reasoning("second", None).unwrap(),
            json!({"success":false,"message":"reasoning control not enabled for this completion"})
        );
        assert_eq!(
            registry.end_reasoning("unknown", None).unwrap()["success"],
            false
        );
        drop(first);
        assert_eq!(
            registry.end_reasoning("first", None).unwrap()["message"],
            "no active completion for this id"
        );
        let third = registry
            .register(
                "third",
                ActiveCompletion {
                    model_id: "model-b".into(),
                    control: None,
                },
            )
            .unwrap();
        assert!(
            registry
                .register(
                    "third",
                    ActiveCompletion {
                        model_id: "model-b".into(),
                        control: None
                    }
                )
                .is_err()
        );
        drop((second, third));
        assert!(registry.0.entries.lock().unwrap().is_empty());
    }
    #[test]
    fn completion_control_ids_are_unique_within_one_second() {
        let ids = (0..1024)
            .map(|_| new_id("chatcmpl-").unwrap())
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(ids.len(), 1024);
        assert!(
            ids.iter()
                .all(|id| id.starts_with("chatcmpl-") && id.len() == 41)
        );
    }
}
