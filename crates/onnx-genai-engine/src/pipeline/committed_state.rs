//! One owned committed workflow-map participant. Component kernel participants
//! are captured separately; this is not a complete portable Engine snapshot.
use super::{
    OutputStreamId, runtime_state::WorkerRuntimeState, turn_transaction::CommittedOutputState,
};
use anyhow::Context;
use onnx_genai_ort::Value;

pub(crate) struct CommittedWorkflowSessionState {
    pub(super) semantic_state: Vec<(String, Value)>,
    pub(super) effects: Vec<(String, u64)>,
    pub(super) outputs: Vec<(String, OutputStreamId, CommittedOutputState)>,
    pub(super) turn_version: u64,
}
fn key(session: &str) -> anyhow::Result<String> {
    let mut key = String::new();
    key.try_reserve_exact(session.len()).context("reserve workflow destination identity before state publication; release Host memory and retry")?;
    key.push_str(session);
    Ok(key)
}
impl CommittedWorkflowSessionState {
    /// The caller validates package contracts and chooses the destination
    /// version/incarnation. All keys, vectors and table capacity are staged
    /// before any old target entry is removed; other sessions are untouched.
    pub(super) fn install(
        self,
        worker: &WorkerRuntimeState,
        target: &str,
        version: super::PreparedSessionVersionReplacement<'_>,
    ) -> anyhow::Result<()> {
        version.ensure_target(worker, target)?;
        let mut states = Vec::new();
        states
            .try_reserve_exact(self.semantic_state.len())
            .context("reserve staged workflow state entries before publication")?;
        for (name, value) in self.semantic_state {
            states.push(((key(target)?, name), value));
        }
        let mut effects = Vec::new();
        effects
            .try_reserve_exact(self.effects.len())
            .context("reserve staged workflow effect entries before publication")?;
        for (name, cursor) in self.effects {
            effects.push(((key(target)?, name), cursor));
        }
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(self.outputs.len())
            .context("reserve staged workflow output entries before publication")?;
        for (name, stream, state) in self.outputs {
            outputs.push(((key(target)?, name, stream), state));
        }
        let mut state_map = worker.session_state.borrow_mut();
        let mut effect_map = worker.session_effects.borrow_mut();
        let mut output_map = worker.session_outputs.borrow_mut();
        state_map
            .try_reserve(states.len())
            .context("reserve workflow state table before replacing the committed boundary")?;
        effect_map
            .try_reserve(effects.len())
            .context("reserve workflow effect table before replacing the committed boundary")?;
        output_map
            .try_reserve(outputs.len())
            .context("reserve workflow output table before replacing the committed boundary")?;
        state_map.retain(|(session, _), _| session != target);
        effect_map.retain(|(session, _), _| session != target);
        output_map.retain(|(session, _, _), _| session != target);
        state_map.extend(states);
        effect_map.extend(effects);
        output_map.extend(outputs);
        version.publish();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn scalar(value: i64) -> Value {
        Value::from_vec_i64(vec![value], &[]).unwrap()
    }
    fn snapshot() -> CommittedWorkflowSessionState {
        CommittedWorkflowSessionState {
            semantic_state: vec![("state".into(), scalar(41))],
            effects: vec![("effect".into(), 17)],
            outputs: vec![(
                "output".into(),
                OutputStreamId("stream".into()),
                CommittedOutputState {
                    head: 7,
                    cursor: 11,
                    lineage: 3,
                    closed: true,
                    legacy_event_sequence: None,
                    payload: Some(scalar(53)),
                },
            )],
            turn_version: 19,
        }
    }
    #[test]
    fn replacement_preserves_effect_output_facts_and_other_session_owners() {
        let worker = WorkerRuntimeState::default();
        worker
            .session_state
            .borrow_mut()
            .insert(("target".into(), "stale".into()), scalar(1));
        worker
            .session_state
            .borrow_mut()
            .insert(("other".into(), "kept".into()), scalar(2));
        worker
            .session_effects
            .borrow_mut()
            .insert(("target".into(), "stale".into()), 1);
        worker
            .session_effects
            .borrow_mut()
            .insert(("other".into(), "kept".into()), 2);
        worker.session_outputs.borrow_mut().insert(
            (
                "target".into(),
                "stale".into(),
                OutputStreamId("old".into()),
            ),
            CommittedOutputState::default(),
        );
        let state = snapshot();
        let version = super::super::PreparedSessionVersionReplacement::prepare(
            &worker,
            "target",
            state.turn_version,
        )
        .unwrap();
        state.install(&worker, "target", version).unwrap();
        assert_eq!(worker.session_state.borrow().len(), 2);
        assert_eq!(
            worker.session_state.borrow()[&("other".into(), "kept".into())]
                .to_vec_i64()
                .unwrap(),
            [2]
        );
        assert_eq!(
            worker.session_state.borrow()[&("target".into(), "state".into())]
                .to_vec_i64()
                .unwrap(),
            [41]
        );
        assert_eq!(worker.session_effects.borrow().len(), 2);
        assert_eq!(
            worker.session_effects.borrow()[&("target".into(), "effect".into())],
            17
        );
        let outputs = worker.session_outputs.borrow();
        assert_eq!(outputs.len(), 1);
        let output = &outputs[&(
            "target".into(),
            "output".into(),
            OutputStreamId("stream".into()),
        )];
        assert_eq!(
            (output.head, output.cursor, output.lineage, output.closed),
            (7, 11, 3, true)
        );
        assert_eq!(output.payload.as_ref().unwrap().to_vec_i64().unwrap(), [53]);
        assert_eq!(worker.session_turn_versions.borrow()["target"].value, 19);
    }
    #[test]
    fn active_target_refuses_before_any_committed_map_changes() {
        let worker = WorkerRuntimeState::default();
        worker.session_leases.borrow_mut().insert("busy".into());
        worker
            .session_state
            .borrow_mut()
            .insert(("busy".into(), "before".into()), scalar(23));
        let error =
            match super::super::PreparedSessionVersionReplacement::prepare(&worker, "busy", 20) {
                Ok(_) => panic!("an active destination must refuse before replacement admission"),
                Err(error) => error,
            };
        assert!(format!("{error:#}").contains("active turn"));
        assert_eq!(worker.session_state.borrow().len(), 1);
        assert_eq!(
            worker.session_state.borrow()[&("busy".into(), "before".into())]
                .to_vec_i64()
                .unwrap(),
            [23]
        );
        assert!(worker.session_effects.borrow().is_empty());
        assert!(worker.session_outputs.borrow().is_empty());
        assert!(worker.session_turn_versions.borrow().is_empty());
    }
}
