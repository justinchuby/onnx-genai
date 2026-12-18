//! One run's canonical host inputs, reusing storage sized by supplied inputs.
use super::*;

/// Entries are sorted and unique after validation, or empty after rejection.
/// Original argument positions preserve error precedence without reordering the
/// caller's inputs. Clearing this Copy-only Vec does not scan historical capacity.
pub(super) struct SuppliedHostInputs {
    entries: Vec<(ValueId, usize)>,
}
impl SuppliedHostInputs {
    pub(super) fn with_capacity(required: usize) -> Self {
        Self {
            entries: Vec::with_capacity(required),
        }
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    /// Shape binding owns the collection phase; queries start after `finish`.
    pub(super) fn record(&mut self, value: ValueId, argument: usize) {
        self.entries.push((value, argument));
    }

    pub(super) fn finish(&mut self) {
        self.entries.sort_unstable();
    }

    pub(super) fn validate<I>(
        &mut self,
        inputs: &[(&str, I)],
        is_external: impl Fn(ValueId) -> bool,
    ) -> Result<()> {
        let conflict = self
            .entries
            .iter()
            .filter(|&&(value, _)| is_external(value))
            .map(|&(_, argument)| argument)
            .min();
        let duplicate = self
            .entries
            .windows(2)
            .filter(|pair| pair[0].0 == pair[1].0)
            .map(|pair| pair[1].1)
            .min();
        // The old input-order loop checked duplication before device conflicts.
        // Find the same earliest rejected argument after sorting canonical IDs.
        if let Some(argument) = duplicate.filter(|&at| conflict.is_none_or(|other| at <= other)) {
            self.entries.clear();
            let name = inputs[argument].0;
            return Err(SessionError::Internal(format!(
                "input '{name}' is supplied more than once as a host tensor; provide exactly one value for each input"
            )));
        }
        if let Some(argument) = conflict {
            self.entries.clear();
            let name = inputs[argument].0;
            return Err(SessionError::Internal(format!(
                "input '{name}' is bound both as a host tensor and a persistent device buffer"
            )));
        }
        Ok(())
    }

    pub(super) fn contains(&self, value: ValueId) -> bool {
        self.entries
            .binary_search_by_key(&value, |&(value, _)| value)
            .is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn index() -> HashMap<String, ValueId> {
        [("a", 9), ("alias_a", 9), ("b", 1), ("c", 50)]
            .into_iter()
            .map(|(name, id)| (name.into(), ValueId(id)))
            .collect()
    }
    fn bind_and_validate<I>(
        supplied: &mut SuppliedHostInputs,
        inputs: &[(&str, I)],
        index: &HashMap<String, ValueId>,
        is_external: impl Fn(ValueId) -> bool,
    ) -> Result<()> {
        supplied.clear();
        for (argument, (name, _)) in inputs.iter().enumerate() {
            let Some(&value) = index.get(*name) else {
                supplied.clear();
                return Err(SessionError::InputNotFound {
                    name: (*name).into(),
                });
            };
            supplied.record(value, argument);
        }
        supplied.finish();
        supplied.validate(inputs, is_external)
    }
    #[test]
    fn membership_resolves_unsorted_ids_without_reordering_inputs() {
        let inputs = [("c", ()), ("a", ()), ("b", ())];
        let mut supplied = SuppliedHostInputs::with_capacity(3);
        bind_and_validate(&mut supplied, &inputs, &index(), |_| false).unwrap();
        for value in [1, 9, 50] {
            assert!(supplied.contains(ValueId(value)));
        }
        assert!(!supplied.contains(ValueId(2)));
        assert_eq!(inputs.map(|(name, _)| name), ["c", "a", "b"]);
    }
    #[test]
    fn rejection_keeps_original_argument_order_and_value_identity() {
        let mut supplied = SuppliedHostInputs::with_capacity(0);
        for (names, external, expected) in [
            (
                vec!["a", "b", "b", "a"],
                None,
                "input 'b' is supplied more than once",
            ),
            (
                vec!["a", "alias_a"],
                None,
                "input 'alias_a' is supplied more than once",
            ),
            (vec!["a", "b", "b"], Some(1), "input 'b' is bound both"),
            (
                vec!["a", "a", "b"],
                Some(1),
                "input 'a' is supplied more than once",
            ),
            (vec!["b", "a", "a"], Some(1), "input 'b' is bound both"),
        ] {
            let inputs = names.into_iter().map(|name| (name, ())).collect::<Vec<_>>();
            let error = bind_and_validate(&mut supplied, &inputs, &index(), |value| {
                external == Some(value.0)
            })
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "{error}");
            assert!(supplied.entries.is_empty());
            bind_and_validate(&mut supplied, &[("c", ())], &index(), |_| false).unwrap();
            assert!(supplied.contains(ValueId(50)));
            assert!(!supplied.contains(ValueId(1)));
        }
    }
    #[test]
    fn sparse_retries_reuse_peak_storage_without_stale_membership() {
        let names = (0..128).map(|i| format!("input_{i}")).collect::<Vec<_>>();
        let index = names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), ValueId(i as u32)))
            .collect();
        let inputs = names
            .iter()
            .map(|name| (name.as_str(), ()))
            .collect::<Vec<_>>();
        let mut supplied = SuppliedHostInputs::with_capacity(0);
        bind_and_validate(&mut supplied, &inputs, &index, |_| false).unwrap();
        let capacity = supplied.entries.capacity();
        let owner = supplied.entries.as_ptr();
        assert!(capacity >= 128);
        for _ in 0..4 {
            bind_and_validate(&mut supplied, &[("input_3", ())], &index, |_| false).unwrap();
            assert!(supplied.contains(ValueId(3)));
            assert!(!supplied.contains(ValueId(127)));
            assert_eq!(supplied.entries.capacity(), capacity);
            assert_eq!(supplied.entries.as_ptr(), owner);
        }
        let error = bind_and_validate(
            &mut supplied,
            &[("input_3", ()), ("unknown", ())],
            &index,
            |_| false,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("unknown"), "{error}");
        assert!(supplied.entries.is_empty());
        bind_and_validate::<()>(&mut supplied, &[], &index, |_| false).unwrap();
        assert!(!supplied.contains(ValueId(3)));
        assert_eq!(supplied.entries.capacity(), capacity);
        assert_eq!(supplied.entries.as_ptr(), owner);
    }
}
