//! Source defaults are immutable; caller-bound parameter buffers are mutable.
use super::*;

pub(super) struct OverridableInputs {
    values: Vec<ValueId>,
    membership: HashSet<ValueId>,
}
impl FromIterator<ValueId> for OverridableInputs {
    fn from_iter<T: IntoIterator<Item = ValueId>>(values: T) -> Self {
        let values = values.into_iter().collect::<Vec<_>>();
        let membership = values.iter().copied().collect();
        Self { values, membership }
    }
}
impl OverridableInputs {
    pub(super) fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    pub(super) fn contains(&self, value: &ValueId) -> bool {
        self.membership.contains(value)
    }
    fn iter(&self) -> std::slice::Iter<'_, ValueId> {
        self.values.iter()
    }
}

impl Executor {
    pub(super) fn omitted_initializer_inputs<I>(
        &self,
        inputs: &[(&str, I)],
        external: &ExternalBindings,
    ) -> SmallVec<[ValueId; 8]> {
        if self.overridable_inputs.is_empty() {
            return SmallVec::new();
        }
        let supplied = inputs
            .iter()
            .filter_map(|(name, _)| self.input_index.get(*name))
            .chain(external.inputs.keys())
            .filter(|&&value| self.graph.is_initializer(value))
            .copied()
            .collect::<HashSet<_>>();
        self.overridable_inputs
            .iter()
            .copied()
            .filter(|value| !supplied.contains(value))
            .collect()
    }

    pub(super) fn restore_omitted_initializer_inputs<I>(
        &mut self,
        inputs: &[(&str, I)],
        external: &ExternalBindings,
    ) -> Result<()> {
        for value in self.omitted_initializer_inputs(inputs, external) {
            // String values are cleared per run and resolve directly through
            // string_initializers, retaining their original admitted owners.
            if self.value_dtypes[&value] == DataType::String {
                continue;
            }
            let dtype = self.value_dtypes[&value];
            let dimensions = self.graph.initializers[&value].dims().to_vec();
            self.ensure_buffer(value, dtype, &dimensions)?;
            let weight = &self.graph.initializers[&value];
            let bytes = self.weights.bytes(weight).ok_or_else(|| SessionError::Internal(format!("initializer input {:?} lost its source default; retain the original WeightStore owner before retrying", self.graph.value(value).name)))?;
            let buffer = self.buffers.get_mut(&value).ok_or_else(|| SessionError::Internal(format!("initializer input {:?} has no admitted buffer for its default shape {:?}; resolve the declared input contract before executing", self.graph.value(value).name, weight.dims())))?;
            self.ep.copy_from_host(bytes, buffer).map_err(|cause| SessionError::Internal(format!("restore initializer input {:?} default {:?} {:?}: {cause}; restore provider capacity and retry",self.graph.value(value).name,weight.dtype(),weight.dims())))?;
        }
        Ok(())
    }
}
