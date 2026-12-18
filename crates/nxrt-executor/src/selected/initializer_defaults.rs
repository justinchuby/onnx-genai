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
    pub(super) fn omitted_initializer_inputs<'a>(
        &'a self,
        external: &'a ExternalBindings<'a>,
    ) -> impl Iterator<Item = ValueId> + 'a {
        self.overridable_inputs
            .iter()
            .copied()
            .filter(|&value| !self.input_is_supplied(value, external))
    }

    pub(super) fn restore_omitted_initializer_inputs(
        &mut self,
        external: &ExternalBindings<'_>,
    ) -> Result<()> {
        for index in 0..self.overridable_inputs.values.len() {
            let value = self.overridable_inputs.values[index];
            if self.input_is_supplied(value, external) {
                continue;
            }
            // String values are cleared per run and resolve directly through
            // string_initializers, retaining their original admitted owners.
            if self.value_dtypes[&value] == DataType::String {
                continue;
            }
            let dtype = self.value_dtypes[&value];
            let dimensions = self.graph.initializers()[&value].dims().to_vec();
            self.ensure_buffer(value, dtype, &dimensions)?;
            let weight = &self.graph.initializers()[&value];
            let bytes = self.graph.weights().bytes(weight).ok_or_else(|| RuntimeError::Internal(format!("initializer input {:?} lost its source default; retain the original WeightStore owner before retrying", self.graph.value(value).name)))?;
            let buffer = self.buffers.get_mut(&value).ok_or_else(|| RuntimeError::Internal(format!("initializer input {:?} has no admitted buffer for its default shape {:?}; resolve the declared input contract before executing", self.graph.value(value).name, weight.dims())))?;
            self.ep.copy_from_host(bytes, buffer).map_err(|cause| RuntimeError::Internal(format!("restore initializer input {:?} default {:?} {:?}: {cause}; restore provider capacity and retry",self.graph.value(value).name,weight.dtype(),weight.dims())))?;
        }
        Ok(())
    }
}
