//! Immutable hidden conditioning retained by sessions and their snapshots.
use onnx_runtime_session::{OwnedHostArray, PendingHostArray};
use std::sync::Arc;

/// There is no mutable accessor: a subsequent forward publishes a new owner,
/// so snapshots can share the old allocation and its entire funding lifetime.
#[derive(Clone)]
enum NativeHidden {
    Cpu(crate::native_file_publication::NativeFileShared<OwnedHostArray<f32>>),
    // CUDA retains its existing explicit Host allocation boundary. This does
    // not assert that CUDA staging has joined the CPU managed-payload domain.
    Host(Arc<Vec<f32>>),
}
impl NativeHidden {
    pub(super) fn from_host(values: Vec<f32>) -> Self {
        Self::Host(Arc::new(values))
    }
    pub(super) fn as_slice(&self) -> &[f32] {
        match self {
            Self::Cpu(values) => values.as_slice(),
            Self::Host(values) => values.as_slice(),
        }
    }
    pub(super) fn len(&self) -> usize {
        self.as_slice().len()
    }
}
impl PartialEq for NativeHidden {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}
impl std::fmt::Debug for NativeHidden {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

/// Ordered explicitly bound outputs. Both values and offsets retain their
/// actual Host allocator; clones share immutable owners rather than copying
/// an uncharged numeric vector. Names belong to the immutable graph plan.
#[derive(Clone)]
pub(super) struct NativeConditioningOutputs {
    names: Arc<[String]>,
    values: NativeHidden,
    offsets: NativeConditioningOffsets,
}
#[derive(Clone)]
enum NativeConditioningOffsets {
    Cpu(crate::native_file_publication::NativeFileShared<OwnedHostArray<u64>>),
    // Preserve the existing CUDA Host staging profile explicitly. This is not
    // an assertion that ordinary CUDA output buffers carry CPU funding.
    Host(Arc<Vec<u64>>),
}
impl NativeConditioningOffsets {
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Cpu(v) => v.as_slice(),
            Self::Host(v) => v.as_slice(),
        }
    }
    fn len(&self) -> usize {
        self.as_slice().len()
    }
}
impl std::fmt::Debug for NativeConditioningOutputs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeConditioningOutputs")
            .field("names", &self.names)
            .field("elements", &self.values.len())
            .finish_non_exhaustive()
    }
}
impl PartialEq for NativeConditioningOutputs {
    fn eq(&self, other: &Self) -> bool {
        self.names == other.names
            && self.values.as_slice() == other.values.as_slice()
            && self.offsets.as_slice() == other.offsets.as_slice()
    }
}
impl NativeConditioningOutputs {
    #[cfg(test)]
    pub(super) fn imported_owner_metadata_bytes(&self) -> anyhow::Result<u64> {
        if let (NativeHidden::Cpu(values), NativeConditioningOffsets::Cpu(offsets)) =
            (&self.values, &self.offsets)
        {
            let bytes = values
                .wrapper_admission_bytes()
                .checked_add(offsets.wrapper_admission_bytes())
                .and_then(|n| n.checked_add(values.publication_admission_bytes()))
                .and_then(|n| {
                    n.checked_add(if values.shares_publication(offsets) {
                        0
                    } else {
                        offsets.publication_admission_bytes()
                    })
                })
                .ok_or_else(|| {
                    anyhow::anyhow!("imported conditioning owner metadata inventory overflows")
                })?;
            Ok(bytes)
        } else {
            Ok(0)
        }
    }

    pub(super) fn from_cpu_tensors(
        names: Arc<[String]>,
        tensors: &[onnx_runtime_session::Tensor],
        allocator: &onnx_runtime_session::HostTensorAllocator,
    ) -> anyhow::Result<Self> {
        use anyhow::Context;
        anyhow::ensure!(
            names.len() == tensors.len() && !names.is_empty(),
            "Native conditioning has {} bindings but {} tensors; collect every declared output exactly once",
            names.len(),
            tensors.len()
        );
        let mut count = 0usize;
        for (name, tensor) in names.iter().zip(tensors) {
            let row = super::tensor::last_row_values(tensor).with_context(|| {
                format!("validate Native conditioning output '{name}' before allocation")
            })?;
            count = count
                .checked_add(row.len())
                .context("Native conditioning feature count overflows; reduce output widths")?;
        }
        let offsets_count = names
            .len()
            .checked_add(1)
            .context("Native conditioning output count overflows")?;
        let mut offsets = PendingHostArray::new(allocator.array::<u64>(offsets_count).context(
            "admit Native conditioning row offsets before publishing; release Host headroom",
        )?);
        let mut values = PendingHostArray::new(if let [tensor] = tensors {
            super::tensor::extract_owned_last_row(tensor, allocator)?
        } else {
            allocator.array::<f32>(count).context(
                "admit all Native conditioning values before publishing; release Host headroom",
            )?
        });
        let mut position = 0usize;
        for (index, (name, tensor)) in names.iter().zip(tensors).enumerate() {
            for value in super::tensor::last_row_values(tensor)
                .with_context(|| format!("copy Native conditioning output '{name}'"))?
            {
                values.as_mut_slice()[position] = value;
                position += 1;
            }
            offsets.as_mut_slice()[index + 1] = u64::try_from(position)?;
        }
        Self::from_parts(names, values, offsets)
    }
    /// These arrays are freshly allocated by the complete CPU constructor
    /// below, never cloned from old committed conditioning. Historical replay
    /// retains their real owner until its final alias is gone, then asks that
    /// same provider to retire backing instead of keeping a private candidate
    /// in the ordinary published-activation idle cache.
    pub(super) fn from_historical_cpu_tensors(
        names: Arc<[String]>,
        tensors: &[onnx_runtime_session::Tensor],
        allocator: &onnx_runtime_session::HostTensorAllocator,
    ) -> anyhow::Result<Self> {
        let outputs = Self::from_cpu_tensors(names, tensors, allocator)?;
        match (&outputs.values, &outputs.offsets) {
            (NativeHidden::Cpu(values), NativeConditioningOffsets::Cpu(offsets)) => {
                values.require_backing_release();
                offsets.require_backing_release();
            }
            _ => anyhow::bail!(
                "fresh historical CPU conditioning did not retain its original managed CPU arrays; preserve the complete constructor ownership contract"
            ),
        }
        Ok(outputs)
    }

    pub(super) fn from_parts(
        names: Arc<[String]>,
        values: PendingHostArray<f32>,
        offsets: PendingHostArray<u64>,
    ) -> anyhow::Result<Self> {
        Self::from_parts_with_publication(names, values, offsets, None)
    }
    pub(super) fn from_read_parts(
        names: Arc<[String]>,
        values: PendingHostArray<f32>,
        offsets: PendingHostArray<u64>,
        publication: crate::native_file_publication::NativeFileReadLease,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        Self::from_parts_with_publication(names, values, offsets, Some((publication, scope)))
    }
    fn from_parts_with_publication(
        names: Arc<[String]>,
        values: PendingHostArray<f32>,
        offsets: PendingHostArray<u64>,
        publication: Option<(
            crate::native_file_publication::NativeFileReadLease,
            &crate::ProcessorAllocationScope,
        )>,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            offsets.len().checked_sub(1) == Some(names.len()) && !names.is_empty(),
            "Native conditioning offsets do not match the complete output binding inventory; restore an intact boundary"
        );
        anyhow::ensure!(
            offsets.as_slice().first() == Some(&0)
                && offsets.as_slice().last() == Some(&u64::try_from(values.len())?),
            "Native conditioning offsets do not span its complete numeric payload; restore an intact boundary"
        );
        anyhow::ensure!(
            offsets.as_slice().windows(2).all(|pair| pair[0] < pair[1]),
            "Native conditioning outputs must have positive, nonoverlapping feature widths; restore an intact boundary"
        );
        anyhow::ensure!(
            names
                .iter()
                .enumerate()
                .all(|(index, name)| !name.is_empty() && !names[..index].contains(name)),
            "Native conditioning output bindings are empty or duplicated; declare each graph output once"
        );
        let (values, offsets) = match publication {
            Some((publication, scope)) => (
                crate::native_file_publication::NativeFileShared::imported(
                    values.publish(),
                    publication.clone(),
                    scope,
                )?,
                crate::native_file_publication::NativeFileShared::imported(
                    offsets.publish(),
                    publication,
                    scope,
                )?,
            ),
            None => (
                crate::native_file_publication::NativeFileShared::completed(values.publish()),
                crate::native_file_publication::NativeFileShared::completed(offsets.publish()),
            ),
        };
        Ok(Self {
            names,
            values: NativeHidden::Cpu(values),
            offsets: NativeConditioningOffsets::Cpu(offsets),
        })
    }
    pub(super) fn from_host_single(names: Arc<[String]>, values: Vec<f32>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            names.len() == 1 && !values.is_empty(),
            "Native CUDA Host conditioning requires one declared nonempty output; use a Native CPU executor for multiple bound target features"
        );
        let end = u64::try_from(values.len())?;
        Ok(Self {
            names,
            values: NativeHidden::from_host(values),
            offsets: NativeConditioningOffsets::Host(Arc::new(vec![0, end])),
        })
    }
    pub(super) fn get(&self, name: &str) -> Option<&[f32]> {
        let index = self.names.iter().position(|binding| binding == name)?;
        let start = usize::try_from(self.offsets.as_slice()[index]).ok()?;
        let end = usize::try_from(self.offsets.as_slice()[index + 1]).ok()?;
        self.values.as_slice().get(start..end)
    }
    pub(super) fn names(&self) -> &Arc<[String]> {
        &self.names
    }
    pub(super) fn values(&self) -> &[f32] {
        self.values.as_slice()
    }
    pub(super) fn offsets(&self) -> &[u64] {
        self.offsets.as_slice()
    }
    pub(super) fn bytes(&self) -> anyhow::Result<u64> {
        use anyhow::Context;
        let offsets = u64::try_from(self.offsets.len())?
            .checked_mul(8)
            .context("Native conditioning offset byte count overflows")?;
        u64::try_from(self.values.len())?
            .checked_mul(4)
            .and_then(|values| offsets.checked_add(values))
            .context("Native conditioning retained-byte count overflows; reduce feature widths")
    }
}
