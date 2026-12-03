//! Owner-bound factor geometry and direct governed low-rank packing.
use super::*;
use onnx_genai_metadata::{AdapterSourceParameterIdentity, AdapterSourceParameterStorage};
use onnx_runtime_memory_governor::{MemoryGovernor, MemoryLease};

use onnx_runtime_ir::parameter_overlay::MatrixAxes;

/// Resolved geometry of one factory-created parameter, never a name-only port.
#[derive(Clone)]
pub(crate) struct NativeParameterTarget {
    origin: Arc<()>,
    index: usize,
    axes: MatrixAxes,
    input_features: usize,
    output_features: usize,
}
/// Canonical logical A[rank,input], B[output,rank] values borrowed from the
/// admitted factor cache. The scale includes request scale and source alpha/r.
pub(crate) struct NativeLowRankFactors<'a> {
    pub(crate) rank: usize,
    pub(crate) a: &'a [f32],
    pub(crate) b: &'a [f32],
    pub(crate) scale: f64,
}

/// Borrowed factory metadata under one exact declared identity policy. This is
/// an index, not a copied source catalogue or a capability from another owner.
pub(crate) struct NativeParameterResolver<'a> {
    native: &'a NativeDecodeSession,
    property: Option<&'a str>,
    entries: Option<Vec<(&'a str, usize)>>,
    // Descriptor storage drops before its actual Host funding.
    _lease: Option<MemoryLease>,
}
impl<'a> NativeParameterResolver<'a> {
    pub(crate) fn resolve(
        &self,
        source: &onnx_runtime_ir::parameter_overlay::ParameterSource,
        storage: &AdapterSourceParameterStorage,
        input_features: usize,
        output_features: usize,
    ) -> anyhow::Result<(&'a str, NativeParameterTarget)> {
        use onnx_runtime_ir::parameter_overlay::ParameterSource;
        let requested = match source {
            ParameterSource::InitializerName(name) if self.property.is_none() => name.as_str(),
            ParameterSource::OriginalName { property, name }
                if self.property == Some(property.as_ref()) =>
            {
                name.as_str()
            }
            _ => anyhow::bail!(
                "Native source {source:?} does not use this resolver's exact identity policy {:?}; construct the resolver from the actual declared source policy",
                self.property
            ),
        };
        anyhow::ensure!(
            !requested.is_empty(),
            "Native parameter source identity must be nonempty; preserve the exact saved source name"
        );
        let native = self.native;
        let Some(entries) = &self.entries else {
            // At most one actual parameter: the linear path is O(1), avoids
            // a metadata allocation and preserves zero-headroom small turns.
            return native.resolve_parameter_source_target(
                source,
                storage,
                input_features,
                output_features,
            );
        };
        let start = entries.partition_point(|(name, _)| *name < requested);
        let &(_,index)=entries.get(start).filter(|(name,_)|*name==requested).with_context(||format!("Native source {source:?} is absent from this worker's lowered parameter catalogue; preserve exact exporter provenance and reload the actual package"))?;
        anyhow::ensure!(
            entries
                .get(start + 1)
                .is_none_or(|(name, _)| *name != requested),
            "Native source {source:?} resolves to multiple factory parameters; retain one unambiguous original identity before execution"
        );
        let parameter = native.parameter_inputs[index].parameter();
        Ok((
            parameter.name(),
            native.resolve_parameter_target_at(index, storage, input_features, output_features)?,
        ))
    }
}

impl NativeDecodeSession {
    pub(crate) fn parameter_resolver<'a>(
        &'a self,
        policy: &'a AdapterSourceParameterIdentity,
        authority: &dyn MemoryGovernor,
    ) -> anyhow::Result<NativeParameterResolver<'a>> {
        let property = match policy {
            AdapterSourceParameterIdentity::ExactInitializerNames => None,
            AdapterSourceParameterIdentity::OriginalParameterNames { metadata_property } => {
                anyhow::ensure!(
                    !metadata_property.is_empty(),
                    "Native original-name property must be nonempty; declare its exact exporter annotation key"
                );
                Some(metadata_property.as_str())
            }
        };
        if self.parameter_inputs.len() <= 1 {
            return Ok(NativeParameterResolver {
                native: self,
                property,
                entries: None,
                _lease: None,
            });
        }
        let bytes=self.parameter_inputs.len().checked_mul(std::mem::size_of::<(&str,usize)>()).context("Native parameter index descriptor size overflow; reduce the declared target catalogue")?;
        let lease=authority.reserve(onnx_runtime_memory_api::Tier::Host,u64::try_from(bytes)?,crate::engine::memory_plan::Holder::CpuDerivedWeights.role(),crate::engine::memory_plan::Holder::CpuDerivedWeights.id()).context("admit borrowed Native parameter index before allocating source descriptors; release Host owners or increase the Host budget")?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(self.parameter_inputs.len())
            .context("allocate admitted Native parameter index")?;
        for (index, ports) in self.parameter_inputs.iter().enumerate() {
            let parameter = ports.parameter();
            let name = match property {
                None => parameter.name(),
                Some(property) => parameter
                    .source_property(property)?
                    .unwrap_or_else(|| parameter.name()),
            };
            entries.push((name, index));
        }
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        Ok(NativeParameterResolver {
            native: self,
            property,
            entries: Some(entries),
            _lease: Some(lease),
        })
    }

    /// Resolve against the factory's retained original provenance, never a
    /// display name produced by an optimizer or a dimension-based guess.
    fn resolve_parameter_source_target(
        &self,
        source: &onnx_runtime_ir::parameter_overlay::ParameterSource,
        storage: &AdapterSourceParameterStorage,
        input_features: usize,
        output_features: usize,
    ) -> anyhow::Result<(&str, NativeParameterTarget)> {
        use onnx_runtime_ir::parameter_overlay::ParameterSource;
        let mut found = None;
        for ports in &self.parameter_inputs {
            let parameter = ports.parameter();
            let matches = match source {
                ParameterSource::InitializerName(name) => parameter.name() == name,
                ParameterSource::OriginalName { property, name } => parameter
                    .source_property(property)?
                    .map_or_else(|| parameter.name() == name, |value| value == name),
            };
            if matches {
                anyhow::ensure!(
                    found.is_none(),
                    "Native source {source:?} resolves to multiple factory parameters; retain one unambiguous original identity and reload the package"
                );
                found = Some(parameter.name());
            }
        }
        let name = found.with_context(|| format!("Native source {source:?} is absent from this decoder's lowered parameter catalogue; resolve the same source identities on the actual worker before loading adapters"))?;
        Ok((
            name,
            self.resolve_parameter_target(name, storage, input_features, output_features)?,
        ))
    }

    pub(super) fn resolve_parameter_target(
        &self,
        source: &str,
        storage: &AdapterSourceParameterStorage,
        input_features: usize,
        output_features: usize,
    ) -> anyhow::Result<NativeParameterTarget> {
        let index = self.parameter_inputs.iter().position(|ports|ports.parameter().name()==source)
            .with_context(|| format!("ordinary Native parameter {source:?} was not resolved and lowered by this decoder factory; preserve exact source provenance and reload the package"))?;
        self.resolve_parameter_target_at(index, storage, input_features, output_features)
    }

    fn resolve_parameter_target_at(
        &self,
        index: usize,
        storage: &AdapterSourceParameterStorage,
        input_features: usize,
        output_features: usize,
    ) -> anyhow::Result<NativeParameterTarget> {
        let ports=self.parameter_inputs.get(index).context("Native resolved parameter index is absent from its actual factory; reload the package instead of reusing a foreign capability")?;
        let source = ports.parameter().name();
        anyhow::ensure!(
            matches!(
                ports.parameter().output_dtype(),
                DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Float64
            ),
            "Native parameter {source:?} computation dtype {:?} has no proved overlay conversion capability; export a supported floating matrix or select an executor implementing that dtype",
            ports.parameter().output_dtype()
        );
        let axes = match storage {
            AdapterSourceParameterStorage::GraphUses => ports.parameter().coefficient_axes()?,
            AdapterSourceParameterStorage::OutIn => MatrixAxes::OutIn,
            AdapterSourceParameterStorage::InOut => MatrixAxes::InOut,
            AdapterSourceParameterStorage::MetadataProperty { metadata_property } => {
                match ports.parameter().source_property(metadata_property)? {
                    Some("out_in") => MatrixAxes::OutIn,
                    Some("in_out") => MatrixAxes::InOut,
                    value => anyhow::bail!(
                        "Native parameter {source:?} source property {metadata_property:?} is {value:?}; preserve one explicit out_in/in_out coefficient-axis annotation, rather than guessing from dimensions"
                    ),
                }
            }
        };
        anyhow::ensure!(
            ports
                .parameter()
                .required_axes()
                .is_none_or(|required| required == axes),
            "Native parameter {source:?} declares {axes:?} coefficient axes but its packed-source proof requires {:?}; declare the proven decoded coefficient orientation, independently of square dimensions or physical blob shape",
            ports.parameter().required_axes()
        );
        let expected = match axes {
            MatrixAxes::OutIn => (output_features, input_features),
            MatrixAxes::InOut => (input_features, output_features),
        };
        anyhow::ensure!(
            input_features > 0
                && output_features > 0
                && expected == (ports.parameter().rows(), ports.parameter().columns()),
            "Native parameter {source:?} coefficient geometry [{},{}] disagrees with declared source axes and logical [input={input_features},output={output_features}]; correct exporter provenance/storage metadata",
            ports.parameter().rows(),
            ports.parameter().columns()
        );
        Ok(NativeParameterTarget {
            origin: Arc::clone(&self.physical_output_origin),
            index,
            axes,
            input_features,
            output_features,
        })
    }

    /// Pack only U[stored_rows,sum(rank)] and V[sum(rank),stored_columns].
    /// Actual Host admission precedes each backing allocation; no dense delta,
    /// base-weight reconstruction, or temporary packed payload Vec is created.
    pub(crate) fn bind_parameter_factors(
        &self,
        selections: &[(NativeParameterTarget, Vec<NativeLowRankFactors<'_>>)],
    ) -> anyhow::Result<Option<NativeRequestBindings>> {
        anyhow::ensure!(
            self.cuda.is_none() && self.session.device_id().is_host_accessible(),
            "Native parameter factor packing requires the Native Host binding capability; select Native CPU instead of an implicit provider fallback"
        );
        let mut seen = HashSet::new();
        for (target, factors) in selections {
            anyhow::ensure!(
                Arc::ptr_eq(&target.origin, &self.physical_output_origin),
                "parameter target belongs to another Native decoder owner; resolve and bind on the actual request worker"
            );
            anyhow::ensure!(
                seen.insert(target.index),
                "Native parameter target {} is selected more than once; compose its adapter factors into one target entry",
                target.index
            );
            let ports = self.parameter_inputs.get(target.index).context(
                "resolved Native parameter target is absent; reload the decoder catalogue",
            )?;
            anyhow::ensure!(
                matches!(
                    ports.parameter().output_dtype(),
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Float64
                ),
                "Native parameter {:?} dtype {:?} has no proved factor conversion capability; export a supported floating matrix or select an executor with that explicit capability",
                ports.parameter().name(),
                ports.parameter().output_dtype()
            );
            for factor in factors {
                anyhow::ensure!(
                    factor.rank > 0
                        && factor.rank.checked_mul(target.input_features) == Some(factor.a.len())
                        && factor.rank.checked_mul(target.output_features) == Some(factor.b.len()),
                    "Native parameter {:?} A/B lengths {}/{} do not match source input/output {}/{} and rank {}; restore the resolved adapter source instead of guessing geometry",
                    ports.parameter().name(),
                    factor.a.len(),
                    factor.b.len(),
                    target.input_features,
                    target.output_features,
                    factor.rank
                );
                anyhow::ensure!(
                    factor.scale.is_finite()
                        && factor.a.iter().chain(factor.b).all(|v| v.is_finite()),
                    "Native parameter {:?} has nonfinite factor/scale values; use finite ordinary factors and reduce overflowing request scales",
                    ports.parameter().name()
                );
            }
        }
        let allocator = self.session.host_tensor_allocator()?;
        let mut inputs = Vec::new();
        for (target, factors) in selections {
            let ports = &self.parameter_inputs[target.index];
            let rank = factors
                .iter()
                .filter(|f| f.scale != 0.0)
                .try_fold(0usize, |r, f| r.checked_add(f.rank))
                .context("combined Native adapter rank overflow; reduce the selected ranks")?;
            if rank == 0 {
                continue;
            }
            let parameter = ports.parameter();
            let rows = parameter.rows();
            let columns = parameter.columns();
            let dtype = ports.factor_dtype();
            let width = dtype.byte_size();
            let u = onnx_runtime_session::PendingHostTensor::new(allocator.fill(dtype,vec![rows,rank],|bytes| {
                let mut offset=0;
                for factor in factors.iter().filter(|f|f.scale != 0.0) {
                    for row in 0..rows { for r in 0..factor.rank {
                        let value=match target.axes { MatrixAxes::OutIn => f64::from(factor.b[row*factor.rank+r])*factor.scale, MatrixAxes::InOut => f64::from(factor.a[r*target.input_features+row]) };
                        write_factor(dtype,value,&mut bytes[(row*rank+offset+r)*width..][..width])?;
                    }}
                    offset+=factor.rank;
                }
                Ok(())
            }).with_context(||format!("admit/pack Native low-rank U for {:?}; release Host owners, reduce selected ranks or increase Host capacity",parameter.name()))?);
            let v = onnx_runtime_session::PendingHostTensor::new(allocator.fill(dtype,vec![rank,columns],|bytes| {
                let mut offset=0;
                for factor in factors.iter().filter(|f|f.scale != 0.0) {
                    for r in 0..factor.rank { for column in 0..columns {
                        let value=match target.axes { MatrixAxes::OutIn => f64::from(factor.a[r*target.input_features+column]), MatrixAxes::InOut => f64::from(factor.b[column*factor.rank+r])*factor.scale };
                        write_factor(dtype,value,&mut bytes[((offset+r)*columns+column)*width..][..width])?;
                    }}
                    offset+=factor.rank;
                }
                Ok(())
            }).with_context(||format!("admit/pack Native low-rank V for {:?}; release Host owners, reduce selected ranks or increase Host capacity",parameter.name()))?);
            let active = onnx_runtime_session::PendingHostTensor::new(
                allocator
                    .from_raw(DataType::Bool, vec![], &[1])
                    .context("admit Native parameter activation flag")?,
            );
            inputs.push((ports.active().to_owned(), active));
            inputs.push((ports.left_factor().to_owned(), u));
            inputs.push((ports.right_factor().to_owned(), v));
        }
        if inputs.is_empty() {
            return Ok(None);
        }
        NativeRequestBindings::from_pending_inputs(Arc::clone(&self.physical_output_origin), inputs)
            .map(Some)
    }
}

fn write_factor(
    dtype: DataType,
    value: f64,
    bytes: &mut [u8],
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if !value.is_finite() {
        return Err(
            "scaled Native LoRA factor exceeds finite F64; reduce request scale/source alpha"
                .into(),
        );
    }
    match dtype {
        DataType::Float64 => bytes.copy_from_slice(&value.to_le_bytes()),
        DataType::Float32 => {
            let narrowed = value as f32;
            if !narrowed.is_finite() { return Err("scaled Native LoRA factor exceeds finite F32; reduce request scale/source alpha or select proven F64 arithmetic".into()); }
            if value != 0.0 && narrowed == 0.0 { return Err("scaled Native LoRA factor underflows F32; rescale saved A/B jointly without changing their product, or select proven F64 arithmetic".into()); }
            bytes.copy_from_slice(&narrowed.to_le_bytes());
        }
        _ => return Err("Native factor dtype escaped its resolved F32/F64 conversion capability; reload a supported floating parameter".into()),
    }
    Ok(())
}
