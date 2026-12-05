//! Cold complete-source selection. No tensor decoder or runtime family dispatch.
use anyhow::{Context, ensure};
use onnx_runtime_loader::{AdmittedWeightSource, OpenedWeightSource};
use onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission;
use std::{path::Path, sync::Arc};
fn open(
    path: &Path,
    label: &str,
    mapping: &Arc<dyn ExternalMappingAdmission>,
    control: &crate::ModelLoadControl,
) -> anyhow::Result<AdmittedWeightSource> {
    let path = std::path::absolute(path).context("resolve GGUF member path")?;
    let parent = path
        .parent()
        .context("GGUF member has no parent directory")?;
    let name = path.file_name().context("GGUF member has no filename")?;
    Ok(
        OpenedWeightSource::open_confined(parent, Path::new(name), label)?.admit_and_map(
            mapping.clone(),
            || {
                control
                    .check(crate::ModelLoadPhase::HashSource)
                    .map_err(|e| Box::new(e) as onnx_runtime_loader::SourceCheckError)
            },
        )?,
    )
}
/// Output retains caller order until the group validator resolves canonical split order.
pub(super) fn admit(
    selection: &crate::GgufSourceSelection,
    mapping: &Arc<dyn ExternalMappingAdmission>,
    policy: &super::GgufImportPolicy,
    control: &crate::ModelLoadControl,
    label: &str,
) -> anyhow::Result<Vec<AdmittedWeightSource>> {
    if let crate::GgufSourceSelection::Exact(files) = selection {
        let explicit = files.members();
        ensure!(
            explicit.len() <= policy.max_shards.get(),
            "explicit GGUF role has {} members above max_shards={}; reduce the role or raise its cold admission limit",
            explicit.len(),
            policy.max_shards
        );
        let mut sources = Vec::with_capacity(explicit.len());
        for (i, path) in explicit.iter().enumerate() {
            let source = open(path, &format!("{label}-{i}.gguf"), mapping, control)?;
            sources.push(source)
        }
        return Ok(sources);
    }
    let crate::GgufSourceSelection::Discover(entry) = selection else {
        unreachable!("Exact handled")
    };
    let source = open(entry, label, mapping, control)?;
    let index = source.gguf_index_with_limits(policy.header_bytes.get(), || {
        control
            .check(crate::ModelLoadPhase::ResolveModel)
            .map_err(|e| Box::new(e) as onnx_runtime_loader::SourceCheckError)
    })?;
    let filename = entry.file_name().and_then(|name| name.to_str());
    let named = filename.and_then(onnx_runtime_loader::gguf_split_filename);
    let Some(info) = onnx_runtime_loader::gguf_split_info(&index)? else {
        ensure!(
            named.is_none(),
            "GGUF '{}' has a split filename but no matching split header; restore the complete original export or select an actual unsplit source",
            entry.display()
        );
        drop(index);
        return Ok(vec![source]);
    };
    let number = info.number;
    let count = info.count;
    if let Some((_, named_number, named_count)) = named {
        ensure!(
            named_number == number && named_count == count,
            "GGUF '{}' canonical filename declares {named_number}/{named_count}, but header declares {number}/{count}; restore the correct original member",
            entry.display()
        );
    }
    ensure!(
        count <= policy.max_shards.get(),
        "GGUF split.no={number}/split.count={count} is invalid or above max_shards={}; provide a complete bounded split set",
        policy.max_shards
    );
    if count == 1 {
        drop(index);
        return Ok(vec![source]);
    }
    let absolute = std::path::absolute(entry)?;
    let filename=absolute.file_name().and_then(|s|s.to_str()).context("split GGUF discovery requires a UTF-8 canonical split filename; pass the explicit member role instead")?;
    let suffix = format!("-{:05}-of-{:05}.gguf", number + 1, count);
    let stem=filename.strip_suffix(&suffix).filter(|s|!s.is_empty()).with_context(||format!("GGUF '{}' declares split.no={number}, split.count={count} but lacks matching canonical suffix {suffix:?}; supply an explicit complete member role for renamed files",entry.display()))?;
    let parent = absolute
        .parent()
        .context("split GGUF entry has no containing directory")?;
    drop(index);
    let mut original = Some(source);
    let mut sources = Vec::with_capacity(count);
    for i in 0..count {
        if i == number {
            sources.push(original.take().expect("entry used once"))
        } else {
            let path = parent.join(format!("{stem}-{:05}-of-{:05}.gguf", i + 1, count));
            sources.push(open(&path,&format!("{label}-{i}.gguf"),mapping,control).with_context(||format!("open required GGUF split {} of {count} at '{}'; restore the complete sibling set or supply explicit member paths",i+1,path.display()))?)
        }
    }
    Ok(sources)
}

/// Discovery constructs members in canonical filename order. The group's single
/// complete header pass already proves the actual split ordering; do not parse
/// every header again just to derive the same fact.
pub(super) fn validate_source_order(
    selection: &crate::GgufSourceSelection,
    group: &onnx_runtime_loader::AdmittedGgufGroup<'_>,
) -> anyhow::Result<()> {
    if matches!(selection, crate::GgufSourceSelection::Discover(_)) {
        for (header_number, &filename_number) in group.index().source_order.iter().enumerate() {
            ensure!(
                header_number == filename_number,
                "GGUF member '{}' has header split.no={header_number}, but its canonical filename requires split.no={filename_number}; restore the correctly numbered original member or use an exact role for deliberately renamed files",
                group.sources()[filename_number].source().path().display()
            );
        }
    }
    Ok(())
}
