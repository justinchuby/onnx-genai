use super::*;
/// A cold, borrowed view of original admitted GGUF members. Keeping the source
/// slice alive keeps each actual mapping alive; no new mapping or weight
/// decoding occurs. The executable binder consumes `keyed_files()` unchanged.
pub struct AdmittedGgufGroup<'a> {
    sources: &'a [AdmittedWeightSource],
    index: crate::GgufGroupIndex<'a>,
}
impl<'a> AdmittedGgufGroup<'a> {
    pub fn from_sources(
        sources: &'a [AdmittedWeightSource],
        max_shards: usize,
        max_header_bytes_per_shard: usize,
        mut checkpoint: impl FnMut() -> Result<(), SourceCheckError>,
    ) -> Result<Self, LoaderError> {
        if sources.is_empty() || sources.len() > max_shards {
            return Err(LoaderError::GraphBuild(format!(
                "GGUF source group has {} members outside 1..={max_shards}; supply the complete split set or raise max_shards at admission",
                sources.len()
            )));
        }
        let mut members = Vec::with_capacity(sources.len());
        let mut paths = std::collections::BTreeSet::new();
        for source in sources {
            if !paths.insert(source.source().path()) {
                return Err(LoaderError::GraphBuild(format!(
                    "GGUF source group repeats original member path {}; supply each source once with a distinct original locator",
                    source.source().path().display()
                )));
            }
            members.push(
                source
                    .gguf_index_with_limits(max_header_bytes_per_shard, &mut checkpoint)?
                    .index,
            );
        }
        let index = crate::gguf_group_index(members)?;
        for source in sources {
            checkpoint().map_err(|cause| LoaderError::OpenedSourceControl {
                label: source.source().logical_label().into(),
                source: cause,
            })?;
            source.verify_unchanged()?;
        }
        Ok(Self { sources, index })
    }
    pub fn index(&self) -> &crate::GgufGroupIndex<'a> {
        &self.index
    }
    pub fn sources(&self) -> &'a [AdmittedWeightSource] {
        self.sources
    }
    pub fn keyed_files(&self) -> Vec<crate::KeyedWeightFile> {
        self.index
            .source_order
            .iter()
            .map(|&ordinal| crate::KeyedWeightFile::gguf_source(self.sources[ordinal].clone()))
            .collect()
    }
}
