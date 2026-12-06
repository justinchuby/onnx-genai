use super::*;
/// Only this module can mint a binding proof after actual original sources
/// have passed the canonical complete-group parser and immutability checks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AdmittedGroupEncoding(crate::keyed_weights::gguf::EncodingContext);
impl AdmittedGroupEncoding {
    pub(crate) fn context(self) -> crate::keyed_weights::gguf::EncodingContext {
        self.0
    }
}
/// A cold, borrowed view of original admitted GGUF members. Keeping the source
/// slice alive keeps each actual mapping alive; no new mapping or weight
/// decoding occurs. The executable binder consumes `keyed_files()` unchanged.
pub struct AdmittedGgufGroup<'a> {
    sources: &'a [AdmittedWeightSource],
    index: crate::GgufGroupIndex<'a>,
    encoding: AdmittedGroupEncoding,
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
            members
                .push(source.gguf_header_with_limits(max_header_bytes_per_shard, &mut checkpoint)?);
        }
        let index = crate::gguf_group_index(members).map_err(|source| {
            LoaderError::OpenedSourceValidation {
                label: format!(
                    "GGUF source group [{}]",
                    sources
                        .iter()
                        .enumerate()
                        .map(|(ordinal, member)| format!(
                            "member {ordinal}: {:?} at '{}'",
                            member.source().logical_label(),
                            member.source().path().display()
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                source: Box::new(source),
            }
        })?;
        for source in sources {
            checkpoint().map_err(|cause| LoaderError::OpenedSourceControl {
                label: source.source().logical_label().into(),
                source: cause,
            })?;
            source.verify_unchanged()?;
        }
        let encoding = AdmittedGroupEncoding(index.encoding_context());
        Ok(Self {
            sources,
            index,
            encoding,
        })
    }
    pub fn index(&self) -> &crate::GgufGroupIndex<'a> {
        &self.index
    }
    pub fn sources(&self) -> &'a [AdmittedWeightSource] {
        self.sources
    }
    /// Borrow one original tensor from its actual admitted member mapping.
    ///
    /// The canonical complete-group index determines both the original caller's
    /// member ordinal and the exact payload window. No pathname is reopened,
    /// member is reparsed or packed data is decoded. The returned view borrows
    /// this group and its retained source owners; header-only indexes do not
    /// provide this payload authority. Semantic value checks belong to callers.
    pub fn tensor_view(
        &self,
        original_key: &str,
    ) -> Result<crate::KeyedTensorView<'_>, LoaderError> {
        let missing = |detail: &str| {
            LoaderError::GraphBuild(format!(
                "admitted GGUF tensor {original_key:?}: {detail}; original group members [{}]; select an existing original tensor key from this complete source group",
                self.sources
                    .iter()
                    .enumerate()
                    .map(|(ordinal, source)| format!(
                        "member {ordinal}: {:?} at '{}'",
                        source.source().logical_label(),
                        source.source().path().display()
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        };
        let tensor = self
            .index
            .index
            .tensors
            .get(original_key)
            .ok_or_else(|| missing("key is absent from the original tensor inventory"))?;
        let ordinal = *self.index.tensor_sources.get(original_key)
            .ok_or_else(|| missing("canonical tensor has no original member ordinal; rebuild the group from its admitted sources"))?;
        let source = self.sources.get(ordinal)
            .ok_or_else(|| missing("canonical member ordinal is outside the retained source group; rebuild the group from its admitted sources"))?;
        let storage = &tensor.storage;
        let range_error = |detail: &str| {
            LoaderError::GraphBuild(format!(
                "admitted GGUF tensor {original_key:?}, member {ordinal} {:?} at '{}', byte offset {} and length {}: {detail}; restore the complete original member and rebuild its admitted group before reading tensor values",
                source.source().logical_label(),
                source.source().path().display(),
                storage.offset,
                storage.bytes
            ))
        };
        let end = storage
            .offset
            .checked_add(storage.bytes)
            .ok_or_else(|| range_error("payload range exceeds host indices"))?;
        let data = source.bytes().get(storage.offset..end).ok_or_else(|| {
            range_error("payload range exceeds the actual retained member mapping")
        })?;
        Ok(crate::KeyedTensorView {
            dtype: storage.dtype,
            shape: storage.shape.clone(),
            packed_format: tensor.packed_format,
            decoded_shape: tensor.decoded_shape.clone(),
            data,
        })
    }
    pub fn keyed_files(&self) -> Vec<crate::KeyedWeightFile> {
        self.index
            .source_order
            .iter()
            .map(|&ordinal| {
                crate::KeyedWeightFile::gguf_group_source(
                    self.sources[ordinal].clone(),
                    self.encoding,
                )
            })
            .collect()
    }
}
