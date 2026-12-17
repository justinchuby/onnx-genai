// Small original-source admission for authored test files; no path-reopening binder.
#[derive(Debug)]
struct Mapping;
impl nxrt_memory_api::source_mapping::ExternalMappingAdmission for Mapping {
    fn reserve(
        &self,
        _path: &std::path::Path,
        _bytes: u64,
    ) -> Result<
        Box<dyn nxrt_memory_api::source_mapping::ExternalMappingLease>,
        Box<dyn std::error::Error + Send + Sync>,
    > {
        Ok(Box::new(()))
    }
}
pub fn open(path: &std::path::Path) -> nxrt_loader::AdmittedWeightSource {
    let parent = path.parent().unwrap();
    let name = path.file_name().unwrap().to_str().unwrap();
    nxrt_loader::OpenedWeightSource::open_confined(parent, name, name)
        .unwrap()
        .admit_and_map(std::sync::Arc::new(Mapping), || Ok(()))
        .unwrap()
}
