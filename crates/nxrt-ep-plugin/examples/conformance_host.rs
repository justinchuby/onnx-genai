//! Native host fixture using the public factory macro without ORT kernel registration.
use nxrt_ep_cpu::{CpuBackend, CpuExecutionProvider};

nxrt_ep_plugin::export_ep_factories!(|| Box::new(
    CpuExecutionProvider::with_resources_and_backend(Default::default(), CpuBackend::Generic)
));
