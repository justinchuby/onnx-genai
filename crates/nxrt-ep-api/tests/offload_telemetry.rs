#![cfg(all(not(miri), any(target_os = "macos", target_os = "linux")))]

use nxrt_ep_api::abi::cuda_plugin::{
    CUDA_EP_LIB_ENV, cuda_plugin_filename, loaded_cuda_offload_stats, probe_cuda_available,
};
use std::{path::Path, process::Command};

#[test]
fn observing_telemetry_never_loads_a_plugin() {
    const CHILD: &str = "NXRT_OFFLOAD_FIXTURE_CHILD";
    if std::env::var_os(CHILD).is_some() {
        assert_eq!(loaded_cuda_offload_stats(), None);
        assert!(probe_cuda_available(0));
        assert_eq!(loaded_cuda_offload_stats(), Some(Default::default()));
        assert_eq!(loaded_cuda_offload_stats(), None);
        assert_eq!(loaded_cuda_offload_stats().unwrap().page_ins, 7);
        return;
    }

    // Give the process-wide plugin cache and discovery environment a fresh lifetime.
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = root
        .join("target")
        .join(format!("offload-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let library = dir.join(cuda_plugin_filename());
    let built = Command::new("cc")
        .args(["-shared", "-fPIC"])
        .arg(root.join("tests/fixtures/offload_telemetry.c"))
        .arg("-o")
        .arg(&library)
        .status()
        .expect("compile telemetry fixture");
    assert!(built.success());
    let status = Command::new(std::env::current_exe().unwrap())
        .env(CHILD, "1")
        .env(CUDA_EP_LIB_ENV, &library)
        .status()
        .expect("run telemetry fixture");
    std::fs::remove_dir_all(dir).unwrap();
    assert!(status.success());
}
