#![cfg(any(target_os = "macos", target_os = "linux"))]

use onnx_runtime_ep_api::{EpConfig, abi::LegacyOrtEp};
use std::{path::Path, process::Command};

#[test]
fn explicit_wheel_roots_reach_the_plugin_before_factory_creation() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!("wheel-roots-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/wheel_roots.c");
    let config = EpConfig {
        options: [(
            "nxrt.pre_factory.fixture.roots".into(),
            "/wheel-b:/wheel-a".into(),
        )]
        .into(),
        ..Default::default()
    };
    for has_hook in [false, true] {
        let plugin = dir.join(if has_hook {
            "configured.so"
        } else {
            "plain.so"
        });
        let status = Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(if has_hook {
                "-DHAS_HOOK=1"
            } else {
                "-DHAS_HOOK=0"
            })
            .arg(&source)
            .arg("-o")
            .arg(&plugin)
            .status()
            .expect("run C compiler for plugin fixture");
        assert!(status.success());
        let error = |config: &EpConfig| {
            LegacyOrtEp::load(&plugin, config)
                .err()
                .unwrap()
                .to_string()
        };
        if has_hook {
            assert!(error(&config).contains("plugin factory requires ORT API version 0"));
        } else {
            assert!(
                error(&EpConfig::default()).contains("CreateEpFactories returned no factories")
            );
            assert!(error(&config).contains("require a plugin exporting nxrt_ep_configure_v1"));
        }
    }
}
