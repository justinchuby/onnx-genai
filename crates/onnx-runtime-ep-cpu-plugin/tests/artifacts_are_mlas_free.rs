//! CPU artifacts remain independent of MLAS under every Cargo feature set.
//! These gates inspect Cargo's actual resolved graph and the complete symbol
//! table, with positive controls that prevent empty probes from passing.
mod cdylib_resolve;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn rejects_mlas(name: &str) -> bool {
    name.to_ascii_lowercase().contains("mlas")
}

/// Walk Cargo's resolve nodes rather than approximating its feature resolver.
fn inspect_resolution(metadata: &serde_json::Value, root_name: &str) -> Result<usize, String> {
    let packages = metadata["packages"].as_array().ok_or("missing packages")?;
    let by_id: HashMap<&str, &serde_json::Value> = packages
        .iter()
        .map(|package| {
            package["id"]
                .as_str()
                .map(|id| (id, package))
                .ok_or("package missing id")
        })
        .collect::<Result<_, _>>()?;
    let root = packages
        .iter()
        .find(|package| package["name"] == root_name)
        .ok_or("root package missing")?;
    let root_id = root["id"].as_str().ok_or("root id missing")?;
    let nodes = metadata["resolve"]["nodes"]
        .as_array()
        .ok_or("actual resolve graph missing; --no-deps cannot prove this contract")?;
    let nodes: HashMap<&str, &serde_json::Value> = nodes
        .iter()
        .map(|node| {
            node["id"]
                .as_str()
                .map(|id| (id, node))
                .ok_or("resolve node missing id")
        })
        .collect::<Result<_, _>>()?;
    let mut seen = HashSet::new();
    let mut pending = vec![root_id];
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        let package = by_id.get(id).ok_or("resolved package missing metadata")?;
        let name = package["name"].as_str().ok_or("package name missing")?;
        if rejects_mlas(name) {
            return Err(format!("{root_name} resolves forbidden dependency {name}"));
        }
        // Old opt-in surfaces must disappear too, even if disabled in this run.
        let features = package["features"]
            .as_object()
            .ok_or("package feature table missing")?;
        for (feature, members) in features {
            if rejects_mlas(feature)
                || members
                    .as_array()
                    .ok_or("feature members missing")?
                    .iter()
                    .any(|member| member.as_str().is_some_and(rejects_mlas))
            {
                return Err(format!(
                    "{name} retains forbidden feature {feature}: {members}"
                ));
            }
        }
        let node = nodes.get(id).ok_or("resolved node missing")?;
        for feature in node["features"]
            .as_array()
            .ok_or("resolved features missing")?
        {
            if feature.as_str().is_some_and(rejects_mlas) {
                return Err(format!("{name} activated forbidden feature {feature}"));
            }
        }
        for dependency in node["dependencies"]
            .as_array()
            .ok_or("resolved dependencies missing")?
        {
            pending.push(dependency.as_str().ok_or("dependency id missing")?);
        }
    }
    let root_node = nodes[root_id];
    let active: HashSet<_> = root_node["features"]
        .as_array()
        .ok_or("root resolved features missing")?
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    for feature in root["features"]
        .as_object()
        .ok_or("root feature table missing")?
        .keys()
    {
        if !active.contains(feature.as_str()) {
            return Err(format!(
                "scoped feature matrix failed to activate {root_name}/{feature}"
            ));
        }
    }
    Ok(seen.len())
}

// Feature discovery alone may omit dependencies; the audit below must still use
// Cargo's complete resolve graph. Package qualification avoids enabling unrelated
// workspace members' optional features through workspace-wide --all-features.
fn qualified_features(metadata: &serde_json::Value, package: &str) -> String {
    let root = metadata["packages"]
        .as_array()
        .expect("workspace packages")
        .iter()
        .find(|entry| entry["name"] == package)
        .expect("audited package is a workspace member");
    root["features"]
        .as_object()
        .expect("public Cargo feature table")
        .keys()
        .map(|feature| format!("{package}/{feature}"))
        .collect::<Vec<_>>()
        .join(",")
}

#[test]
fn all_cpu_and_plugin_features_resolve_without_mlas_or_old_opt_ins() {
    let discovery =
        std::process::Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
            .args([
                "metadata",
                "--format-version",
                "1",
                "--locked",
                "--offline",
                "--no-deps",
            ])
            .current_dir(root())
            .output()
            .expect("discover workspace public feature tables");
    assert!(
        discovery.status.success(),
        "feature discovery failed: {}",
        String::from_utf8_lossy(&discovery.stderr)
    );
    let discovery: serde_json::Value =
        serde_json::from_slice(&discovery.stdout).expect("feature discovery JSON");
    for package in ["onnx-runtime-ep-cpu", "onnx-runtime-ep-cpu-plugin"] {
        let features = qualified_features(&discovery, package);
        assert!(
            !features.is_empty(),
            "{package} feature matrix must not be empty"
        );
        let manifest = root().join("crates").join(package).join("Cargo.toml");
        let result = std::process::Command::new(
            std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()),
        )
        .args([
            "metadata",
            "--format-version",
            "1",
            "--locked",
            "--offline",
            "--features",
        ])
        .arg(&features)
        .arg("--manifest-path")
        .arg(&manifest)
        .current_dir(root())
        .output()
        .expect("run cargo metadata; install Cargo and fetch the locked registry before this gate");
        assert!(
            result.status.success(),
            "cargo metadata for {} with scoped features {features} failed; provision the locked dependencies for this public feature matrix before the offline audit:\n{}",
            manifest.display(),
            String::from_utf8_lossy(&result.stderr)
        );
        let metadata: serde_json::Value =
            serde_json::from_slice(&result.stdout).expect("cargo metadata JSON");
        let count = inspect_resolution(&metadata, package).unwrap_or_else(|error| {
            panic!("{package} actual package-qualified feature graph: {error}")
        });
        assert!(
            count > 5,
            "resolve reached only {count} packages; probe was vacuous"
        );
    }
}

#[test]
fn feature_discovery_qualifies_every_public_feature_without_other_members() {
    let metadata = serde_json::json!({"packages":[
        {"name":"cpu","features":{"default":["full"],"full":[],"research":[]}},
        {"name":"unrelated","features":{"needs_uncached_dependency":[]}}
    ]});
    let features = qualified_features(&metadata, "cpu");
    let actual: HashSet<_> = features.split(',').collect();
    assert_eq!(
        actual,
        HashSet::from(["cpu/default", "cpu/full", "cpu/research"])
    );
}

#[test]
fn resolved_graph_probe_rejects_dependency_and_feature_regressions() {
    let clean = serde_json::json!({"packages":[
        {"id":"cpu","name":"cpu","features":{"full":[]}},
        {"id":"math","name":"native-math","features":{}}
    ],"resolve":{"nodes":[
        {"id":"cpu","features":["full"],"dependencies":["math"]},
        {"id":"math","features":[],"dependencies":[]}
    ]}});
    assert_eq!(inspect_resolution(&clean, "cpu").unwrap(), 2);
    let mut dependency = clean.clone();
    dependency["packages"][1]["name"] = "mlas-sys".into();
    assert!(
        inspect_resolution(&dependency, "cpu")
            .unwrap_err()
            .contains("forbidden dependency")
    );
    let mut feature = clean.clone();
    feature["packages"][0]["features"]["mlas"] = serde_json::json!([]);
    assert!(
        inspect_resolution(&feature, "cpu")
            .unwrap_err()
            .contains("forbidden feature")
    );
    let mut forwarding = clean.clone();
    forwarding["packages"][0]["features"]["full"] = serde_json::json!(["math/mlas"]);
    assert!(inspect_resolution(&forwarding, "cpu").is_err());
    let mut inactive = clean.clone();
    inactive["packages"][0]["features"]["research"] = serde_json::json!([]);
    assert!(
        inspect_resolution(&inactive, "cpu")
            .unwrap_err()
            .contains("failed to activate cpu/research")
    );
    let mut empty = clean;
    empty["resolve"] = serde_json::Value::Null;
    assert!(inspect_resolution(&empty, "cpu").is_err());
}

/// POSIX nm puts the symbol name first. Exclude native Rust names (including
/// Mach-O's extra underscore), then identify the external C/C++ MLAS namespace.
fn mlas_symbols(table: &str) -> Vec<String> {
    table
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .filter(|name| {
            let normalized = name.strip_prefix('_').unwrap_or(name);
            let rust = normalized.starts_with('R')
                || name.rfind("17h").is_some_and(|at| {
                    let tail = &name[at + 3..];
                    tail.len() == 17
                        && tail.ends_with('E')
                        && tail.as_bytes()[..16].iter().all(u8::is_ascii_hexdigit)
                });
            !rust
                && (normalized.starts_with("Mlas")
                    || normalized.starts_with("mlas_")
                    || (normalized.starts_with('Z') && normalized.contains("Mlas")))
        })
        .map(str::to_owned)
        .collect()
}

#[test]
fn symbol_probe_detects_external_mlas_without_matching_native_names() {
    assert_eq!(mlas_symbols("MlasGemm T 123 40\n_MlasComputeSoftmax T 456 50\n_ZN12MlasQNBitGemm7ComputeEv t 789 60\n").len(),3);
    assert!(mlas_symbols("_RNvC_native_mlas_probe t 123 40\n__RNvC_native_mlas_probe t 123 40\n_ZN4nxrt10mlas_probe17h0123456789abcdefE t 123 40\nnxrt_mlas_free T 123 40\n").is_empty());
}

#[test]
fn the_cdylib_complete_symbol_table_contains_no_external_mlas() {
    if !cfg!(any(target_os = "linux", target_os = "macos")) {
        eprintln!(
            "complete nm table gate runs on ELF/Mach-O; dependency and wheel gates remain mandatory"
        );
        return;
    }
    let path = cdylib_resolve::find_cpu_plugin_cdylib();
    let output = std::process::Command::new("nm")
        .arg("-P")
        .arg(&path)
        .output()
        .expect("run nm; install binutils or Xcode command line tools");
    assert!(
        output.status.success(),
        "nm -P {} failed: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let table = String::from_utf8(output.stdout).expect("nm symbol table is UTF-8");
    let count = table.lines().filter(|line| !line.trim().is_empty()).count();
    assert!(
        count > 100,
        "nm read only {count} symbols from {}; complete table is required",
        path.display()
    );
    let symbols = mlas_symbols(&table);
    assert!(
        symbols.is_empty(),
        "external MLAS symbols in {}: {symbols:?}",
        path.display()
    );
}

#[test]
fn wheel_build_has_no_mlas_feature_or_research_escape_hatch() {
    let setup = std::fs::read_to_string(root().join("python/nxrt-ep-cpu/setup.py")).unwrap();
    assert!(
        setup.contains("CARGO_FEATURES: list[str] = []"),
        "wheel must request the native feature set explicitly"
    );
    assert!(
        !setup.to_ascii_lowercase().contains("mlas"),
        "wheel retains a removed MLAS feature/opt-in surface"
    );
    assert!(
        setup.contains("_verify_features(candidate)"),
        "the packaged library must still be checked against requested build metadata"
    );
}
