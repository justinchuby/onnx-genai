//! The `nxrt-ep-cpu` wheel is built from this crate, and its packaging is only
//! exercised by a tag-triggered release workflow. These tests pin the parts of
//! it that would otherwise fail for the first time at release time.

use std::path::{Path, PathBuf};

fn wheel_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../python/nxrt-ep-cpu")
        .canonicalize()
        .expect("the nxrt-ep-cpu packaging directory exists next to this crate")
}

fn read(name: &str) -> String {
    let path = wheel_dir().join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// The wheel's smoke command must name a file that exists, via `{package}`.
///
/// cibuildwheel is invoked as `cibuildwheel python/nxrt-ep-cpu` **from the
/// repository root**, so `{project}` expands to the repository root and
/// `{package}` to this directory. Writing `{project}/check_wheel.py` therefore
/// produces `python: can't open file '/project/check_wheel.py'` — and because
/// the wheel job only runs on an `nxrt-ep-v*` tag, that failure would appear
/// for the first time during a release, in all four wheel lanes at once.
#[test]
fn wheel_test_command_names_a_file_that_exists() {
    let pyproject = read("pyproject.toml");
    let line = pyproject
        .lines()
        .find(|l| l.trim_start().starts_with("test-command"))
        .expect("pyproject.toml declares a cibuildwheel test-command");

    assert!(
        !line.contains("{project}"),
        "test-command uses {{project}} (the repository root): {line}"
    );

    let script = line
        .split("{package}/")
        .nth(1)
        .and_then(|rest| {
            rest.split(|c: char| c.is_whitespace() || c == '\'' || c == '"')
                .next()
        })
        .unwrap_or_else(|| panic!("test-command does not reference a {{package}} path: {line}"));
    let path = wheel_dir().join(script);
    assert!(
        path.exists(),
        "the wheel's test-command runs {script}, which does not exist at {}",
        path.display()
    );
}

/// Every CPU wheel runner OS must have a native plugin build in ordinary CI.
/// Resolve runner matrices and step-level OS restrictions instead of counting
/// command strings, so removing a matrix row cannot leave a false proof.
#[test]
fn every_cpu_wheel_platform_has_a_native_ci_plugin_build() {
    let publish: serde_yaml::Value = serde_yaml::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../.github/workflows/publish-ep-plugins.yml"),
        )
        .expect("read plugin publishing workflow"),
    )
    .expect("publishing workflow YAML");
    let cpu = publish
        .get("jobs")
        .and_then(|jobs| jobs.get("cpu"))
        .expect("publishing workflow has CPU wheel job");
    let systems = runner_systems(cpu);
    assert_eq!(
        systems,
        std::collections::BTreeSet::from(["linux", "windows", "darwin"]),
        "CPU wheel platform inventory changed; review packaging and native CI coverage together"
    );
    let steps = cpu
        .get("steps")
        .and_then(serde_yaml::Value::as_sequence)
        .expect("CPU wheel job has steps");
    assert!(
        steps.iter().any(|step| step
            .get("uses")
            .and_then(serde_yaml::Value::as_str)
            .is_some_and(|action| action.starts_with("pypa/cibuildwheel@"))),
        "CPU release job must actually build wheels"
    );
    let built = systems_building_native_plugin_in_ci();
    let missing: Vec<_> = systems.difference(&built).collect();
    assert!(
        missing.is_empty(),
        "CPU wheels target {systems:?}, but native plugin build steps in CI cover only {built:?}; missing {missing:?}"
    );
}

/// `sys.platform`-style names of every operating system on which some `ci.yml`
/// step compiles the native plugin cdylib.
fn systems_building_native_plugin_in_ci() -> std::collections::BTreeSet<&'static str> {
    let ci: &'static str = Box::leak(
        std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.github/workflows/ci.yml"),
        )
        .expect("read ci.yml")
        .into_boxed_str(),
    );
    let workflow: serde_yaml::Value = serde_yaml::from_str(ci).expect("ci.yml parses as YAML");
    let jobs = workflow
        .get("jobs")
        .and_then(serde_yaml::Value::as_mapping)
        .expect("ci.yml declares jobs");

    let mut built = std::collections::BTreeSet::new();
    for (_, job) in jobs {
        let job_systems = runner_systems(job);
        let Some(steps) = job.get("steps").and_then(serde_yaml::Value::as_sequence) else {
            continue;
        };
        for step in steps {
            let run = step
                .get("run")
                .and_then(serde_yaml::Value::as_str)
                .unwrap_or_default();
            if !run.contains("cargo build")
                || !run.contains("-p onnx-runtime-ep-cpu-plugin")
                || run.contains("--features mlas")
            {
                continue;
            }
            let condition = step
                .get("if")
                .and_then(serde_yaml::Value::as_str)
                .unwrap_or_default();
            built.extend(
                job_systems
                    .iter()
                    .filter(|os| runs_on_system(condition, os)),
            );
        }
    }
    built
}

/// The operating systems a job's runners provide, expanding `matrix.os`.
///
/// Only `runs-on` shapes this repository uses are understood; an unrecognised
/// one contributes nothing, which can only make the coverage assertion
/// stricter.
fn runner_systems(job: &serde_yaml::Value) -> std::collections::BTreeSet<&'static str> {
    let runs_on = job
        .get("runs-on")
        .and_then(serde_yaml::Value::as_str)
        .unwrap_or_default();
    if !runs_on.contains("${{") {
        return runner_label_system(runs_on).into_iter().collect();
    }
    let Some(matrix) = job.get("strategy").and_then(|s| s.get("matrix")) else {
        return std::collections::BTreeSet::new();
    };
    // `runs-on: ${{ matrix.os }}` over either `matrix.include[].os` or a plain
    // `matrix.os` list.
    let include = matrix
        .get("include")
        .and_then(serde_yaml::Value::as_sequence)
        .map(|rows| {
            rows.iter()
                .filter_map(|row| row.get("os"))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let plain = matrix
        .get("os")
        .and_then(serde_yaml::Value::as_sequence)
        .map(|values| values.iter().collect::<Vec<_>>())
        .unwrap_or_default();
    include
        .into_iter()
        .chain(plain)
        .filter_map(serde_yaml::Value::as_str)
        .filter_map(runner_label_system)
        .collect()
}

/// Map a GitHub runner label (`ubuntu-latest`, `windows-11-arm`, ...) to the
/// `sys.platform`-style name `setup.py` uses.
fn runner_label_system(label: &str) -> Option<&'static str> {
    match label {
        l if l.contains("ubuntu") => Some("linux"),
        l if l.contains("windows") => Some("windows"),
        l if l.contains("macos") => Some("darwin"),
        _ => None,
    }
}

/// Whether a step-level `if:` expression still runs on `system`.
///
/// Only `runner.os` comparisons restrict the operating system; other
/// conditions (`always()`, event filters) gate *when* a step runs, not where,
/// so they are ignored.
fn runs_on_system(condition: &str, system: &str) -> bool {
    let runner_os = match system {
        "linux" => "Linux",
        "windows" => "Windows",
        "darwin" => "macOS",
        _ => return false,
    };
    let excluded = condition.contains(&format!("runner.os != '{runner_os}'"));
    let equality = condition.split("runner.os == '").skip(1).count() > 0;
    let included = condition.contains(&format!("runner.os == '{runner_os}'"));
    !excluded && (!equality || included)
}
