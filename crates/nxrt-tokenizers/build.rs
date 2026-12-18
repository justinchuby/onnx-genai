//! Stage complete maintained dependency sources/licenses for Python artifacts.
use std::{env, fs, io, path::Path};
fn copy(source: &Path, target: &Path) -> io::Result<()> {
    println!("cargo:rerun-if-changed={}", source.display());
    let metadata = fs::symlink_metadata(source)?;
    if metadata.file_type().is_symlink() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "maintained dependency source {} is a symlink; restore canonical regular source files",
                source.display()
            ),
        ));
    }
    if metadata.is_dir() {
        fs::create_dir_all(target)?;
        let mut entries = fs::read_dir(source)?.collect::<Result<Vec<_>, _>>()?;
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            if entry.file_name() == "__pycache__"
                || entry.path().extension().is_some_and(|x| x == "pyc")
            {
                continue;
            }
            copy(&entry.path(), &target.join(entry.file_name()))?;
        }
    } else if metadata.is_file() {
        fs::copy(source, target)?;
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "maintained dependency source must be regular files/directories",
        ));
    }
    Ok(())
}
fn main() {
    // The private package only loads local assets. Keep the upstream HTTP
    // source intact without pulling Hub/Xet clients into the workspace lock.
    println!("cargo:rustc-check-cfg=cfg(feature, values(\"http\"))");
    let result = (|| -> io::Result<()> {
        let source = env::var_os("CARGO_MANIFEST_DIR")
            .map(std::path::PathBuf::from)
            .ok_or_else(|| {
                io::Error::other("CARGO_MANIFEST_DIR is absent; build the dependency through Cargo")
            })?;
        let output = env::var_os("OUT_DIR")
            .map(std::path::PathBuf::from)
            .ok_or_else(|| {
                io::Error::other("OUT_DIR is absent; build the dependency through Cargo")
            })?;
        let version = env::var("CARGO_PKG_VERSION").map_err(io::Error::other)?;
        let package = env::var("CARGO_PKG_NAME").map_err(io::Error::other)?;
        let target = output.join(format!("{package}-{version}"));
        if target.exists() {
            fs::remove_dir_all(&target)?;
        }
        fs::create_dir_all(&target)?;
        for required in [
            "Cargo.toml",
            "build.rs",
            "UPSTREAM.json",
            "CHANGES.md",
            "NOTICE.md",
            "RESOURCE_BOUNDARY.md",
            "verify_distribution.py",
            "src",
            "upstream",
        ] {
            if !source.join(required).exists() {
                return Err(io::Error::other(format!(
                    "maintained dependency source {required} is absent; restore the complete version-matched source before building"
                )));
            }
        }
        for name in [
            "Cargo.toml",
            "build.rs",
            "UPSTREAM.json",
            "UPSTREAM_VCS_TESTS.json",
            "CHANGES.md",
            "NOTICE.md",
            "README.md",
            "RESOURCE_BOUNDARY.md",
            "verify_distribution.py",
            "LICENSE",
            "LICENSE-MIT",
            "LICENSE-APACHE",
            "LICENSE-UNICODE",
            "src",
            "tests",
            "testdata",
            "benches",
            "examples",
            "resources",
            "upstream",
        ] {
            if source.join(name).exists() {
                copy(&source.join(name), &target.join(name))?;
            }
        }
        if source.join("Cargo.toml.orig").is_file() {
            copy(
                &source.join("Cargo.toml.orig"),
                &target.join("Cargo.toml.orig"),
            )?;
        }
        Ok(())
    })();
    if let Err(error) = result {
        panic!(
            "stage tokenizer source for wheel distribution: {error}; restore the complete package and writable OUT_DIR"
        );
    }
}
