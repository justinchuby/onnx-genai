//! Stage the maintained matcher source and original MIT license for wheels.
use std::{env, fs, io, path::Path};
fn copy(source: &Path, target: &Path) -> io::Result<()> {
    println!("cargo:rerun-if-changed={}", source.display());
    let metadata = fs::symlink_metadata(source)?;
    if metadata.file_type().is_symlink() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "matcher source {} is a symlink; restore canonical regular source files",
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
            "matcher source must be regular files/directories",
        ));
    }
    Ok(())
}
fn main() {
    let result = (|| -> io::Result<()> {
        let source = env::var_os("CARGO_MANIFEST_DIR")
            .map(std::path::PathBuf::from)
            .ok_or_else(|| {
                io::Error::other("CARGO_MANIFEST_DIR is absent; build the matcher through Cargo")
            })?;
        let output = env::var_os("OUT_DIR")
            .map(std::path::PathBuf::from)
            .ok_or_else(|| {
                io::Error::other("OUT_DIR is absent; build the matcher through Cargo")
            })?;
        let version = env::var("CARGO_PKG_VERSION").map_err(io::Error::other)?;
        let target = output.join(format!("onnx-genai-fancy-regex-{version}"));
        if target.exists() {
            fs::remove_dir_all(&target)?;
        }
        fs::create_dir_all(&target)?;
        for name in [
            "Cargo.toml",
            "LICENSE",
            "README.md",
            "UPSTREAM.json",
            "CHANGES.md",
            "NOTICE.md",
            "RESOURCE_BOUNDARY.md",
            "verify_distribution.py",
            "build.rs",
            "src",
            "tests",
            "upstream",
        ] {
            copy(&source.join(name), &target.join(name))?;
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
            "stage maintained matcher source for wheel distribution: {}; restore the complete package and writable OUT_DIR",
            error
        );
    }
}
