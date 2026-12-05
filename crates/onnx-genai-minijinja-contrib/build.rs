//! Stage exact maintained source and Apache notices for Python distribution.
use std::{env, fs, io, path::Path};
fn copy(source: &Path, target: &Path) -> io::Result<()> {
    println!("cargo:rerun-if-changed={}", source.display());
    let metadata = fs::symlink_metadata(source)?;
    if metadata.file_type().is_symlink() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "template dependency source {} is a symlink; restore its canonical regular source",
                source.display()
            ),
        ));
    }
    if metadata.is_dir() {
        fs::create_dir_all(target)?;
        let mut entries = fs::read_dir(source)?.collect::<Result<Vec<_>, _>>()?;
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            copy(&entry.path(), &target.join(entry.file_name()))?;
        }
    } else if metadata.is_file() {
        fs::copy(source, target)?;
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "template dependency source must contain regular files/directories",
        ));
    }
    Ok(())
}
fn main() {
    let result = (|| -> io::Result<()> {
        let get = |name| {
            env::var_os(name)
                .map(std::path::PathBuf::from)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::Other,
                        format!(
                            "{name} is absent; build the maintained template package through Cargo"
                        ),
                    )
                })
        };
        let source = get("CARGO_MANIFEST_DIR")?;
        let output = get("OUT_DIR")?;
        let name =
            env::var("CARGO_PKG_NAME").map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
        let version =
            env::var("CARGO_PKG_VERSION").map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
        let target = output.join(format!("{name}-{version}"));
        if target.exists() {
            fs::remove_dir_all(&target)?;
        }
        fs::create_dir_all(&target)?;
        for member in [
            "Cargo.toml",
            "build.rs",
            "LICENSE",
            "README.md",
            "doc-header.html",
            "NXRT-PATCHES.md",
            "UPSTREAM.json",
            "UPSTREAM-Cargo.toml",
            "UPSTREAM-Cargo.source.toml",
            "UPSTREAM-Cargo.lock",
            "UPSTREAM-VCS.json",
            "verify_distribution.py",
            "src",
            "tests",
            "upstream",
        ] {
            copy(&source.join(member), &target.join(member))?;
        }
        // Cargo-generated original manifest belongs to this maintained package,
        // not to the archived upstream package (preserved under UPSTREAM-*).
        if source.join("Cargo.toml.orig").is_file() {
            copy(
                &source.join("Cargo.toml.orig"),
                &target.join("Cargo.toml.orig"),
            )?;
        }
        Ok(())
    })();
    if let Err(error) = result {
        panic!("stage maintained template source/notices for distribution: {error}; restore complete package sources and a writable Cargo OUT_DIR");
    }
}
