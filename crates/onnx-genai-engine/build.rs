//! Stage canonical third-party notices for dependency OUT_DIR wheel includes.
use std::{env, fs, io, path::Path};

fn stage_file(source: &Path, target: &Path) -> io::Result<()> {
    println!("cargo:rerun-if-changed={}", source.display());
    let metadata = fs::symlink_metadata(source).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "inspect third-party notice {}: {error}; restore this canonical source file",
                source.display()
            ),
        )
    })?;
    if !metadata.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "third-party notice {} must be a regular file; restore the canonical notice",
                source.display()
            ),
        ));
    }
    fs::copy(source, target).map(|_| ()).map_err(|error| io::Error::new(error.kind(),
        format!("stage third-party notice {} at {}: {error}; restore the source and ensure OUT_DIR is writable", source.display(), target.display())))
}

fn main() {
    let source = env::var_os("CARGO_MANIFEST_DIR").expect("Cargo supplies CARGO_MANIFEST_DIR");
    let out = env::var_os("OUT_DIR").expect("Cargo supplies OUT_DIR");
    let destination = Path::new(&out).join("onnx-genai-engine-notices");
    let result = (|| -> io::Result<()> {
        if destination.exists() {
            fs::remove_dir_all(&destination)?;
        }
        let target = destination.join("llama.cpp");
        fs::create_dir_all(&target)?;
        let source = Path::new(&source).join("src/speculative/ngram_map");
        stage_file(&source.join("LICENSE.llama.cpp"), &target.join("LICENSE"))?;
        stage_file(&source.join("NOTICE.md"), &target.join("NOTICE.md"))
    })();
    if let Err(error) = result {
        panic!(
            "stage llama.cpp notices at {}: {error}; restore the canonical n-gram map notices and ensure OUT_DIR is writable",
            destination.display()
        );
    }
}
