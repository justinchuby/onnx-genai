//! Verify immutable model assets through a caller-owned directory capability.

mod durability;
pub use durability::open_directory_for_durability;

use anyhow::{Context, ensure};
use cap_std::fs::Dir;
use std::collections::{BTreeMap, BTreeSet};

/// Whether the caller is inspecting a resumable transfer or a publication.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CacheExtent {
    Partial,
    Complete,
}

/// Check relative members and their exact or partial lengths. The optional
/// root manifest entry is reserved for the caller's publication record. The
/// caller admits names and sizes, excludes concurrent writers, and owns
/// integrity hashes and changes to cache state.
pub fn verify_cached_files<'a>(
    directory: &Dir,
    source_id: &str,
    manifest_name: &str,
    files: impl IntoIterator<Item = (&'a str, u64)>,
    extent: CacheExtent,
) -> anyhow::Result<()> {
    let mut expected = BTreeMap::new();
    for (name, bytes) in files {
        ensure!(
            name != manifest_name && expected.insert(name, bytes).is_none(),
            "cached model '{source_id}' repeats or reserves member {name:?}; restore the original artifact manifest"
        );
    }
    let mut found = BTreeSet::new();
    let mut stack = vec![(directory.try_clone()?, String::new())];
    while let Some((dir, prefix)) = stack.pop() {
        for entry in dir.entries()? {
            let entry = entry?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| anyhow::anyhow!("non-UTF-8 cached package path"))?;
            let path = format!("{prefix}{name}");
            let kind = entry.file_type()?;
            if path == manifest_name {
                ensure!(
                    kind.is_file(),
                    "cache manifest {manifest_name:?} for '{source_id}' is not a regular file; restore the original publication record or redownload the model"
                );
            } else if kind.is_dir() {
                let nested = format!("{path}/");
                ensure!(
                    expected.keys().any(|file| file.starts_with(&nested)),
                    "unexpected cache directory {path:?}; restore the immutable package"
                );
                stack.push((dir.open_dir(&name)?, nested));
            } else {
                let bytes = expected.get(path.as_str()).with_context(|| {
                    format!("unexpected cache file {path:?}; restore the immutable package")
                })?;
                ensure!(
                    kind.is_file(),
                    "cache file {path:?} is not regular; restore the immutable package"
                );
                let actual = entry.metadata()?.len();
                ensure!(
                    match extent {
                        CacheExtent::Partial => actual <= *bytes,
                        CacheExtent::Complete => actual == *bytes,
                    },
                    "cached model '{source_id}' file {path:?} has invalid length {actual}, expected {bytes}; cancel or redownload this entry"
                );
                found.insert(path);
            }
        }
    }
    ensure!(
        extent == CacheExtent::Partial || found.len() == expected.len(),
        "cached model '{source_id}' is missing files; download the package again"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resumed_cache_allows_prefixes_but_publication_requires_all_exact_lengths() {
        let root = tempfile::tempdir().unwrap();
        let dir = Dir::open_ambient_dir(root.path(), cap_std::ambient_authority()).unwrap();
        dir.create_dir("nested").unwrap();
        dir.write("nested/model", b"part").unwrap();
        let files = [("nested/model", 5), ("weights", 2)];
        let verify = |extent| verify_cached_files(&dir, "fixture", "manifest", files, extent);

        verify(CacheExtent::Partial).unwrap();
        assert!(
            verify(CacheExtent::Complete)
                .unwrap_err()
                .to_string()
                .contains("invalid length")
        );
        dir.write("nested/model", b"whole").unwrap();
        assert!(
            verify(CacheExtent::Complete)
                .unwrap_err()
                .to_string()
                .contains("missing files")
        );
        dir.write("weights", b"ok").unwrap();
        dir.write("manifest", b"cache record").unwrap();
        verify(CacheExtent::Complete).unwrap();
        dir.write("weights", b"too long").unwrap();
        assert!(
            verify(CacheExtent::Partial)
                .unwrap_err()
                .to_string()
                .contains("invalid length")
        );
    }

    #[test]
    fn cached_files_reject_members_outside_the_admitted_inventory() {
        let root = tempfile::tempdir().unwrap();
        let dir = Dir::open_ambient_dir(root.path(), cap_std::ambient_authority()).unwrap();
        dir.write("unexpected", b"extra").unwrap();
        let error = verify_cached_files(
            &dir,
            "fixture",
            "manifest",
            [("expected", 1)],
            CacheExtent::Partial,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("unexpected cache file \"unexpected\"")
        );
    }

    #[test]
    fn publication_record_is_not_a_payload_member_or_directory() {
        let root = tempfile::tempdir().unwrap();
        let dir = Dir::open_ambient_dir(root.path(), cap_std::ambient_authority()).unwrap();
        dir.create_dir("manifest").unwrap();
        dir.write("manifest/weights", b"xx").unwrap();
        let error = verify_cached_files(
            &dir,
            "fixture",
            "manifest",
            [("manifest/weights", 2)],
            CacheExtent::Complete,
        )
        .unwrap_err();
        let message = error.to_string();
        assert!(message.contains("manifest \"manifest\" for 'fixture' is not a regular file"));
        assert!(message.contains("redownload the model"));
        let error = verify_cached_files(
            &dir,
            "fixture",
            "manifest",
            [("manifest", 2)],
            CacheExtent::Partial,
        )
        .unwrap_err();
        assert!(error.to_string().contains("reserves member \"manifest\""));
    }

    #[cfg(unix)]
    #[test]
    fn cached_assets_never_follow_symbolic_links_as_payload_or_manifest() {
        let root = tempfile::tempdir().unwrap();
        let dir = Dir::open_ambient_dir(root.path(), cap_std::ambient_authority()).unwrap();
        std::os::unix::fs::symlink("missing", root.path().join("payload")).unwrap();
        let error = verify_cached_files(
            &dir,
            "fixture",
            "manifest",
            [("payload", 2)],
            CacheExtent::Partial,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cache file \"payload\" is not regular")
        );

        dir.remove_file("payload").unwrap();
        std::os::unix::fs::symlink("missing", root.path().join("manifest")).unwrap();
        let error = verify_cached_files(
            &dir,
            "fixture",
            "manifest",
            [("payload", 2)],
            CacheExtent::Partial,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("manifest \"manifest\" for 'fixture' is not a regular file")
        );
    }
}
