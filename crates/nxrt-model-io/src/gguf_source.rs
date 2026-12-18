//! Complete GGUF source role identity; decoder and companion are distinct roles.
use std::path::{Path, PathBuf};
/// A nonempty, ordered list of distinct member paths. Header split numbering
/// remains authoritative for metadata and weight offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufSourceFiles {
    members: Vec<PathBuf>,
}
impl GgufSourceFiles {
    pub fn new(members: Vec<PathBuf>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !members.is_empty(),
            "GGUF exact member role is empty; provide every original split including metadata-only member zero"
        );
        let mut paths = std::collections::BTreeSet::new();
        for p in &members {
            anyhow::ensure!(
                paths.insert(p),
                "GGUF exact member role repeats '{}'; supply each member once",
                p.display()
            );
        }
        Ok(Self { members })
    }
    pub fn members(&self) -> &[PathBuf] {
        &self.members
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufSourceSelection {
    /// Discover only exact canonical numbered siblings declared by this entry's header.
    Discover(PathBuf),
    /// Admit precisely this selected artifact role, never a sibling-directory guess.
    Exact(GgufSourceFiles),
}
impl GgufSourceSelection {
    pub fn exact(members: Vec<PathBuf>) -> anyhow::Result<Self> {
        Ok(Self::Exact(GgufSourceFiles::new(members)?))
    }
    /// Path to display or associate with the role. This does not select the
    /// metadata member or replace the complete list for an exact role.
    pub fn anchor(&self) -> &Path {
        match self {
            Self::Discover(p) => p,
            Self::Exact(files) => &files.members[0],
        }
    }
    /// Resolve members against the current directory without opening files.
    pub fn absolute(&self) -> anyhow::Result<Self> {
        Ok(match self {
            Self::Discover(p) => Self::Discover(std::path::absolute(p)?),
            Self::Exact(files) => Self::exact(
                files
                    .members
                    .iter()
                    .map(std::path::absolute)
                    .collect::<std::io::Result<Vec<_>>>()?,
            )?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gguf_exact_selection_requires_nonempty_unique_role_without_requiring_filenames() {
        let empty = GgufSourceSelection::exact(vec![]).unwrap_err();
        assert!(empty.to_string().contains("metadata-only member zero"));
        let duplicate = GgufSourceSelection::exact(vec!["same".into(), "same".into()]).unwrap_err();
        assert!(duplicate.to_string().contains("repeats 'same'"));

        let members = vec![PathBuf::from("weights-second"), PathBuf::from("metadata")];
        let source = GgufSourceSelection::exact(members.clone()).unwrap();
        assert_eq!(source.anchor(), members[0]);
        let GgufSourceSelection::Exact(files) = source else {
            panic!("exact selection")
        };
        assert_eq!(files.members(), members);
    }
}
