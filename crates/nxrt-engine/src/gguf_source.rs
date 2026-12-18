//! Explicit complete GGUF role selection; decoder and companion are distinct roles.
use std::path::{Path, PathBuf};
/// A nonempty exact member list. Header split numbering remains authoritative;
/// caller order does not select metadata authority or reinterpret offsets.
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
    /// Display/authority anchor only. Execution of Exact always consumes all members.
    pub fn anchor(&self) -> &Path {
        match self {
            Self::Discover(p) => p,
            Self::Exact(files) => &files.members[0],
        }
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn absolute(&self) -> anyhow::Result<Self> {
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
        assert!(GgufSourceSelection::exact(vec![]).is_err());
        assert!(GgufSourceSelection::exact(vec!["same".into(), "same".into()]).is_err());
        let source =
            GgufSourceSelection::exact(vec!["metadata".into(), "weights-second".into()]).unwrap();
        let GgufSourceSelection::Exact(files) = source else {
            panic!("exact selection")
        };
        assert_eq!(files.members().len(), 2);
    }
}
