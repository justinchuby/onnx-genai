//! Filename-based GGUF artifact selection from an ordered source catalog.
//!
//! Selection neither opens files nor certifies their headers. The caller owns
//! catalog size limits, path admission, and any source-specific lookup context.

use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, sync::LazyLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SidecarKind {
    Mmproj,
    Mtp,
    Dflash,
    Eagle3,
    Dspark,
}

impl SidecarKind {
    const ALL: [Self; 5] = [
        Self::Mmproj,
        Self::Mtp,
        Self::Dflash,
        Self::Eagle3,
        Self::Dspark,
    ];

    pub fn parse(value: &str) -> anyhow::Result<Self> {
        match value {
            "mmproj" => Ok(Self::Mmproj),
            "mtp" => Ok(Self::Mtp),
            "dflash" => Ok(Self::Dflash),
            "eagle3" => Ok(Self::Eagle3),
            "dspark" => Ok(Self::Dspark),
            _ => anyhow::bail!(
                "unknown sidecar {value:?}; choose mmproj, mtp, dflash, eagle3 or dspark"
            ),
        }
    }

    pub fn is_draft(self) -> bool {
        self != Self::Mmproj
    }

    fn keyword(self) -> &'static str {
        match self {
            Self::Mmproj => "mmproj",
            Self::Mtp => "mtp-",
            Self::Dflash => "dflash-",
            Self::Eagle3 => "eagle3-",
            Self::Dspark => "dspark-",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GgufArtifacts {
    pub primary: Vec<String>,
    pub sidecars: Vec<SidecarArtifact>,
    /// Kinds selected or proven absent by the complete catalog. Present but
    /// unrequested files do not establish coverage.
    pub resolved_sidecars: BTreeSet<SidecarKind>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SidecarArtifact {
    pub kind: SidecarKind,
    pub files: Vec<String>,
}

impl GgufArtifacts {
    /// Retain the previous companion roles for an immutable source while
    /// preserving the primary and any newly resolved roles.
    pub fn retain_previous_companions(
        &mut self,
        previous: &Self,
        source_id: &str,
    ) -> anyhow::Result<()> {
        ensure!(
            self.primary == previous.primary,
            "GGUF augmentation changed the primary files for '{source_id}'; delete the old artifact set before selecting another primary"
        );
        for sidecar in &previous.sidecars {
            if !self
                .sidecars
                .iter()
                .any(|selected| selected.kind == sidecar.kind)
            {
                self.sidecars.push(sidecar.clone());
            }
        }
        self.resolved_sidecars
            .extend(previous.resolved_sidecars.iter().copied());
        Ok(())
    }

    /// Verify that a stored selection removed only complete companion roles
    /// and invalidated coverage of every removed role.
    pub fn validate_companion_shrink(&self, previous: &Self) -> anyhow::Result<()> {
        ensure!(
            self.primary == previous.primary
                && self
                    .sidecars
                    .iter()
                    .all(|role| previous.sidecars.contains(role))
                && self
                    .resolved_sidecars
                    .is_subset(&previous.resolved_sidecars),
            "GGUF cleanup may only remove complete sidecar roles and coverage; preserve every primary and its exact immutable metadata"
        );
        for removed in previous
            .sidecars
            .iter()
            .filter(|role| !self.sidecars.contains(role))
        {
            ensure!(
                !self.resolved_sidecars.contains(&removed.kind),
                "GGUF cleanup left stale coverage for removed sidecar {:?}; invalidate it before publication",
                removed.kind
            );
        }
        Ok(())
    }

    /// Drop every complete companion role touched by the selected files.
    /// Primary files are not removable through a companion operation.
    pub fn remove_companions_touching(
        &mut self,
        removed: &BTreeSet<String>,
        source_id: &str,
    ) -> anyhow::Result<()> {
        ensure!(
            !self.primary.iter().any(|name| removed.contains(name)),
            "sidecar deletion would remove primary GGUF files for '{source_id}'; delete the model instead"
        );
        self.sidecars.retain(|sidecar| {
            let keep = !sidecar.files.iter().any(|name| removed.contains(name));
            if !keep {
                self.resolved_sidecars.remove(&sidecar.kind);
            }
            keep
        });
        Ok(())
    }

    fn role_names(&self) -> impl Iterator<Item = &str> {
        self.primary
            .iter()
            .chain(self.sidecars.iter().flat_map(|sidecar| &sidecar.files))
            .map(String::as_str)
    }

    pub fn names(&self) -> BTreeSet<&str> {
        self.role_names().collect()
    }

    fn distinct_role_names(&self) -> anyhow::Result<BTreeSet<&str>> {
        let mut names = BTreeSet::new();
        for name in self.role_names() {
            ensure!(
                names.insert(name),
                "GGUF artifact roles repeat or overlap file {name:?}; use a catalog with a distinct file set for each primary or sidecar role"
            );
        }
        Ok(names)
    }

    pub fn validate(&self, names: &BTreeSet<String>) -> anyhow::Result<()> {
        ensure!(
            !self.primary.is_empty()
                || (!self.sidecars.is_empty() && self.sidecars.iter().all(|s| s.kind.is_draft())),
            "cached GGUF artifact set has neither primary nor draft files; restore a primary or draft-only artifact manifest (projectors require a primary)"
        );
        let mut kinds = BTreeSet::new();
        ensure!(
            self.sidecars
                .iter()
                .all(|s| !s.files.is_empty() && kinds.insert(s.kind)),
            "cached GGUF sidecar roles are empty or duplicated; restore the original artifact manifest"
        );
        let roles = self.distinct_role_names()?;
        ensure!(
            self.sidecars
                .iter()
                .all(|s| self.resolved_sidecars.contains(&s.kind)),
            "cached GGUF sidecar roles lack resolved-kind coverage; restore the complete immutable selection manifest"
        );
        ensure!(
            roles == names.iter().map(String::as_str).collect(),
            "cached GGUF artifact roles do not cover the selected files; restore the original artifact manifest"
        );
        Ok(())
    }
}

struct Filename<'a> {
    prefix: &'a str,
    tag: String,
    index: usize,
    count: usize,
}

fn filename(path: &str) -> Option<Filename<'_>> {
    static SPLIT: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?i)^(.+)-([0-9]{5})-of-([0-9]{5})$")
            .expect("constant split expression")
    });
    static TAG: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?i)[-.]([A-Z0-9_]+)$").expect("constant quant expression")
    });
    let stem = path.strip_suffix(".gguf")?;
    let (prefix, index, count) = if let Some(c) = SPLIT.captures(stem) {
        (c.get(1)?.as_str(), c[2].parse().ok()?, c[3].parse().ok()?)
    } else {
        (stem, 1, 1)
    };
    let tag = TAG
        .captures(prefix)
        .map(|c| c[1].to_ascii_uppercase())
        .unwrap_or_default();
    Some(Filename {
        prefix,
        tag,
        index,
        count,
    })
}

fn bits(tag: &str) -> i64 {
    tag.find(|c: char| c.is_ascii_digit())
        .and_then(|i| {
            tag[i..]
                .split(|c: char| !c.is_ascii_digit())
                .next()?
                .parse()
                .ok()
        })
        .unwrap_or(0)
}

fn tag_matches(path: &str, tag: &str) -> bool {
    let upper = path.to_ascii_uppercase();
    let tag = tag.to_ascii_uppercase();
    upper.match_indices(&tag).any(|(start, _)| {
        (start == 0 || matches!(upper.as_bytes()[start - 1], b'-' | b'.' | b'/'))
            && upper
                .as_bytes()
                .get(start + tag.len())
                .is_some_and(|b| matches!(b, b'.' | b'-'))
    })
}

fn primary(path: &str) -> bool {
    let basename = path.rsplit('/').next().unwrap_or(path);
    filename(path).is_some_and(|f| f.index == 1 && f.count > 0)
        && !basename.contains("imatrix")
        && !SidecarKind::ALL
            .iter()
            .any(|kind| basename.contains(kind.keyword()))
}

fn shards(names: &[&str], selected: &str) -> anyhow::Result<Vec<String>> {
    let Some(f) = filename(selected) else {
        return Ok(vec![selected.to_owned()]);
    };
    ensure!(
        (1..=f.count).contains(&f.index) && f.count <= names.len(),
        "GGUF shard {selected:?} has invalid shard index/count; publish complete 00001-of-NNNNN shards"
    );
    if f.count == 1 {
        return Ok(vec![selected.into()]);
    }
    let mut result = vec![None; f.count];
    for &name in names {
        if let Some(s) = filename(name)
            && s.prefix == f.prefix
            && s.count == f.count
        {
            ensure!(
                (1..=f.count).contains(&s.index) && result[s.index - 1].is_none(),
                "GGUF shard {name:?} has a duplicate or out-of-range index; repair the catalog"
            );
            result[s.index - 1] = Some(name.to_owned());
        }
    }
    result
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            name.with_context(|| {
                format!(
                    "GGUF artifact {selected:?} is missing shard {}; publish every declared shard",
                    i + 1
                )
            })
        })
        .collect()
}

/// Select primary and requested sidecar roles from a complete, bounded catalog.
///
/// The caller supplies unique, admitted relative names in source listing
/// order, which breaks ranking ties. `explicit_index` selects a resolved exact
/// member instead of inferring a primary from quantization tags. This can
/// include a non-GGUF member, whose contents must be qualified separately.
/// A member matched to more than one selected role is rejected.
pub fn select_gguf_artifacts(
    names: &[&str],
    tag: Option<&str>,
    explicit_index: Option<usize>,
    requested: &[SidecarKind],
) -> anyhow::Result<GgufArtifacts> {
    let find = |tag: &str| {
        names
            .iter()
            .copied()
            .find(|name| primary(name) && tag_matches(name, tag))
    };
    let model = if let Some(index) = explicit_index {
        Some(names.get(index).copied().with_context(|| {
            format!(
                "explicit artifact index {index} is outside the {}-entry catalog; resolve the exact member against this listing",
                names.len()
            )
        })?)
    } else {
        match tag {
            Some(t) => find(t),
            None => find("Q4_K_M")
                .or_else(|| find("Q8_0"))
                .or_else(|| names.iter().copied().find(|name| primary(name))),
        }
    };
    let path = model.unwrap_or_default();
    let model_parts = path.split('/').collect::<Vec<_>>();
    let model_quant = filename(path).map(|file| file.tag).unwrap_or_default();
    let mut sidecars = Vec::new();
    let mut resolved_sidecars = BTreeSet::new();
    for kind in SidecarKind::ALL {
        if model.is_none() && !kind.is_draft() {
            resolved_sidecars.insert(kind);
            continue;
        }
        let desired = if kind == SidecarKind::Mmproj {
            ""
        } else {
            tag.unwrap_or("")
        }
        .to_ascii_uppercase();
        let target_bits = bits(if desired.is_empty() {
            &model_quant
        } else {
            &desired
        });
        let mut best = None;
        for &name in names {
            let Some(f) = filename(name) else { continue };
            if !name.contains(kind.keyword()) || f.index != 1 {
                continue;
            }
            let parts = name.split('/').collect::<Vec<_>>();
            let depth = parts.len() - 1;
            if depth >= model_parts.len() || parts[..depth] != model_parts[..depth] {
                continue;
            }
            let exact =
                !desired.is_empty() && name.to_ascii_uppercase().contains(&format!("-{desired}."));
            let key = (depth, exact, -(bits(&f.tag) - target_bits).abs());
            if best.as_ref().is_none_or(|(old, _)| key > *old) {
                best = Some((key, name));
            }
        }
        if let Some((_, name)) = best {
            if requested.contains(&kind) {
                sidecars.push(SidecarArtifact {
                    kind,
                    files: shards(names, name)?,
                });
                resolved_sidecars.insert(kind);
            }
        } else {
            resolved_sidecars.insert(kind);
        }
    }
    let result = GgufArtifacts {
        resolved_sidecars,
        primary: if model.is_some() {
            shards(names, path)?
        } else {
            Vec::new()
        },
        sidecars,
    };
    ensure!(
        !result.primary.is_empty() || result.sidecars.iter().any(|s| s.kind.is_draft()),
        "no primary GGUF artifact matches quant {tag:?} and no requested draft resolved; choose a published quant, request a published draft sidecar, or use an explicit nxrt manifest variant"
    );
    result.distinct_role_names()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    #[test]
    fn dropping_one_companion_shard_removes_the_complete_role_but_not_absence_coverage() {
        use super::*;

        let previous = GgufArtifacts {
            primary: vec!["model.gguf".into()],
            sidecars: vec![
                SidecarArtifact {
                    kind: SidecarKind::Mtp,
                    files: vec!["mtp-00001.gguf".into(), "mtp-00002.gguf".into()],
                },
                SidecarArtifact {
                    kind: SidecarKind::Mmproj,
                    files: vec!["mmproj.gguf".into()],
                },
            ],
            resolved_sidecars: [SidecarKind::Mtp, SidecarKind::Mmproj, SidecarKind::Dflash]
                .into_iter()
                .collect(),
        };
        let mut selected = previous.clone();
        let invalid = BTreeSet::from(["model.gguf".into()]);
        assert!(
            selected
                .remove_companions_touching(&invalid, "test-model")
                .is_err()
        );
        assert_eq!(selected, previous);

        selected
            .remove_companions_touching(&BTreeSet::from(["mtp-00001.gguf".into()]), "test-model")
            .unwrap();
        assert_eq!(
            selected.names(),
            BTreeSet::from(["model.gguf", "mmproj.gguf"])
        );
        assert_eq!(
            selected.resolved_sidecars,
            BTreeSet::from([SidecarKind::Mmproj, SidecarKind::Dflash])
        );
        selected.validate_companion_shrink(&previous).unwrap();
        let mut partial = previous.clone();
        assert_eq!(
            partial.sidecars[0].files.pop().as_deref(),
            Some("mtp-00002.gguf")
        );
        assert!(
            partial
                .validate_companion_shrink(&previous)
                .unwrap_err()
                .to_string()
                .contains("complete sidecar roles")
        );
        let mut restored = selected.clone();
        restored
            .retain_previous_companions(&previous, "test-model")
            .unwrap();
        assert_eq!(restored.names(), previous.names());
        assert_eq!(restored.resolved_sidecars, previous.resolved_sidecars);

        selected.resolved_sidecars.insert(SidecarKind::Mtp);
        assert!(
            selected
                .validate_companion_shrink(&previous)
                .unwrap_err()
                .to_string()
                .contains("stale coverage")
        );
    }

    use super::*;

    #[test]
    fn exact_selection_does_not_infer_a_primary_from_the_quant() {
        let names = [
            "model-Q4_K_M.gguf",
            "artifacts/weights.bin",
            "artifacts/mmproj-F16.gguf",
        ];
        let result = select_gguf_artifacts(&names, None, Some(1), &[]).unwrap();
        assert_eq!(result.primary, ["artifacts/weights.bin"]);
        assert!(!result.resolved_sidecars.contains(&SidecarKind::Mmproj));
        assert!(result.resolved_sidecars.contains(&SidecarKind::Mtp));

        let error = select_gguf_artifacts(&names, None, Some(3), &[]).unwrap_err();
        assert!(error.to_string().contains("index 3"));
    }

    #[test]
    fn one_file_cannot_supply_two_selected_draft_roles() {
        let ambiguous = "mtp-dflash-Q4_K_M.gguf";
        let error = select_gguf_artifacts(
            &["model-Q4_K_M.gguf", ambiguous],
            None,
            None,
            &[SidecarKind::Mtp, SidecarKind::Dflash],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains(ambiguous),
            "expected the ambiguous member in the diagnostic: {error:#}"
        );
    }
}
