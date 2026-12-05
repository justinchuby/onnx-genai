//! Resolved GGUF token attributes from pinned b12887 llama-vocab.cpp3066-3434.
//! Callers supply the declared tokenizer algorithm's EOS default. Current
//! registered byte-BPE profiles and SPM do not select FLINT/SOPRANO rules.
use super::{Facts, error, token_id};
use crate::{Result, TokenEventKind as Kind};
use std::borrow::Cow;

#[derive(Clone, Copy)]
struct Attr(u16);
impl Attr {
    const UNKNOWN: u16 = 1;
    const UNUSED: u16 = 2;
    const NORMAL: u16 = 4;
    const CONTROL: u16 = 8;
    const USER: u16 = 16;
    const BYTE: u16 = 32;
    fn declared(kind: Kind) -> Self {
        Self(match kind {
            Kind::Unknown => Self::UNKNOWN,
            Kind::Unused => Self::UNUSED,
            Kind::Normal => Self::NORMAL,
            Kind::Control => Self::CONTROL,
            Kind::UserDefined => Self::USER,
            Kind::Byte => Self::BYTE,
        })
    }
    fn has(self, bit: u16) -> bool {
        self.0 & bit != 0
    }
    fn add(&mut self, bit: u16) {
        self.0 |= bit;
    }
    // Match token_to_piece and special-token partition precedence, including
    // composite NORMAL|CONTROL, USER|CONTROL, and UNUSED|CONTROL attributes.
    fn semantic(self) -> Kind {
        if self.has(Self::CONTROL) {
            Kind::Control
        } else if self.has(Self::UNKNOWN) {
            Kind::Unknown
        } else if self.has(Self::USER) {
            Kind::UserDefined
        } else if self.has(Self::NORMAL) {
            Kind::Normal
        } else if self.has(Self::BYTE) {
            Kind::Byte
        } else {
            Kind::Unused
        }
    }
}
struct Group {
    key: &'static str,
    legacy: Option<&'static str>,
    aliases: &'static [&'static str],
}
const GROUPS: &[Group] = &[
    Group {
        key: "tokenizer.ggml.eot_token_id",
        legacy: None,
        aliases: &[
            "<|eot_id|>",
            "<|im_end|>",
            "<|end|>",
            "<end_of_turn>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "<EOT>",
            "_<EOT>",
            "[EOT]",
            "<｜end▁of▁sentence｜>",
            "<end_of_utterance>",
        ],
    },
    Group {
        key: "tokenizer.ggml.eom_token_id",
        legacy: None,
        aliases: &["<|eom_id|>"],
    },
    Group {
        key: "tokenizer.ggml.fim_pre_token_id",
        legacy: Some("tokenizer.ggml.prefix_token_id"),
        aliases: &[
            "<|fim_prefix|>",
            "<fim-prefix>",
            "<fim_prefix>",
            "<｜fim▁begin｜>",
            "<PRE>",
            "▁<PRE>",
            "<|code_prefix|>",
            "<|prefix|>",
            "<|plamo:fim_prefix|>",
        ],
    },
    Group {
        key: "tokenizer.ggml.fim_suf_token_id",
        legacy: Some("tokenizer.ggml.suffix_token_id"),
        aliases: &[
            "<|fim_suffix|>",
            "<fim-suffix>",
            "<fim_suffix>",
            "<｜fim▁hole｜>",
            "<SUF>",
            "▁<SUF>",
            "<|code_suffix|>",
            "<|suffix|>",
            "<|plamo:fim_suffix|>",
        ],
    },
    Group {
        key: "tokenizer.ggml.fim_mid_token_id",
        legacy: Some("tokenizer.ggml.middle_token_id"),
        aliases: &[
            "<|fim_middle|>",
            "<fim-middle>",
            "<fim_middle>",
            "<｜fim▁end｜>",
            "<MID>",
            "▁<MID>",
            "<|code_middle|>",
            "<|middle|>",
            "<|plamo:fim_middle|>",
        ],
    },
    Group {
        key: "tokenizer.ggml.fim_pad_token_id",
        legacy: None,
        aliases: &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"],
    },
    Group {
        key: "tokenizer.ggml.fim_rep_token_id",
        legacy: None,
        aliases: &[
            "<|fim_repo|>",
            "<|repo_name|>",
            "<fim-repo>",
            "<REPO>",
            "<reponame>",
        ],
    },
    Group {
        key: "tokenizer.ggml.fim_sep_token_id",
        legacy: None,
        aliases: &["<|file_sep|>", "<|plamo:file_separator|>"],
    },
];
const EOG: &[&str] = &[
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
    "<|ifm|im_end|>",
];

fn optional_id(facts: &Facts<'_>, key: &str, count: usize) -> Result<Option<usize>> {
    if facts.contains_key(key) {
        token_id(facts, key, count).map(Some)
    } else {
        Ok(None)
    }
}

pub(super) struct ResolvedTokenAttributes {
    pub kinds: Vec<Kind>,
    pub primary_eos_token_id: Option<u32>,
    pub facts: Result<onnx_genai_metadata::TokenFacts>,
}
pub(super) fn numeric_id_value(
    value: Option<&onnx_runtime_loader::GgufMetadataValue<'_>>,
) -> Option<u32> {
    match value {
        Some(onnx_runtime_loader::GgufMetadataValue::Uint32(id)) => Some(*id),
        Some(onnx_runtime_loader::GgufMetadataValue::Int32(id)) => u32::try_from(*id).ok(),
        _ => None,
    }
}
pub(super) fn numeric_facts(
    facts: &Facts<'_>,
    valid: impl Fn(u32) -> bool,
) -> Result<onnx_genai_metadata::TokenFacts> {
    let id = |key: &str| -> Result<Option<u32>> {
        if !facts.contains_key(key) {
            return Ok(None);
        }
        numeric_id_value(facts.get(key)).filter(|id|valid(*id)).map(Some).ok_or_else(||error(format!("GGUF {key} must name an actual source tokenizer input ID using INT32/UINT32; restore the numeric role declaration")))
    };
    let eot = id("tokenizer.ggml.eot_token_id")?;
    let mut eos: Vec<_> = [
        id("tokenizer.ggml.eos_token_id")?,
        eot,
        id("tokenizer.ggml.eom_token_id")?,
    ]
    .into_iter()
    .flatten()
    .collect();
    for slot in [5, 6, 7] {
        if let Some(value) = id(GROUPS[slot].key)? {
            eos.push(value);
        }
    }
    eos.sort_unstable();
    eos.dedup();
    Ok(onnx_genai_metadata::TokenFacts {
        bos_token_id: id("tokenizer.ggml.bos_token_id")?,
        pad_token_id: id("tokenizer.ggml.padding_token_id")?,
        sep_token_id: id("tokenizer.ggml.seperator_token_id")?,
        eos_token_id: eos,
        eot_token_id: eot,
        ..Default::default()
    })
}

pub(super) fn resolve(
    facts: &Facts<'_>,
    tokens: &[Cow<'_, str>],
    declared: &[Kind],
    default_eos: Option<usize>,
) -> Result<ResolvedTokenAttributes> {
    let count = tokens.len();
    // Validate the original BYTE declaration before any CONTROL override can
    // project away its kind. Ordinary spellings resembling bytes remain valid.
    for (id, (word, kind)) in tokens.iter().zip(declared).enumerate() {
        if *kind == Kind::Byte {
            let bytes = word.as_bytes();
            let canonical = bytes.len() == 6
                && bytes.starts_with(b"<0x")
                && bytes[5] == b'>'
                && bytes[3..5]
                    .iter()
                    .all(|b| b.is_ascii_digit() || (b'A'..=b'F').contains(b));
            if !canonical {
                return Err(error(format!(
                    "GGUF tokenizer.ggml.token_type declares BYTE at ID {id} with noncanonical spelling {word:?}; restore its <0xNN> uppercase byte spelling"
                )));
            }
        }
    }
    let mut attrs: Vec<_> = declared.iter().copied().map(Attr::declared).collect();
    let mut ids = [None; 8];
    let mut ambiguous_stop_group = None;
    for (slot, group) in GROUPS.iter().enumerate() {
        let mut configured = optional_id(facts, group.key, count)?;
        if let Some(key) = group.legacy
            && let Some(legacy) = optional_id(facts, key, count)?
        {
            configured = Some(legacy);
        }
        if configured.is_none() {
            let candidates: Vec<_> = tokens
                .iter()
                .enumerate()
                .filter(|(_, word)| group.aliases.contains(&word.as_ref()))
                .map(|(id, _)| id)
                .collect();
            if candidates.len() > 1 {
                // EOT aliases all acquire CONTROL in the unconditional EOG
                // pass, making the chosen internal EOT ID redundant. Likewise
                // already-CONTROL FIM aliases have identical projected policy;
                // their unexported inferred EOG membership cannot affect the
                // later composition predicates below. Keep no guessed ID.
                const MEMBERSHIP_SENSITIVE: &[&str] = &[
                    "<|end|>",
                    "<|call|>",
                    "<|calls|>",
                    "<|return|>",
                    "<|flush|>",
                    "</s>",
                    "<|tool_response>",
                    "<|plamo:eos|>",
                ];
                let invariant = candidates.iter().all(|&id| {
                    let word = tokens[id].as_ref();
                    EOG.contains(&word)
                        || (attrs[id].has(Attr::CONTROL) && !MEMBERSHIP_SENSITIVE.contains(&word))
                });
                if matches!(slot, 0 | 1 | 5 | 6 | 7)
                    && candidates
                        .iter()
                        .any(|&id| !EOG.contains(&tokens[id].as_ref()))
                {
                    ambiguous_stop_group = Some(group.key);
                }
                if !invariant {
                    let choices: Vec<_> = candidates
                        .iter()
                        .map(|&id| format!("{id}: {:?}", tokens[id]))
                        .collect();
                    return Err(error(format!(
                        "GGUF {} is absent with multiple upstream unordered alias candidates [{}] whose selection changes resolved token policy; declare {} explicitly to select the actual special ID",
                        group.key,
                        choices.join(", "),
                        group.key
                    )));
                }
            } else if let Some(&id) = candidates.first() {
                attrs[id].add(Attr::CONTROL);
                configured = Some(id);
            }
        }
        ids[slot] = configured;
    }
    // This pass precedes EOG CONTROL promotion in upstream, so an EOG-only
    // promotion does not retrospectively acquire UNUSED from its spelling.
    for (word, attr) in tokens.iter().zip(&mut attrs) {
        if attr.has(Attr::CONTROL) && word.contains("unused") {
            attr.add(Attr::UNUSED);
        }
    }
    let mut eog = vec![false; count];
    for id in [ids[5], ids[6], ids[7]].into_iter().flatten() {
        eog[id] = true;
    }
    for (id, word) in tokens.iter().enumerate() {
        if EOG.contains(&word.as_ref()) {
            eog[id] = true;
            attrs[id].add(Attr::CONTROL);
        }
    }
    for (word, attr) in tokens.iter().zip(&mut attrs) {
        if ["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"].contains(&word.as_ref()) {
            *attr = Attr(Attr::USER);
        }
    }
    // The default is supplied by the explicit tokenizer algorithm; metadata
    // overrides it. Enabled-boundary explicit-ID requirements stay intact.
    let eos = optional_id(facts, "tokenizer.ggml.eos_token_id", count)?
        .or(default_eos.filter(|&id| id < count));
    for id in [eos, ids[0], ids[1]].into_iter().flatten() {
        eog[id] = true;
    }
    let in_eog = |word: &str| {
        tokens
            .iter()
            .enumerate()
            .any(|(id, token)| token.as_ref() == word && eog[id])
    };
    let has_call = in_eog("<|call|>") || in_eog("<|calls|>");
    let normal_end = has_call && (in_eog("<|return|>") || in_eog("<|flush|>")) && in_eog("<|end|>");
    if normal_end {
        for (id, word) in tokens.iter().enumerate() {
            if word.as_ref() == "<|end|>" {
                eog[id] = false;
                attrs[id] = Attr(Attr::USER);
            }
        }
    }
    let marker = tokens
        .iter()
        .any(|word| word.as_ref() == "<rfl:parameter name=\"")
        || tokens.iter().enumerate().any(|(id, word)| {
            eog[id] && ["<|tool_response>", "<|plamo:eos|>"].contains(&word.as_ref())
        });
    if marker {
        for (id, word) in tokens.iter().enumerate() {
            if word.as_ref() == "</s>" && eog[id] {
                attrs[id] = Attr(Attr::NORMAL);
            }
        }
    }
    let token_facts = (|| {
        if let Some(key) = ambiguous_stop_group {
            return Err(error(format!(
                "GGUF {key} has multiple aliases whose stopping membership is unresolved; declare its numeric ID before preparing generation metadata (ordinary token-kind projection remains unchanged)"
            )));
        }
        let mut result = numeric_facts(facts, |id| usize::try_from(id).is_ok_and(|id| id < count))?;
        result.eos_token_id = eog
            .iter()
            .enumerate()
            .filter(|(_, stop)| **stop)
            .map(|(id, _)| {
                u32::try_from(id).map_err(|_| {
                    error("GGUF stopping ID exceeds u32; reduce its input vocabulary".into())
                })
            })
            .collect::<Result<Vec<_>>>()?;
        result.eot_token_id = ids[0]
            .filter(|&id| eog[id])
            .map(u32::try_from)
            .transpose()
            .map_err(|_| error("GGUF EOT ID exceeds u32; reduce its input vocabulary".into()))?;
        Ok(result)
    })();
    Ok(ResolvedTokenAttributes {
        kinds: attrs.into_iter().map(Attr::semantic).collect(),
        primary_eos_token_id: eos
            .map(u32::try_from)
            .transpose()
            .map_err(|_| error("GGUF primary EOS exceeds u32; reduce input vocabulary".into()))?,
        facts: token_facts,
    })
}

#[cfg(test)]
mod resolved_facts_tests {
    use super::*;
    use onnx_runtime_loader::GgufMetadataValue as Fact;
    #[test]
    fn resolved_eog_keeps_distinct_numeric_roles_registered_rules_and_original_kinds() {
        let tokens: Vec<_> = [
            "ordinary",
            "not-EOS",
            "numeric-EOT",
            "numeric-EOM",
            "<|im_end|>",
            "<|fim_pad|>",
            "<|channel|>",
            "<rfl:parameter name=\"",
            "</s>",
            "<|call|>",
            "<|return|>",
            "<|end|>",
        ]
        .into_iter()
        .map(Cow::Borrowed)
        .collect();
        let facts = Facts::from([
            ("tokenizer.ggml.eos_token_id", Fact::Uint32(8)),
            ("tokenizer.ggml.eot_token_id", Fact::Uint32(2)),
            ("tokenizer.ggml.eom_token_id", Fact::Uint32(3)),
            ("tokenizer.ggml.bos_token_id", Fact::Uint32(0)),
            ("tokenizer.ggml.padding_token_id", Fact::Uint32(0)),
            ("tokenizer.ggml.seperator_token_id", Fact::Uint32(0)),
        ]);
        let resolved =
            resolve(&facts, &tokens, &vec![Kind::Normal; tokens.len()], Some(1)).unwrap();
        assert_eq!(resolved.primary_eos_token_id, Some(8));
        assert_eq!(
            resolved.kinds,
            vec![
                Kind::Normal,
                Kind::Normal,
                Kind::Normal,
                Kind::Normal,
                Kind::Control,
                Kind::Control,
                Kind::UserDefined,
                Kind::Normal,
                Kind::Normal,
                Kind::Control,
                Kind::Control,
                Kind::UserDefined
            ]
        );
        let facts = resolved.facts.unwrap();
        assert_eq!(facts.eos_token_id, vec![2, 3, 4, 5, 8, 9, 10]);
        assert_eq!(facts.eot_token_id, Some(2));
        assert_eq!(facts.bos_token_id, Some(0));
        assert_eq!(facts.pad_token_id, Some(0));
        assert_eq!(facts.sep_token_id, Some(0));
    }
    #[test]
    fn ambiguous_control_aliases_keep_kinds_but_refuse_invented_generation_stops() {
        let tokens: Vec<_> = ["<|fim_pad|>", "[PAD]", "ordinary"]
            .into_iter()
            .map(Cow::Borrowed)
            .collect();
        let kinds = vec![Kind::Control, Kind::Control, Kind::Normal];
        let resolved = resolve(&Facts::new(), &tokens, &kinds, Some(2)).unwrap();
        assert_eq!(resolved.kinds, kinds);
        assert!(
            resolved
                .facts
                .unwrap_err()
                .to_string()
                .contains("declare its numeric ID")
        );
        let explicit = Facts::from([("tokenizer.ggml.fim_pad_token_id", Fact::Uint32(0))]);
        let resolved = resolve(&explicit, &tokens, &kinds, Some(2)).unwrap();
        assert_eq!(resolved.kinds, kinds);
        assert_eq!(resolved.facts.unwrap().eos_token_id, vec![0, 2]);
    }
}
