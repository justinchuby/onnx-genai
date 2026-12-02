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

pub(super) fn resolve(
    facts: &Facts<'_>,
    tokens: &[Cow<'_, str>],
    declared: &[Kind],
    default_eos: Option<usize>,
) -> Result<Vec<Kind>> {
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
    Ok(attrs.into_iter().map(Attr::semantic).collect())
}
