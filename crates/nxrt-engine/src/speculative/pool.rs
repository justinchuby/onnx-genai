//! Zero-reload hot-switchable speculative proposer pool.
//!
//! Holds loaded speculative sidecars (Qwen4 Native MTP, DFlash2, EAGLE-3)
//! alongside the single resident trunk Engine so users can switch strategies
//! per request, via `POST /v1/speculative`, or via `--speculative-aliases`
//! (`qwen4@plain`, `qwen4@mtp`, `qwen4@dflash2`, `qwen4@dmtp`, `qwen4@eagle3`)
//! in < 1 ms without reloading the 22 GB trunk weights.

use std::collections::BTreeMap;
use std::path::Path;
#[cfg(feature = "native-backend")]
use std::sync::{Arc, Mutex};

use anyhow::bail;

use crate::config::{
    LoadedSidecarInfo, SpeculativeMode, SpeculativePoolStatus, SpeculativeSidecarKind,
    SpeculativeStrategyStats,
};

#[cfg(feature = "native-backend")]
use crate::native_speculative::dflash2::DFlash2Runner;
#[cfg(feature = "native-backend")]
use crate::native_speculative::eagle3::GgufEagle3Runner;
#[cfg(feature = "native-backend")]
use crate::native_speculative::qwen4_mtp::Qwen4MtpRunner;

#[derive(Default)]
pub(crate) struct ProposerPool {
    #[cfg(feature = "native-backend")]
    mtp: Option<Arc<Mutex<Qwen4MtpRunner>>>,
    #[cfg(feature = "native-backend")]
    mtp_path: Option<String>,
    #[cfg(feature = "native-backend")]
    dflash2: Option<Arc<Mutex<DFlash2Runner>>>,
    #[cfg(feature = "native-backend")]
    dflash2_path: Option<String>,
    #[cfg(feature = "native-backend")]
    eagle3: Option<Arc<Mutex<GgufEagle3Runner>>>,
    #[cfg(feature = "native-backend")]
    eagle3_path: Option<String>,
    stats: BTreeMap<String, SpeculativeStrategyStats>,
}

impl ProposerPool {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn install_mtp(&mut self, runner: Qwen4MtpRunner) {
        self.mtp_path = Some(runner.path().display().to_string());
        self.mtp = Some(Arc::new(Mutex::new(runner)));
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn mtp(&self) -> Option<Arc<Mutex<Qwen4MtpRunner>>> {
        self.mtp.as_ref().map(Arc::clone)
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn install_dflash2(&mut self, runner: DFlash2Runner) {
        self.dflash2_path = Some(runner.path().display().to_string());
        self.dflash2 = Some(Arc::new(Mutex::new(runner)));
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn dflash2(&self) -> Option<Arc<Mutex<DFlash2Runner>>> {
        self.dflash2.as_ref().map(Arc::clone)
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn install_eagle3(&mut self, runner: GgufEagle3Runner) {
        self.eagle3_path = Some(runner.path().display().to_string());
        self.eagle3 = Some(Arc::new(Mutex::new(runner)));
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn eagle3(&self) -> Option<Arc<Mutex<GgufEagle3Runner>>> {
        self.eagle3.as_ref().map(Arc::clone)
    }

    pub(crate) fn detach(&mut self, kind: SpeculativeSidecarKind) -> bool {
        match kind {
            SpeculativeSidecarKind::Mtp => {
                #[cfg(feature = "native-backend")]
                {
                    let had = self.mtp.take().is_some();
                    self.mtp_path = None;
                    had
                }
                #[cfg(not(feature = "native-backend"))]
                {
                    false
                }
            }
            SpeculativeSidecarKind::Dflash2 => {
                #[cfg(feature = "native-backend")]
                {
                    let had = self.dflash2.take().is_some();
                    self.dflash2_path = None;
                    had
                }
                #[cfg(not(feature = "native-backend"))]
                {
                    false
                }
            }
            SpeculativeSidecarKind::Eagle3 => {
                #[cfg(feature = "native-backend")]
                {
                    let had = self.eagle3.take().is_some();
                    self.eagle3_path = None;
                    had
                }
                #[cfg(not(feature = "native-backend"))]
                {
                    false
                }
            }
        }
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn record_request(
        &mut self,
        strategy: &str,
        steps: usize,
        proposed: usize,
        accepted: usize,
    ) {
        self.record_batch_delta(strategy, true, steps, proposed, accepted);
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn record_batch_delta(
        &mut self,
        strategy: &str,
        count_request: bool,
        steps_delta: usize,
        proposed_delta: usize,
        accepted_delta: usize,
    ) {
        let entry = self.stats.entry(strategy.to_owned()).or_default();
        if count_request {
            entry.requests = entry.requests.saturating_add(1);
        }
        entry.verification_steps = entry.verification_steps.saturating_add(steps_delta as u64);
        entry.proposed_tokens = entry.proposed_tokens.saturating_add(proposed_delta as u64);
        entry.accepted_tokens = entry.accepted_tokens.saturating_add(accepted_delta as u64);
        entry.mean_accept_length = if entry.verification_steps > 0 {
            1.0 + (entry.accepted_tokens as f64 / entry.verification_steps as f64)
        } else {
            0.0
        };
    }

    pub(crate) fn validate_mode(
        &self,
        mode: &SpeculativeMode,
        trunk_supports_mtp: bool,
        trunk_supports_dflash2: bool,
    ) -> anyhow::Result<()> {
        match mode {
            SpeculativeMode::GgufMtp { draft_max } => {
                if *draft_max == 0 {
                    bail!("mtp speculative mode requires draft_max >= 1");
                }
                if !trunk_supports_mtp {
                    bail!(
                        "loaded trunk does not export Qwen4 MTP hidden states and verify trajectories; MTP requires a Plugin/Metal Qwen4Exp GGUF trunk"
                    );
                }
                #[cfg(feature = "native-backend")]
                {
                    if self.mtp.is_none() {
                        bail!(
                            "MTP sidecar is not loaded in the proposer pool; attach one with --mtp-model or POST /v1/speculative {{\"action\":\"attach\",\"type\":\"mtp\",\"path\":\"...\"}}"
                        );
                    }
                    Ok(())
                }
                #[cfg(not(feature = "native-backend"))]
                {
                    bail!("GGUF MTP sidecar requires native-backend feature")
                }
            }
            SpeculativeMode::DFlash2 { draft_max } => {
                if *draft_max == 0 {
                    bail!("dflash2 speculative mode requires draft_max >= 1");
                }
                if !trunk_supports_dflash2 {
                    bail!(
                        "loaded trunk does not export hidden_tap_features and verify trajectories; DFlash2 requires a Plugin/Metal Qwen4Exp GGUF trunk"
                    );
                }
                #[cfg(feature = "native-backend")]
                {
                    if self.dflash2.is_none() {
                        bail!(
                            "DFlash2 sidecar is not loaded in the proposer pool; attach one with --dflash-model or POST /v1/speculative {{\"action\":\"attach\",\"type\":\"dflash2\",\"path\":\"...\"}}"
                        );
                    }
                    Ok(())
                }
                #[cfg(not(feature = "native-backend"))]
                {
                    bail!("DFlash2 sidecar requires native-backend feature")
                }
            }
            SpeculativeMode::Dmtp { draft_max } => {
                if *draft_max < 2 {
                    bail!("dmtp cooperative speculative mode requires draft_max >= 2");
                }
                if !trunk_supports_mtp || !trunk_supports_dflash2 {
                    bail!(
                        "loaded trunk must export both mtp_hidden_state and hidden_tap_features with verify trajectories for DMTP"
                    );
                }
                #[cfg(feature = "native-backend")]
                {
                    if self.mtp.is_none() || self.dflash2.is_none() {
                        bail!(
                            "DMTP requires both MTP and DFlash2 sidecars in the proposer pool; attach both via --mtp-model/--dflash-model or POST /v1/speculative"
                        );
                    }
                    Ok(())
                }
                #[cfg(not(feature = "native-backend"))]
                {
                    bail!("DMTP cooperative speculative mode requires native-backend feature")
                }
            }
            SpeculativeMode::GgufEagle3 { draft_max } => {
                if *draft_max == 0 {
                    bail!("eagle3 speculative mode requires draft_max >= 1");
                }
                if !trunk_supports_dflash2 {
                    bail!(
                        "loaded trunk does not export hidden_tap_features and verify trajectories for GGUF EAGLE-3"
                    );
                }
                #[cfg(feature = "native-backend")]
                {
                    if self.eagle3.is_none() {
                        bail!(
                            "EAGLE-3 sidecar is not loaded in the proposer pool; attach one with --eagle3-model or POST /v1/speculative {{\"action\":\"attach\",\"type\":\"eagle3\",\"path\":\"...\"}}"
                        );
                    }
                    Ok(())
                }
                #[cfg(not(feature = "native-backend"))]
                {
                    bail!("GGUF EAGLE-3 sidecar requires native-backend feature")
                }
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn status(
        &self,
        active: &SpeculativeMode,
        default_draft_max: usize,
        hot_switch_ready: bool,
        trunk_supports_mtp: bool,
        trunk_supports_dflash2: bool,
    ) -> SpeculativePoolStatus {
        #[allow(unused_mut)]
        let mut loaded_sidecars: Vec<LoadedSidecarInfo> = Vec::new();
        #[allow(unused_mut)]
        let mut available_modes = vec![
            "plain".to_owned(),
            "ngram-simple".to_owned(),
            "prompt-lookup".to_owned(),
        ];
        #[cfg(feature = "native-backend")]
        if let Some(path) = &self.mtp_path {
            loaded_sidecars.push(LoadedSidecarInfo {
                kind: SpeculativeSidecarKind::Mtp,
                path: path.clone(),
                ready: trunk_supports_mtp,
            });
            if trunk_supports_mtp {
                available_modes.push("mtp".to_owned());
            }
        }
        #[cfg(feature = "native-backend")]
        if let Some(path) = &self.dflash2_path {
            loaded_sidecars.push(LoadedSidecarInfo {
                kind: SpeculativeSidecarKind::Dflash2,
                path: path.clone(),
                ready: trunk_supports_dflash2,
            });
            if trunk_supports_dflash2 {
                available_modes.push("dflash2".to_owned());
            }
        }
        #[cfg(feature = "native-backend")]
        if self.mtp.is_some()
            && self.dflash2.is_some()
            && trunk_supports_mtp
            && trunk_supports_dflash2
        {
            available_modes.push("dmtp".to_owned());
        }
        #[cfg(feature = "native-backend")]
        if let Some(path) = &self.eagle3_path {
            loaded_sidecars.push(LoadedSidecarInfo {
                kind: SpeculativeSidecarKind::Eagle3,
                path: path.clone(),
                ready: trunk_supports_dflash2,
            });
            if trunk_supports_dflash2 {
                available_modes.push("eagle3".to_owned());
            }
        }
        #[cfg(not(feature = "native-backend"))]
        let _ = (trunk_supports_mtp, trunk_supports_dflash2);
        let (active_type, active_draft_max) = describe_mode(active, default_draft_max);
        SpeculativePoolStatus {
            active_type: active_type.to_owned(),
            active_draft_max,
            hot_switch_ready,
            loaded_sidecars,
            available_modes,
            stats: self.stats.clone(),
        }
    }
}

pub(crate) fn describe_mode(mode: &SpeculativeMode, default_width: usize) -> (&'static str, usize) {
    match mode {
        SpeculativeMode::None => ("plain", 0),
        SpeculativeMode::DraftModel => ("draft-simple", default_width),
        SpeculativeMode::PromptLookup { max_tokens, .. } => ("prompt-lookup", *max_tokens),
        SpeculativeMode::NgramSimple(cfg) => ("ngram-simple", cfg.size_m()),
        SpeculativeMode::NgramMap(cfg) => (cfg.kind().as_str(), cfg.draft_width().get()),
        SpeculativeMode::NgramMod(cfg) => ("ngram-mod", cfg.maximum_draft().get()),
        SpeculativeMode::Mtp(cfg) => ("draft-mtp", cfg.num_speculative_tokens),
        SpeculativeMode::Eagle3(cfg) => ("draft-eagle3", cfg.num_speculative_tokens),
        SpeculativeMode::GgufMtp { draft_max } => ("mtp", *draft_max),
        SpeculativeMode::DFlash2 { draft_max } => ("dflash2", *draft_max),
        SpeculativeMode::Dmtp { draft_max } => ("dmtp", *draft_max),
        SpeculativeMode::GgufEagle3 { draft_max } => ("eagle3", *draft_max),
    }
}

#[allow(dead_code)]
pub(crate) fn validate_sidecar_path(path: &Path) -> anyhow::Result<()> {
    if !path.is_file() {
        bail!(
            "speculative sidecar file '{}' does not exist or is not a regular file",
            path.display()
        );
    }
    Ok(())
}
