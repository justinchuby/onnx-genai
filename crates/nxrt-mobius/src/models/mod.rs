//! Shared model topologies selected by explicit input frontends.
pub mod audio_codec;
pub mod audio_mmproj;
pub mod causal_audio;
mod causal_stack;
pub mod clip;
pub mod decision;
pub mod dense;
pub mod depthformer;
pub mod dflash2;
pub mod dsa_mhc;
pub mod eagle3;
pub mod embedding;
pub mod encoder;
mod fixed_attention;
pub mod hybrid;

pub mod decoder;
pub mod hybrid_causal;
pub mod hybrid_mtp;

pub(crate) mod gemma4;
pub(crate) mod lfm3;
pub(crate) mod nemochonk;
pub mod rwkv;
pub mod sequential_hybrid;
mod state_ports;
pub mod wavtokenizer;
