//! Plugin-EP device-side logits sampling via `pkg.nxrt._private::SampleLogits`.
//!
//! Compiles a single-node `SampleLogits` session on the decoder's plugin
//! execution provider (e.g. Drift Metal) lazily per single-row logits shape so
//! both greedy argmax and stochastic (`Temperature / TopK (k <= 64) / TopP /
//! MinP`) decode execute on the accelerator directly from the pooled shared
//! logits buffer instead of scanning the full vocabulary on CPU.

use std::sync::Arc;

use anyhow::{Context, bail};
use onnx_genai_ort::DeviceSampleParams;
use onnx_runtime_ep_api::ExecutionProvider;
use onnx_runtime_ir::{
    DataType, Dim, Graph, Node, NodeId, RUNTIME_DOMAIN, Shape,
    sample_logits::{self, MAX_FAST_TOP_K, PARAMS_LEN, RESULT_LEN},
};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};

use crate::logits::TokenId;

pub(super) struct DeviceLogitsSampler {
    ep: Arc<dyn ExecutionProvider>,
    state: std::sync::Mutex<DeviceLogitsSamplerState>,
}

struct DeviceLogitsSamplerState {
    compiled: Option<(Vec<usize>, InferenceSession)>,
    params_tensor: Option<Tensor>,
    disabled: bool,
}

impl DeviceLogitsSampler {
    pub(super) fn new(ep: Arc<dyn ExecutionProvider>) -> Self {
        Self {
            ep,
            state: std::sync::Mutex::new(DeviceLogitsSamplerState {
                compiled: None,
                params_tensor: None,
                disabled: false,
            }),
        }
    }

    /// Whether `params` can be evaluated bit-equivalently by the fast
    /// `pkg.nxrt._private::SampleLogits` kernel:
    /// - greedy (`None`, `p.greedy`, or `p.temperature <= 0.0`), or
    /// - `1 <= top_k <= 64` when `temperature_last || temperature == 1.0` (so
    ///   TopK ranks unscaled raw logits with identical tie-breaking to CPU).
    pub(super) fn params_admitted(params: Option<&DeviceSampleParams>) -> bool {
        let Some(p) = params else {
            return true;
        };
        if p.greedy || p.temperature <= 0.0 {
            return true;
        }
        (1..=MAX_FAST_TOP_K).contains(&p.top_k) && (p.temperature_last || p.temperature == 1.0)
    }

    /// Attempt to sample `logits` on the plugin device.
    ///
    /// Returns:
    /// - `Ok(Some(token))` when the device sampler ran and selected `token`,
    /// - `Ok(None)` when the shape/dtype/params fall outside the device op
    ///   contract (caller falls back to zero-copy host sampling),
    /// - `Err(_)` on non-finite logits or a hard runtime error.
    pub(super) fn try_sample(
        &self,
        logits: &Tensor,
        params: Option<&DeviceSampleParams>,
    ) -> anyhow::Result<Option<TokenId>> {
        if logits.dtype != DataType::Float32 || !Self::params_admitted(params) {
            return Ok(None);
        }
        let Some(vocab) = sample_logits::single_row_vocab(&logits.shape) else {
            return Ok(None);
        };
        if i32::try_from(vocab).is_err() {
            return Ok(None);
        }

        let Ok(mut guard) = self.state.lock() else {
            return Ok(None);
        };
        if guard.disabled {
            return Ok(None);
        }

        if guard
            .compiled
            .as_ref()
            .is_none_or(|(shape, _)| shape.as_slice() != logits.shape.as_slice())
        {
            match Self::compile_session(Arc::clone(&self.ep), &logits.shape) {
                Ok(session) => {
                    guard.compiled = Some((logits.shape.clone(), session));
                }
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "plugin EP does not claim SampleLogits; using host zero-copy sampler"
                    );
                    guard.disabled = true;
                    return Ok(None);
                }
            }
        }

        let encoded = match params {
            None => sample_logits::encode_params(0.0, 1, 1.0, 0.0, true, 0.0, false),
            Some(p) => {
                let greedy = p.greedy
                    || p.temperature <= 0.0
                    || (p.top_k == 1 && (p.temperature_last || p.temperature == 1.0));
                sample_logits::encode_params(
                    p.temperature,
                    if greedy { 1 } else { p.top_k },
                    p.top_p,
                    p.min_p,
                    greedy,
                    p.rng_value,
                    p.temperature_last,
                )
            }
        };

        let DeviceLogitsSamplerState {
            compiled,
            params_tensor,
            disabled,
        } = &mut *guard;
        let (_, session) = compiled.as_mut().expect("compiled above");
        let params_ref = if let Some(tensor) = params_tensor.as_mut()
            && let Ok(bytes) = tensor.unique_host_bytes_mut()
            && bytes.len() == PARAMS_LEN * 4
        {
            for (dst, &val) in bytes.chunks_exact_mut(4).zip(&encoded) {
                dst.copy_from_slice(&val.to_le_bytes());
            }
            tensor as &Tensor
        } else {
            let tensor = Tensor::from_f32(&[PARAMS_LEN], &encoded)
                .context("allocate SampleLogits params tensor")?;
            *params_tensor = Some(tensor);
            params_tensor.as_ref().expect("stored above")
        };

        // Standalone plugin kernels (like Drift's `SampleLogitsKernel`) compile
        // shaders lazily inside `execute` and may decline devices lacking
        // subgroup/256-thread support; treat runtime unavailability as a clean
        // one-shot fallback to the host zero-copy sampler while keeping
        // non-finite logits a hard error.
        let outputs = match session.run(&[("logits", logits), ("params", params_ref)]) {
            Ok(outputs) => outputs,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "device SampleLogits execution declined; falling back to host zero-copy sampler"
                );
                *disabled = true;
                return Ok(None);
            }
        };
        let result = outputs
            .first()
            .context("device SampleLogits returned no output")?;
        let raw = result.as_bytes();
        anyhow::ensure!(
            result.dtype == DataType::Int32 && raw.len() >= RESULT_LEN * 4,
            "device SampleLogits returned unexpected output {:?} ({} bytes)",
            result.dtype,
            raw.len()
        );
        let token_id = i32::from_le_bytes(raw[0..4].try_into().unwrap());
        let non_finite = i32::from_le_bytes(raw[4..8].try_into().unwrap());
        if non_finite != 0 {
            bail!("native decoder produced non-finite logits");
        }
        let token = u32::try_from(token_id)
            .ok()
            .filter(|&id| (id as usize) < vocab)
            .with_context(|| {
                format!("device SampleLogits returned out-of-range token id {token_id} for vocab {vocab}")
            })?;
        Ok(Some(token))
    }

    fn compile_session(
        ep: Arc<dyn ExecutionProvider>,
        logits_shape: &[usize],
    ) -> anyhow::Result<InferenceSession> {
        let mut graph = Graph::new();
        graph.opset_imports.insert(RUNTIME_DOMAIN.into(), 1);
        let ir_shape = Shape::from(
            logits_shape
                .iter()
                .map(|&d| Dim::Static(d))
                .collect::<Vec<_>>(),
        );
        let l_id = graph.create_value(DataType::Float32, ir_shape);
        graph.value_mut(l_id).name = Some("logits".into());
        let p_id = graph.create_value(
            DataType::Float32,
            onnx_runtime_ir::static_shape([PARAMS_LEN]),
        );
        graph.value_mut(p_id).name = Some("params".into());
        let r_id = graph.create_value(DataType::Int32, onnx_runtime_ir::static_shape([RESULT_LEN]));
        graph.value_mut(r_id).name = Some("result".into());
        graph.add_input(l_id);
        graph.add_input(p_id);
        graph.add_output(r_id);
        let mut node = Node::new(
            NodeId(0),
            sample_logits::OP,
            vec![Some(l_id), Some(p_id)],
            vec![r_id],
        );
        node.domain = RUNTIME_DOMAIN.into();
        node.version = Some(1);
        graph.insert_node(node);

        let session = InferenceSession::builder()
            .model_graph(graph, Arc::new(onnx_runtime_loader::WeightStore::default()))
            .device(DevicePreference::Cpu)
            .option("optimization", "basic")
            .execution_provider(ep)
            .runtime_policy(crate::native_decode_device::session_runtime_policy())
            .build()
            .context("build device SampleLogits session")?;
        if let Some(report) = session.execution_provider_fallback_report() {
            bail!("SampleLogits fell back to CPU: {report}");
        }
        Ok(session)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_admitted_accepts_greedy_and_bounded_topk_and_defers_unbounded_topk() {
        assert!(DeviceLogitsSampler::params_admitted(None));
        let mut p = DeviceSampleParams {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            greedy: false,
            rng_value: 0.5,
            temperature_last: true,
        };
        assert!(DeviceLogitsSampler::params_admitted(Some(&p)));
        p.top_k = 64;
        assert!(DeviceLogitsSampler::params_admitted(Some(&p)));
        p.temperature_last = false;
        assert!(!DeviceLogitsSampler::params_admitted(Some(&p)));
        p.temperature = 1.0;
        assert!(DeviceLogitsSampler::params_admitted(Some(&p)));
        p.temperature = 0.8;
        p.temperature_last = true;
        p.top_k = 65;
        assert!(!DeviceLogitsSampler::params_admitted(Some(&p)));
        p.top_k = 0;
        assert!(!DeviceLogitsSampler::params_admitted(Some(&p)));
        p.greedy = true;
        assert!(DeviceLogitsSampler::params_admitted(Some(&p)));
    }
}
