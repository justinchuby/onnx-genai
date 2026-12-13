//! CPU claim-time lowering of explicit storage/temporary-precision boundaries.

use onnx_runtime_ir::Graph;
use onnx_runtime_ir::graph_rewrite::{OptimizationPass, OptimizerError, PassContext, Result};
use onnx_runtime_ir::pattern::MatchSession;
use onnx_runtime_ir::storage_attention::{KvComputePrecision, Recognition, recognize};

const COMPUTE_ENV: &str = "ONNX_GENAI_ATTENTION_KV_COMPUTE_DTYPE";

pub struct StorageAttentionFusion {
    precision: std::result::Result<KvComputePrecision, String>,
}

impl StorageAttentionFusion {
    pub fn new() -> Self {
        let precision = match std::env::var(COMPUTE_ENV) {
            Ok(value) => parse_precision(&value),
            Err(std::env::VarError::NotPresent) => Ok(KvComputePrecision::Storage),
            Err(std::env::VarError::NotUnicode(value)) => Err(format!(
                "{COMPUTE_ENV}={value:?} is not Unicode; set storage, float32, float16, or bfloat16"
            )),
        };
        Self { precision }
    }

    pub fn with_precision(precision: KvComputePrecision) -> Self {
        Self {
            precision: Ok(precision),
        }
    }
}

impl Default for StorageAttentionFusion {
    fn default() -> Self {
        Self::new()
    }
}

fn parse_precision(value: &str) -> std::result::Result<KvComputePrecision, String> {
    match value {
        "storage" => Ok(KvComputePrecision::Storage),
        "float32" => Ok(KvComputePrecision::Float32),
        "float16" => Ok(KvComputePrecision::Float16),
        "bfloat16" => Ok(KvComputePrecision::BFloat16),
        _ => Err(format!(
            "{COMPUTE_ENV}={value:?} is unsupported; set storage (default), float32, float16, or bfloat16. This CPU policy rounds temporary K/V operands, never queries or persistent histories"
        )),
    }
}

impl OptimizationPass for StorageAttentionFusion {
    fn name(&self) -> &str {
        "CpuStorageAttentionFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> Result<()> {
        let precision = *self
            .precision
            .as_ref()
            .map_err(|reason| OptimizerError::Fusion(format!("{}: {reason}", self.name())))?;
        let regions = {
            let session = MatchSession::new(graph).map_err(|error| {
                OptimizerError::Fusion(format!(
                    "{}: cannot prepare storage-boundary recognition: {error}",
                    self.name()
                ))
            })?;
            let mut regions = Vec::new();
            for (id, _) in graph.nodes.iter() {
                match recognize(graph, &session, id, precision).map_err(|error| {
                    OptimizerError::Fusion(format!(
                        "{}: storage-boundary recognition failed at node {id:?}: {error}",
                        self.name()
                    ))
                })? {
                    Recognition::Matched(region) => regions.push(region),
                    Recognition::NotAttention | Recognition::Declined(_) => {}
                }
            }
            regions
        };
        for region in regions {
            region.apply(graph).map_err(|error| {
                OptimizerError::Fusion(format!(
                    "{}: cannot apply checked storage boundary: {error}; rebuild recognition on the unchanged graph",
                    self.name()
                ))
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporary_precision_policy_rejects_unknown_values_instead_of_defaulting() {
        assert_eq!(
            parse_precision("storage").unwrap(),
            KvComputePrecision::Storage
        );
        assert_eq!(
            parse_precision("float16").unwrap(),
            KvComputePrecision::Float16
        );
        assert_eq!(
            parse_precision("bfloat16").unwrap(),
            KvComputePrecision::BFloat16
        );
        assert_eq!(
            parse_precision("float32").unwrap(),
            KvComputePrecision::Float32
        );
        let error = parse_precision("auto").unwrap_err();
        assert!(error.contains(COMPUTE_ENV) && error.contains("persistent histories"));
        let pass = StorageAttentionFusion {
            precision: Err(error),
        };
        assert!(
            pass.run(&mut Graph::new(), &PassContext::default())
                .unwrap_err()
                .to_string()
                .contains("auto")
        );
    }
}
