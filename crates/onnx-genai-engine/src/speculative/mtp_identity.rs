//! Identity of the actual immutable projection bindings, fixed when portable
//! state is enabled at load. No package path is re-opened during file export.
use super::*;
use serde::Serialize;
use sha2::{Digest, Sha256};

struct HashWriter<'a>(&'a mut Sha256);
impl std::io::Write for HashWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
fn count(hash: &mut Sha256, n: usize) -> anyhow::Result<()> {
    hash.update(u64::try_from(n)?.to_le_bytes());
    Ok(())
}
fn dense_source(hash: &mut Sha256, matrix: &TargetInitializerMatrix) -> anyhow::Result<()> {
    hash.update(matrix.source.weight().dtype().to_onnx().to_le_bytes());
    count(hash, matrix.rows)?;
    count(hash, matrix.cols)?;
    crate::state_identity::part(
        hash,
        matrix.source.bytes().context(
            "hash original MTP initializer backing; retain its actual loaded source owner",
        )?,
    );
    Ok(())
}
fn embedding(hash: &mut Sha256, embedder: &MtpEmbedder) -> anyhow::Result<()> {
    match embedder {
        MtpEmbedder::Linear(value) => {
            crate::state_identity::part(hash, b"linear-f32-vocab-hidden");
            count(hash, value.vocab)?;
            count(hash, value.hidden)?;
            for value in value.weight.iter() {
                hash.update(value.to_bits().to_le_bytes());
            }
        }
        MtpEmbedder::TargetInitializer(value) => {
            crate::state_identity::part(hash, b"original-dense-vocab-hidden");
            dense_source(hash, &value.matrix)?;
        }
    }
    Ok(())
}
fn projection(hash: &mut Sha256, head: &MtpLmHead) -> anyhow::Result<()> {
    match head {
        MtpLmHead::Linear(value) => {
            crate::state_identity::part(hash, b"linear-f32-hidden-vocab");
            count(hash, value.hidden)?;
            count(hash, value.vocab)?;
            for value in value.weight.iter() {
                hash.update(value.to_bits().to_le_bytes());
            }
        }
        MtpLmHead::TargetInitializer(value) => {
            crate::state_identity::part(
                hash,
                match value.layout {
                    LmHeadInitializerLayout::HiddenVocab => b"original-dense-hidden-vocab",
                    LmHeadInitializerLayout::VocabHidden => b"original-dense-vocab-hidden",
                },
            );
            dense_source(hash, &value.matrix)?;
        }
        MtpLmHead::Quantized(value) => {
            // This private class has one constructor: its MatMulNBits recipe
            // derives K/N/bits/block_size entirely from these loaded immutable
            // initializer shapes plus hidden/vocab. Pin the recipe and every
            // actual projection initializer, including widened scale backing.
            crate::state_identity::part(hash, b"native-matmulnbits-projection-recipe.v1");
            count(hash, value.hidden)?;
            count(hash, value.vocab)?;
            let session=value.session.lock().map_err(|_|anyhow::anyhow!("MTP projection identity cannot borrow a poisoned original session; reload the model"))?;
            let graph = session.graph();
            let store = session.initializer_store();
            count(hash, graph.initializers().len())?;
            // The private projection has a small declared initializer set.
            // Lexical selection needs no new Vec or payload-sized serialization.
            let mut previous: Option<&str> = None;
            for _ in 0..graph.initializers().len() {
                let (name,weight)=graph.initializers().iter().filter_map(|(id,weight)|graph.value(*id).name.as_deref().map(|name|(name,weight)))
                    .filter(|(name,_)|previous.is_none_or(|previous|*name>previous)).min_by(|a,b|a.0.cmp(b.0))
                    .context("MTP projection initializer lacks a unique canonical name; preserve its actual loaded binding before enabling portable state")?;
                crate::state_identity::part(hash, name.as_bytes());
                hash.update(weight.dtype().to_onnx().to_le_bytes());
                count(hash, weight.dims().len())?;
                for &dimension in weight.dims() {
                    count(hash, dimension)?;
                }
                crate::state_identity::part(hash,store.bytes(weight).context("MTP projection initializer has no original loaded payload; portable state cannot bind an unresolved tensor")?);
                previous = Some(name);
            }
        }
    }
    Ok(())
}
#[derive(Serialize)]
struct Binding<'a> {
    embedding_input: &'a str,
    hidden_input: &'a str,
    hidden_output: &'a str,
    state_output: &'a Option<String>,
    target_hidden_output: &'a str,
    target_layout: &'static str,
    hc_mult: usize,
    hidden_size: usize,
    vocab_size: usize,
    grow_cache: bool,
    proposal: &'a onnx_genai_metadata::MtpProposalState,
    kernel_lifetime: onnx_genai_metadata::MtpKernelStateLifetime,
    cells: &'a [crate::config::ResolvedMtpCell],
}
fn scalar(hash: &mut Sha256, value: &onnx_genai_metadata::ScalarValue) {
    use onnx_genai_metadata::ScalarValue;
    match value {
        ScalarValue::Bool(value) => {
            crate::state_identity::part(hash, b"bool");
            hash.update([u8::from(*value)]);
        }
        ScalarValue::Integer(value) => {
            crate::state_identity::part(hash, b"integer");
            hash.update(value.to_le_bytes());
        }
        ScalarValue::Float(value) => {
            crate::state_identity::part(hash, b"float64-bits");
            hash.update(value.to_bits().to_le_bytes());
        }
        ScalarValue::String(value) => {
            crate::state_identity::part(hash, b"string");
            crate::state_identity::part(hash, value.as_bytes());
        }
    }
}
pub(crate) fn execution_identity(
    embedder: &MtpEmbedder,
    head: &MtpLmHead,
    config: &crate::config::ResolvedMtpConfig,
    graph_identity: [u8; 32],
) -> anyhow::Result<[u8; 32]> {
    let mut hash = Sha256::new();
    crate::state_identity::part(&mut hash, b"nxrt.native-mtp.execution-bindings.v1");
    crate::state_identity::part(&mut hash, &graph_identity);
    let binding = Binding {
        embedding_input: &config.mtp_embedding_input,
        hidden_input: &config.mtp_hidden_input,
        hidden_output: &config.mtp_hidden_output,
        state_output: &config.mtp_state_output,
        target_hidden_output: &config.public_config.target_hidden_output,
        target_layout: match config.target_hidden_layout {
            crate::config::MtpHiddenLayout::Bsh => "BSH",
            crate::config::MtpHiddenLayout::Bshc => "BSHC",
        },
        hc_mult: config.hc_mult,
        hidden_size: config.public_config.hidden_size,
        vocab_size: config.public_config.vocab_size,
        grow_cache: config.public_config.kv_mode == onnx_genai_ort::MtpDraftKvMode::GrowCache,
        proposal: &config.proposal_state,
        kernel_lifetime: config.kernel_state_lifetime,
        cells: &config.recurrent_cells,
    };
    // These typed structs contain ordered fields/sets and scalar/element
    // literals, not arbitrary unordered JSON objects. Stream them directly.
    serde_json::to_writer(HashWriter(&mut hash), &binding)
        .context("hash complete loaded MTP state/port/initialization contract")?;
    // Preserve floating bit identity too; JSON's non-finite representation must
    // never collapse distinct original literal sources onto the same binding.
    for cell in &config.recurrent_cells {
        use onnx_genai_metadata::LiteralValue;
        match &cell.initializer.default {
            None => crate::state_identity::part(&mut hash, b"no-default"),
            Some(LiteralValue::Scalar(value)) => {
                crate::state_identity::part(&mut hash, b"scalar");
                scalar(&mut hash, value);
            }
            Some(LiteralValue::Elements(values)) => {
                crate::state_identity::part(&mut hash, b"elements");
                count(&mut hash, values.len())?;
                for value in values {
                    scalar(&mut hash, value);
                }
            }
        }
    }
    embedding(&mut hash, embedder)?;
    projection(&mut hash, head)?;
    Ok(hash.finalize().into())
}
