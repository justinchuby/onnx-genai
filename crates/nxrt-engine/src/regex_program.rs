//! Coarse size checks for already compiled model regex programs.
//! The tokenizer/template Arc owns programs; requests do not import or bill
//! immutable backing again, and ordinary metadata has no separate credits.
use anyhow::Context;
use tokenizers::decoders::DecoderWrapper;
#[derive(Debug, thiserror::Error)]
#[error(
    "compiled regex program needs approximately {requested} bytes, above its {limit}-byte limit; increase max_decoder_program_bytes or reduce this pattern's complexity"
)]
pub(crate) struct ProgramPolicyExceeded {
    pub(crate) requested: u64,
    pub(crate) limit: u64,
}
pub(crate) fn visit(
    decoder: &DecoderWrapper,
    callback: &mut impl FnMut(&tokenizers::normalizers::replace::Replace) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    match decoder {
        DecoderWrapper::Sequence(sequence) => {
            for decoder in sequence.get_decoders() {
                visit(decoder, callback)?;
            }
        }
        DecoderWrapper::Replace(replace) => callback(replace)?,
        _ => {}
    }
    Ok(())
}
pub(crate) fn check(program: &fancy_regex::Regex, limit: usize) -> anyhow::Result<()> {
    let requested = program
        .immutable_profile()
        .context("inspect compiled regex size")?
        .requested_bytes();
    let limit = u64::try_from(limit)?;
    anyhow::ensure!(
        requested <= limit,
        ProgramPolicyExceeded { requested, limit }
    );
    Ok(())
}
pub(crate) fn check_decoder(decoder: &DecoderWrapper, limit: usize) -> anyhow::Result<()> {
    visit(decoder, &mut |replace| {
        check(replace.compiled_regex().as_ref(), limit)
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compiled_program_size_guard_rejects_then_accepts_same_language() -> anyhow::Result<()> {
        let regex = fancy_regex::Regex::new_reusable(r"(a+)\1")?;
        let bytes = usize::try_from(regex.immutable_profile()?.requested_bytes())?;
        assert!(bytes > 0);
        let error = check(&regex, bytes - 1).unwrap_err();
        assert!(error.is::<ProgramPolicyExceeded>());
        assert!(crate::decoded_text_resource_limit(&error));
        check(&regex, bytes)?;
        assert!(regex.is_match("aaaa")?);
        Ok(())
    }
}
