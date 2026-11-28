//! Admitted stored processor history; per-step contexts only borrow these owners.
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorContext, TokenId,
};
use anyhow::Context as _;

macro_rules! buffer {
    ($name:ident,$element:ty) => {
        struct $name { data:Option<ProcessorArray<$element>>,length:usize,limit:usize }
        impl $name {
            fn new(limit:usize)->Self {Self{data:None,length:0,limit}}
            fn slice(&self)->&[$element] {self.data.as_ref().map_or(&[],|data|&data.as_slice()[..self.length])}
            fn prepare(&self,scope:&ProcessorAllocationScope,additional:usize)->anyhow::Result<Option<ProcessorArray<$element>>> {
                let needed=self.length.checked_add(additional).context("processor history length overflow; shorten generation")?;
                anyhow::ensure!(needed<=self.limit,"processor history needs {needed} elements, exceeding its {}-element retained limit; shorten generation or increase the explicit history limit",self.limit);
                let capacity=self.data.as_ref().map_or(0,ProcessorArray::len);
                if needed>capacity {
                    let next=needed.max(if capacity==0 {32.min(self.limit)} else {capacity.saturating_mul(2).min(self.limit)});
                    // Old and new owners coexist; publish capacity only after admission/copy.
                    let mut replacement=scope.allocate(next,ProcessorAllocationRole::History)?;
                    replacement.as_mut_slice()[..self.length].copy_from_slice(self.slice());
                    return Ok(Some(replacement));
                }
                Ok(None)
            }
            fn append(&mut self,scope:&ProcessorAllocationScope,values:&[$element])->anyhow::Result<()> {
                let replacement=self.prepare(scope,values.len())?;
                let needed=self.length+values.len();
                if let Some(mut replacement)=replacement {replacement.as_mut_slice()[self.length..needed].copy_from_slice(values);self.data=Some(replacement);self.length=needed;return Ok(());}
                if !values.is_empty() {
                    self.data.as_mut().context("nonempty processor history lost its admitted backing; report this invariant failure")?.as_mut_slice()[self.length..needed].copy_from_slice(values);
                }
                self.length=needed;
                Ok(())
            }
        }
    }
}
buffer!(Tokens, TokenId);
buffer!(Text, u8);

pub(crate) struct PreparedHistoryTokens {
    identity: std::sync::Arc<()>,
    replacement: Option<ProcessorArray<TokenId>>,
    length: usize,
    capacity: usize,
    additional: usize,
}
pub(crate) struct ProcessorHistory {
    identity: std::sync::Arc<()>,
    tokens: Tokens,
    text: Text,
    scope: ProcessorAllocationScope,
}
impl ProcessorHistory {
    pub(crate) fn new(
        scope: ProcessorAllocationScope,
        max_tokens: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            identity: std::sync::Arc::new(()),
            tokens: Tokens::new(max_tokens),
            text: Text::new(max_bytes),
            scope,
        }
    }
    pub(crate) fn tokens(&self) -> &[TokenId] {
        self.tokens.slice()
    }
    pub(crate) fn text(&self) -> &str {
        // SAFETY: the private visible text prefix is written only by append_text,
        // which accepts valid &str and appends at an existing UTF-8 boundary.
        // Capacity padding is never exposed, and no mutable byte view escapes.
        unsafe { std::str::from_utf8_unchecked(self.text.slice()) }
    }
    /// Keep a possible replacement separately until every admission stage and
    /// the authored quantum succeeds. Dropping this proof leaves history and
    /// its original allocation untouched.
    pub(crate) fn prepare_tokens(
        &self,
        additional: usize,
    ) -> anyhow::Result<PreparedHistoryTokens> {
        Ok(PreparedHistoryTokens {
            identity: self.identity.clone(),
            replacement: self.tokens.prepare(&self.scope, additional)?,
            length: self.tokens.length,
            capacity: self.tokens.data.as_ref().map_or(0, ProcessorArray::len),
            additional,
        })
    }
    pub(crate) fn commit_tokens(
        &mut self,
        prepared: PreparedHistoryTokens,
        tokens: &[TokenId],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            std::sync::Arc::ptr_eq(&prepared.identity, &self.identity)
                && prepared.length == self.tokens.length
                && prepared.capacity == self.tokens.data.as_ref().map_or(0, ProcessorArray::len)
                && tokens.len() <= prepared.additional,
            "processor history preparation no longer matches its token prefix/capacity or admitted quantum; prepare a fresh token append before native execution"
        );
        let needed = self.tokens.length + tokens.len();
        if let Some(mut replacement) = prepared.replacement {
            replacement.as_mut_slice()[self.tokens.length..needed].copy_from_slice(tokens);
            self.tokens.data = Some(replacement);
        } else if !tokens.is_empty() {
            self.tokens
                .data
                .as_mut()
                .context(
                    "prepared processor history lost its backing; report this invariant failure",
                )?
                .as_mut_slice()[self.tokens.length..needed]
                .copy_from_slice(tokens);
        }
        self.tokens.length = needed;
        Ok(())
    }
    pub(crate) fn append_tokens(&mut self, tokens: &[TokenId]) -> anyhow::Result<()> {
        self.tokens.append(&self.scope, tokens)
    }
    pub(crate) fn append_text(&mut self, text: &str) -> anyhow::Result<()> {
        self.text.append(&self.scope, text.as_bytes())
    }
    pub(crate) fn view<'a>(
        &'a self,
        prompt_tokens: &'a [TokenId],
        step: usize,
    ) -> ProcessorContext<'a> {
        ProcessorContext {
            prompt_tokens,
            generated_tokens: self.tokens(),
            generated_text: self.text(),
            step,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn history_growth_refusal_preserves_numeric_utf8_and_retries_with_real_owned_headroom()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(128);
        let mut history = ProcessorHistory::new(scope.clone(), 2, 64);
        history.append_tokens(&[7])?;
        history.append_text(&"é".repeat(16))?;
        let text = history.text().to_owned();
        let pointer = history.text().as_ptr();
        let pressure = scope.allocate::<u8>(32, ProcessorAllocationRole::Scratch)?;
        assert!(history.append_text("!").is_err());
        assert_eq!(history.text(), text);
        assert_eq!(history.text().as_ptr(), pointer);
        assert_eq!(history.tokens(), [7]);
        assert!(history.append_tokens(&[8, 9]).is_err());
        assert_eq!(history.tokens(), [7]);
        drop(pressure);
        history.append_text("!")?;
        history.append_tokens(&[8])?;
        let view = history.view(&[11, 12], 2);
        assert_eq!(view.generated_tokens, [7, 8]);
        assert_eq!(view.prompt_tokens, [11, 12]);
        assert_eq!(view.generated_text, format!("{text}!"));
        drop(history);
        let full = scope.allocate::<u8>(128, ProcessorAllocationRole::History)?;
        assert_eq!(
            full.len(),
            128,
            "all prior history allocations must have released their funding"
        );
        Ok(())
    }
}
