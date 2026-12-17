//! Operator defaults for the existing token-protocol reasoning sampler.
use std::{fmt, str::FromStr};

/// A bounded server token budget. `-1` is unrestricted, `0` closes immediately.
/// The private representation prevents invalid negative values and overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReasoningBudgetTokens(i32);
impl Default for ReasoningBudgetTokens {
    fn default() -> Self {
        Self(-1)
    }
}
impl ReasoningBudgetTokens {
    pub fn new(tokens: i64) -> Result<Self, String> {
        if !(-1..=i64::from(i32::MAX)).contains(&tokens) {
            return Err(format!(
                "reasoning budget must be -1 (unrestricted), 0 (immediate close), or 1..={}; received {tokens}",
                i32::MAX
            ));
        }
        Ok(Self(tokens as i32))
    }
    pub fn tokens(self) -> i32 {
        self.0
    }
}
impl fmt::Display for ReasoningBudgetTokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl FromStr for ReasoningBudgetTokens {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let tokens = value.parse::<i64>().map_err(|_| format!("reasoning budget {value:?} must be an integer from -1 through {}; use -1 for unrestricted", i32::MAX))?;
        Self::new(tokens)
    }
}

/// Server-wide defaults. Chat inherits the message and treats -1 as default;
/// raw/legacy requests preserve explicit -1 and do not inject this message.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReasoningDefaults {
    pub budget: ReasoningBudgetTokens,
    pub message: String,
}
