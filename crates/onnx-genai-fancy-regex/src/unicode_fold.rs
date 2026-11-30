//! Allocation-free scalar equivalence from the exact pinned regex-syntax table.
//! This is Unicode simple folding, not lowercase or multi-scalar full folding.
use crate::{budget, Result};
#[allow(clippy::redundant_static_lifetimes)]
#[path = "unicode_case_folding_simple.rs"]
mod table;

pub(crate) fn canonical(character: char) -> Result<char> {
    let mut lo = 0usize;
    let mut hi = table::CASE_FOLDING_SIMPLE.len();
    while lo < hi {
        budget::work(1)?;
        let mid = lo + (hi - lo) / 2;
        match table::CASE_FOLDING_SIMPLE[mid].0.cmp(&character) {
            core::cmp::Ordering::Less => lo = mid + 1,
            core::cmp::Ordering::Greater => hi = mid,
            core::cmp::Ordering::Equal => {
                let mut result = character;
                for &equivalent in table::CASE_FOLDING_SIMPLE[mid].1 {
                    budget::work(1)?;
                    result = result.min(equivalent);
                }
                return Ok(result);
            }
        }
    }
    Ok(character)
}
