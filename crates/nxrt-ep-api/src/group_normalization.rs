//! Shared claim-time guard for native GroupNormalization implementations.

use nxrt_ir::Node;

pub fn unsupported_stash(node: &Node, opset: u64) -> Option<String> {
    if opset < 21 {
        return None;
    }
    let stash = match node.attr("stash_type") {
        None => 1,
        Some(attribute) => match attribute.as_int() {
            Some(value) => value,
            None => {
                return Some(
                    "GroupNormalization stash_type must be an integer; use FLOAT stash_type=1"
                        .into(),
                );
            }
        },
    };
    (stash != 1).then(|| format!(
        "GroupNormalization stash_type={stash} is unsupported by this EP (only FLOAT stash_type=1 is implemented); retain the source opset or choose an EP that supports the requested accumulation precision"
    ))
}
