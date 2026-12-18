//! Standard ONNX shape-only dimension transforms.

use crate::{checked_numel, try_resolve_axis};

/// Resolve a concrete Reshape target. Zero copies the input extent at the
/// same position unless `allow_zero` is set. Exactly one `-1` may infer an
/// integral dimension from a nonzero product of the remaining extents.
pub fn reshape(input: &[usize], target: &[i64], allow_zero: bool) -> Result<Vec<usize>, String> {
    let elements = checked_numel(input).ok_or_else(|| {
        format!("input shape {input:?} overflows the element count; reduce its dimensions")
    })?;
    let mut inferred = None;
    let mut output = Vec::with_capacity(target.len());
    for (axis, &extent) in target.iter().enumerate() {
        let dimension = match extent {
            -1 if inferred.is_none() => {
                inferred = Some(axis);
                1
            }
            -1 => return Err("at most one target dimension may be -1; supply other extents".into()),
            0 if !allow_zero => *input.get(axis).ok_or_else(|| {
                format!(
                    "target 0 at axis {axis} has no corresponding input dimension; supply its extent explicitly"
                )
            })?,
            _ => usize::try_from(extent).map_err(|_| {
                format!("target dimension {extent} at axis {axis} is not addressable; supply a nonnegative extent")
            })?,
        };
        output.push(dimension);
    }
    let known = checked_numel(&output).ok_or_else(|| {
        format!("target shape {target:?} overflows the element count; reduce its dimensions")
    })?;
    if let Some(axis) = inferred {
        if known == 0 || !elements.is_multiple_of(known) {
            return Err(format!(
                "cannot infer target axis {axis}: {elements} input elements cannot be divided exactly by the known target product {known}; supply compatible dimensions"
            ));
        }
        output[axis] = elements / known;
    } else if elements != known {
        return Err(format!(
            "target shape {target:?} has {known} elements but input {input:?} has {elements}; supply compatible dimensions"
        ));
    }
    Ok(output)
}

/// Insert singleton dimensions in output coordinates, preserving the order
/// and representation of all input dimensions (concrete or symbolic).
pub fn unsqueeze<T: Clone>(input: &[T], axes: &[i64], one: T) -> Result<Vec<T>, String> {
    let rank = input.len().checked_add(axes.len()).ok_or_else(|| {
        format!(
            "input rank {} plus {} inserted axes overflows; supply fewer axes",
            input.len(),
            axes.len()
        )
    })?;
    let mut inserted = vec![false; rank];
    for &axis in axes {
        let normalized = try_resolve_axis(axis, rank).ok_or_else(|| {
            format!(
                "axis {axis} is out of range for output rank {rank}; supply a valid output axis"
            )
        })?;
        if std::mem::replace(&mut inserted[normalized], true) {
            return Err(format!(
                "axis {normalized} is specified more than once (raw axis {axis}); supply distinct output axes"
            ));
        }
    }
    let mut input = input.iter().cloned();
    Ok(inserted
        .into_iter()
        .map(|insert| {
            if insert {
                one.clone()
            } else {
                input.next().expect("one unmarked slot per input axis")
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reshape_requires_a_unique_exact_inferred_extent() {
        assert_eq!(reshape(&[2, 6], &[0, -1, 2], false).unwrap(), [2, 3, 2]);
        assert_eq!(reshape(&[0, 3], &[-1, 3], false).unwrap(), [0, 3]);
        assert_eq!(reshape(&[usize::MAX, 2, 0], &[0], true).unwrap(), [0]);
        assert!(reshape(&[3], &[-1, 2], false).is_err());
        assert!(reshape(&[0, 3], &[0, -1], true).is_err());
        assert!(reshape(&[1], &[-1, -1], false).is_err());
    }

    #[test]
    fn unsqueeze_normalizes_against_output_rank_before_detecting_duplicates() {
        assert_eq!(unsqueeze(&[2, 3], &[3, -4], 1).unwrap(), [1, 2, 3, 1]);
        let error = unsqueeze(&[2, 3], &[1, -3], 1).unwrap_err();
        assert!(
            error.contains("axis 1 is specified more than once"),
            "{error}"
        );
        assert!(error.contains("raw axis -3"), "{error}");
    }
}
