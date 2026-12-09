//! Shape rebinding for retained expert programs, never workspace reuse.
//! The existing live source validators remain the geometry authority.

fn same_except(
    previous: &[Vec<usize>],
    next: &[Vec<usize>],
    varying: &[(usize, &[usize])],
) -> Result<(), &'static str> {
    if previous.len() != next.len() {
        return Err("input slot count changed; compile a specialization for the new signature");
    }
    for (slot, (a, b)) in previous.iter().zip(next).enumerate() {
        if a.len() != b.len() {
            return Err("input rank changed; compile a rank-compatible specialization");
        }
        for (axis, (a, b)) in a.iter().zip(b).enumerate() {
            if a != b
                && !varying
                    .iter()
                    .any(|(input, axes)| *input == slot && axes.contains(&axis))
            {
                return Err(
                    "fixed non-token input dimension changed; compile a specialization preserving the new bank, hidden width or expert geometry",
                );
            }
        }
    }
    Ok(())
}

pub(super) fn projection(previous: &[Vec<usize>], next: &[Vec<usize>]) -> Result<(), &'static str> {
    if !(3..=5).contains(&previous.len()) {
        return Err(
            "grouped projection requires three to five original input slots; compile a valid projection signature",
        );
    }
    if previous[0].len() != 2 || previous[2].len() != 2 {
        return Err(
            "grouped activation and routes require rank two; compile a supported grouped projection rank",
        );
    }
    same_except(previous, next, &[(0, &[0]), (2, &[0, 1])])
}

pub(super) fn selected_routed(
    previous: &[Vec<usize>],
    next: &[Vec<usize>],
) -> Result<(), &'static str> {
    if previous.len() != 8 {
        return Err(
            "selected routed source requires eight original input slots; compile the complete source signature",
        );
    }
    let leading: &[usize] = match previous[0].len() {
        2 => &[0],
        3 => &[0, 1],
        _ => {
            return Err(
                "selected activation requires rank two or three; compile a supported activation rank",
            );
        }
    };
    if previous[1].len() != 2 {
        return Err("selected router requires rank two; compile a matching router geometry");
    }
    // All activation token axes may vary. Live Geometry checks their product
    // against router rows before preparing or executing a body.
    same_except(previous, next, &[(0, leading), (1, &[0])])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_rebinds_rows_and_selection_axes_but_not_source_bank_layout() {
        let previous = vec![vec![2, 32], vec![3, 8, 32], vec![2, 2], vec![3, 8]];
        for (rows, selections) in [(0, 0), (1, 3), (17, 1)] {
            let mut next = previous.clone();
            next[0][0] = rows;
            next[2] = vec![rows, selections];
            assert!(projection(&previous, &next).is_ok());
            for (slot, axis) in [(0, 1), (1, 0), (1, 1), (1, 2), (3, 0), (3, 1)] {
                let mut invalid = next.clone();
                invalid[slot][axis] += 1;
                assert!(projection(&previous, &invalid).is_err());
            }
            let mut wrong_rank = next.clone();
            wrong_rank[2].push(1);
            assert!(projection(&previous, &wrong_rank).is_err());
            let mut absent_bias = next.clone();
            absent_bias[3].clear();
            assert!(projection(&previous, &absent_bias).is_err());
            assert!(projection(&previous, &next[..3]).is_err());
        }
    }

    #[test]
    fn selected_rebinds_all_token_axes_and_keeps_hidden_and_constant_slots() {
        for activation in [vec![2, 32], vec![1, 2, 32]] {
            let previous = vec![
                activation,
                vec![2, 3],
                vec![3, 64, 16],
                vec![3, 64, 2],
                vec![],
                vec![3, 32, 16],
                vec![3, 32, 2],
                vec![],
            ];
            for outer in [0, 3, 19] {
                let mut next = previous.clone();
                next[0][0] = outer;
                next[1][0] = outer * if next[0].len() == 3 { next[0][1] } else { 1 };
                assert!(selected_routed(&previous, &next).is_ok());
                for slot in 1..8 {
                    let mut invalid = next.clone();
                    if slot == 1 {
                        invalid[slot][1] += 1;
                    } else if invalid[slot].is_empty() {
                        invalid[slot].push(1);
                    } else {
                        invalid[slot][0] += 1;
                    }
                    assert!(selected_routed(&previous, &invalid).is_err());
                }
                let mut hidden = next.clone();
                *hidden[0].last_mut().unwrap() += 1;
                assert!(selected_routed(&previous, &hidden).is_err());
                if next[0].len() == 3 {
                    let mut inner_tokens = next.clone();
                    inner_tokens[0][1] += 1;
                    inner_tokens[1][0] = inner_tokens[0][0] * inner_tokens[0][1];
                    assert!(selected_routed(&previous, &inner_tokens).is_ok());
                }
                let mut rank = next.clone();
                rank[0].push(1);
                assert!(selected_routed(&previous, &rank).is_err());
            }
        }
        for (before, after) in [([1, 2, 32], [1, 5, 32]), ([2, 3, 32], [3, 2, 32])] {
            let mut previous = vec![
                before.to_vec(),
                vec![before[0] * before[1], 3],
                vec![3, 64, 16],
                vec![3, 64, 2],
                vec![],
                vec![3, 32, 16],
                vec![3, 32, 2],
                vec![],
            ];
            let mut next = previous.clone();
            next[0] = after.to_vec();
            next[1][0] = after[0] * after[1];
            assert!(selected_routed(&previous, &next).is_ok());
            // Direction does not matter: the same retained body can revisit
            // the earlier factorization without capturing either token shape.
            assert!(selected_routed(&next, &previous).is_ok());
            previous[0][2] += 1;
            assert!(selected_routed(&previous, &next).is_err());
        }
        assert!(selected_routed(&[], &[]).is_err());
        assert!(projection(&[], &[]).is_err());
    }
}
