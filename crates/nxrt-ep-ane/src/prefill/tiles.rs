//! Choose the least padded mix of compiled procedures at the minimum launch count.
use super::TILE_GROUP;

const PREFILL_PROCEDURES: usize = 4;

// Keep the largest procedure first: its IOSurfaces back all narrower views.
// Rounding the quarter stride up can leave a spare procedure. Use it to
// bisect the highest full interval, where a tail would otherwise run a
// large tile. Retain all coarse widths and the four-procedure prefill cap.
pub(super) fn procedure_widths(tile: usize, decode: bool) -> impl Iterator<Item = usize> + Clone {
    let stride = tile
        .div_ceil(PREFILL_PROCEDURES)
        .next_multiple_of(TILE_GROUP);
    let split = tile.div_ceil(stride) < PREFILL_PROCEDURES && stride > TILE_GROUP;
    let upper = tile / stride * stride;
    (0..tile)
        .step_by(stride)
        .rev()
        .flat_map(move |base| {
            let end = (base + stride).min(tile);
            let extra =
                (split && end == upper).then(|| base + (stride / 2).next_multiple_of(TILE_GROUP));
            std::iter::once(end).chain(extra)
        })
        .chain((decode && tile > 1).then_some(1))
}

const SLOTS: usize = PREFILL_PROCEDURES + 1; // optional single-row decode
type Counts = [usize; SLOTS];

// Starting with full tiles, replacing one with width w spends tile - w
// rows of slack. Enumerate counts, never permutations or individual calls.
// Slack is less than a tile. All but the widest two procedures are at
// most 3/4 of a tile, even for an unaligned cap just above a stride.
fn visit(
    widths: &[usize],
    calls: usize,
    slack: usize,
    mut counts: Counts,
    fixed: bool,
    emit: &mut impl FnMut(Counts, usize),
) {
    if widths.len() == 1 {
        counts[0] = calls;
        emit(counts, slack);
        return;
    }
    let i = widths.len() - 1;
    let cost = widths[0] - widths[i];
    let max = calls.min(slack / cost);
    // At a fixed cap, always take as many of the last substitution
    // as fit. Its cost can be as small as one row.
    let min = if fixed && i == 1 { max } else { 0 };
    for n in min..=max {
        counts[i] = n;
        visit(
            &widths[..i],
            calls - n,
            slack - n * cost,
            counts,
            fixed,
            emit,
        );
    }
}

fn options(
    rows: usize,
    tile: usize,
    decode: bool,
    fixed: bool,
    mut emit: impl FnMut(Counts, usize),
) {
    let mut widths = [0; SLOTS];
    let mut len = 0;
    for width in procedure_widths(tile, decode) {
        widths[len] = width;
        len += 1;
    }
    let calls = rows.div_ceil(tile);
    visit(
        &widths[..len],
        calls,
        calls * tile - rows,
        [0; SLOTS],
        fixed,
        &mut emit,
    );
}

pub(super) fn schedule(rows: usize, tile: usize, decode: bool) -> (Counts, usize) {
    let mut best = ([0; SLOTS], usize::MAX);
    options(rows, tile, decode, true, |counts, padding| {
        if padding < best.1 || (padding == best.1 && counts > best.0) {
            best = (counts, padding);
        }
    });
    best
}

pub(super) fn executed_rows(rows: usize, tile: usize, decode: bool) -> usize {
    rows + schedule(rows, tile, decode).1
}

/// Caps in this interval require the same launch count. Each descending
/// procedure slot grows monotonically. A mix that cannot cover the prompt
/// at the largest cap cannot cover it anywhere in the interval. For each
/// feasible mix only its first covering cap can improve the result.
pub(super) fn best_width(groups: usize, first: usize, last: usize) -> usize {
    if first == last {
        return first;
    }
    let mut best = (usize::MAX, first);
    covering_caps(groups, first, last, |total, cap| {
        best = best.min((total, cap))
    });
    best.1
}

fn covering_caps(groups: usize, first: usize, last: usize, mut emit: impl FnMut(usize, usize)) {
    options(
        groups * TILE_GROUP,
        last * TILE_GROUP,
        false,
        false,
        |counts, _| {
            let covered = |width: usize| {
                procedure_widths(width * TILE_GROUP, false)
                    .zip(counts)
                    .map(|(w, n)| w / TILE_GROUP * n)
                    .sum::<usize>()
            };
            let (mut lo, mut hi) = (first, last);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if covered(mid) < groups {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            emit(covered(lo), lo);
        },
    );
}

// Within one launch count, executed rows can only drop when another
// procedure mix starts covering the request. Keep these breakpoints even
// if a later cap is better for this request alone. A peer may prefer them.
pub(super) fn workload_caps(
    rows: usize,
    limit: usize,
    caps: &mut std::collections::BTreeSet<usize>,
) {
    if rows <= limit {
        caps.insert(rows);
    }
    let groups = rows.div_ceil(TILE_GROUP);
    let mut last = limit / TILE_GROUP;
    while last > 0 {
        let launches = groups.div_ceil(last);
        let first = groups.div_ceil(launches);
        covering_caps(groups, first, last, |_, cap| {
            caps.insert(cap * TILE_GROUP);
        });
        last = first - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workload_includes_every_aligned_drop_in_launch_count_or_work() {
        use std::collections::BTreeSet;
        let limit = 2048;
        for rows in (2..8192).step_by(7) {
            let mut caps = BTreeSet::new();
            workload_caps(rows, limit, &mut caps);
            let mut previous = (usize::MAX, usize::MAX);
            for tile in (TILE_GROUP..=limit).step_by(TILE_GROUP) {
                let cost = (rows.div_ceil(tile), executed_rows(rows, tile, false));
                if cost.0 < previous.0 || cost.1 < previous.1 {
                    assert!(caps.contains(&tile), "rows={rows} tile={tile}");
                }
                previous = cost;
            }
        }
    }

    #[test]
    fn one_row_substitutions_do_not_require_a_plan_per_launch() {
        // The two widest procedures differ by one. Even an enormous prompt
        // can be covered with no padding using the existing procedure bank.
        let tile = 385;
        let calls = 1_000_000;
        let rows = tile * calls - 100;
        let (counts, padding) = schedule(rows, tile, false);
        assert_eq!(padding, 0);
        assert_eq!(counts, [calls - 100, 100, 0, 0, 0]);
    }

    #[test]
    fn schedule_matches_reachable_totals_across_all_launches() {
        use std::collections::BTreeSet;
        for tile in [
            1, 17, 32, 33, 65, 84, 96, 127, 128, 129, 160, 192, 224, 256, 257, 288, 320, 384, 385,
            416, 480, 1024,
        ] {
            for decode in [false, true] {
                let widths: Vec<_> = procedure_widths(tile, decode).collect();
                let mut totals = BTreeSet::from([0]);
                for calls in 1..=8 {
                    totals = totals
                        .iter()
                        .flat_map(|&t| widths.iter().map(move |w| t + w))
                        .collect();
                    for rows in (calls - 1) * tile + 1..=calls * tile {
                        let (counts, padding) = schedule(rows, tile, decode);
                        let total: usize = widths.iter().zip(counts).map(|(w, n)| w * n).sum();
                        assert_eq!(counts.iter().sum::<usize>(), calls);
                        assert_eq!(total, rows + padding);
                        assert_eq!(
                            Some(&total),
                            totals.range(rows..).next(),
                            "rows={rows}, tile={tile}, decode={decode}"
                        );
                    }
                }
            }
        }
    }
}
