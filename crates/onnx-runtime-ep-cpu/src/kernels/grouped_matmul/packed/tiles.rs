//! Optional bounded snapshot capacity, never a second resource admission.
use super::*;
const MAX_EXTRA_BYTES: usize = 256 * 1024;
pub(super) struct Plan {
    pub(super) rows: usize,
    pub(super) workspace: ValueIndexWorkspace<f32, 2>,
}
impl Plan {
    fn new(l: GroupLayout, rows: usize) -> Result<Self> {
        let values = rows
            .checked_mul(l.k)
            .ok_or_else(|| error("activation tile overflows; reduce row dimensions"))?;
        let order = rows
            .checked_mul(l.selections)
            .and_then(|n| l.routes.checked_add(n))
            .ok_or_else(|| error("routing tile overflows; reduce selection dimensions"))?;
        Ok(Self {
            rows,
            workspace: ValueIndexWorkspace::new(
                PACKED_OP,
                [("Y staging", l.lanes), ("activation tile", values)],
                ("routing indices and tile order", order),
            )?,
        })
    }
    pub(super) fn fit(
        l: GroupLayout,
        row_elements: usize,
        minimum: usize,
        available: usize,
    ) -> Result<Option<Self>> {
        if row_elements == 0 || l.selections == 0 || l.routes / l.selections < 2 {
            return Ok(None);
        }
        let available = available.min(minimum.saturating_add(MAX_EXTRA_BYTES));
        if available <= minimum {
            return Ok(None);
        }
        let mut low = 2;
        let mut high = l.routes / l.selections;
        let mut chosen = None;
        while low <= high {
            let mid = low + (high - low) / 2;
            if let Ok(plan) = Self::new(l, mid)
                && plan.workspace.requirement().capacity.minimum() as usize <= available
            {
                chosen = Some(plan);
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }
        Ok(chosen)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn optional_tiles_use_the_largest_layout_within_the_extra_byte_ceiling() {
        let layout = GroupLayout {
            k: 1024,
            n: 2,
            groups: 3,
            selections: 2,
            routes: 20000,
            lanes: 40000,
            transposed: true,
            bias: false,
        };
        let minimum = Packed::plan(layout, layout.k)
            .unwrap()
            .requirement()
            .capacity
            .minimum() as usize;
        let chosen = Plan::fit(layout, layout.k, minimum, usize::MAX)
            .unwrap()
            .unwrap();
        assert!((2..layout.routes / layout.selections).contains(&chosen.rows));
        let bytes = chosen.workspace.requirement().capacity.minimum() as usize;
        assert!(bytes > minimum && bytes - minimum <= MAX_EXTRA_BYTES);
        let next = Plan::new(layout, chosen.rows + 1)
            .unwrap()
            .workspace
            .requirement()
            .capacity
            .minimum() as usize;
        assert!(next - minimum > MAX_EXTRA_BYTES);
        assert!(
            Plan::fit(layout, layout.k, minimum, minimum)
                .unwrap()
                .is_none()
        );
    }
    #[test]
    fn wide_rows_keep_the_original_minimum_without_an_optional_tile() {
        let layout = GroupLayout {
            k: 100000,
            n: 2,
            groups: 3,
            selections: 2,
            routes: 4,
            lanes: 8,
            transposed: true,
            bias: false,
        };
        let minimum = Packed::plan(layout, layout.k)
            .unwrap()
            .requirement()
            .capacity
            .minimum() as usize;
        assert!(
            Plan::fit(layout, layout.k, minimum, usize::MAX)
                .unwrap()
                .is_none()
        );
    }
}
