//! Concrete MatMul shape and rank-promotion rules shared by execution providers.

/// ONNX Runtime FusedMatMul relocates the first batch axis into the
/// trailing matrix pair before applying the matrix transpose.
pub fn fused_operand_axes(rank: usize, transpose: bool, transpose_batch: bool) -> Vec<usize> {
    let mut axes: Vec<_> = (0..rank).collect();
    if rank >= 2 {
        if transpose_batch {
            axes[..rank - 1].rotate_left(1);
        }
        if transpose {
            axes.swap(rank - 2, rank - 1);
        }
    }
    axes
}

pub struct Geometry<'a> {
    pub left_batch: &'a [usize],
    pub right_batch: &'a [usize],
    pub batch: Vec<usize>,
    pub rows: usize,
    pub inner: usize,
    pub columns: usize,
    left_vector: bool,
    right_vector: bool,
}

impl<'a> Geometry<'a> {
    pub fn new(left: &'a [usize], right: &'a [usize]) -> Result<Self, String> {
        let (left_batch, rows, left_inner) = match left {
            [inner] => (&[][..], 1, *inner),
            [batch @ .., rows, inner] => (batch, *rows, *inner),
            [] => return Err("MatMul: left input must have rank at least one".into()),
        };
        let (right_batch, right_inner, columns) = match right {
            [inner] => (&[][..], *inner, 1),
            [batch @ .., inner, columns] => (batch, *inner, *columns),
            [] => return Err("MatMul: right input must have rank at least one".into()),
        };
        if left_inner != right_inner {
            return Err(format!(
                "MatMul: incompatible inner dimensions {left_inner} and {right_inner}"
            ));
        }
        let batch = crate::broadcast_shapes(left_batch, right_batch)
            .map_err(|error| format!("MatMul batch dimensions: {error}"))?;
        Ok(Self {
            left_batch,
            right_batch,
            batch,
            rows,
            inner: left_inner,
            columns,
            left_vector: left.len() == 1,
            right_vector: right.len() == 1,
        })
    }

    pub fn output_shape(&self) -> Vec<usize> {
        let mut shape = self.batch.clone();
        if !self.left_vector {
            shape.push(self.rows);
        }
        if !self.right_vector {
            shape.push(self.columns);
        }
        shape
    }
}

#[cfg(test)]
mod tests {
    use super::Geometry;

    #[test]
    fn batched_vector_promotion_and_invalid_inner_extent() {
        assert_eq!(
            Geometry::new(&[4], &[2, 4, 5]).unwrap().output_shape(),
            [2, 5]
        );
        assert_eq!(
            Geometry::new(&[2, 3, 4], &[4]).unwrap().output_shape(),
            [2, 3]
        );
        assert!(Geometry::new(&[4], &[2, 3, 5]).is_err());
    }
}
