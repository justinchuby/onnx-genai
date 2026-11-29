from pathlib import Path
root=Path('/tmp/nxrt-control-flow-weight-sharing')
p=root/'crates/onnx-runtime-ep-cpu/src/kernels/routed_moe/banks.rs';s=p.read_text();start=s.index('        let width = self.block_width();');end=s.index('        Ok(())\n',start)+len('        Ok(())\n')
s=s[:start]+'''        // Resolve once per projection, before decoding any blocks. The small
        // specialization contains only the original scalar block/row loop.
        if occurrences.len() < 4 {
            packed_dot_many::<false>(self, row, rows, occurrences, sums, scratch)
        } else {
            packed_dot_many::<true>(self, row, rows, occurrences, sums, scratch)
        }
'''+s[end:]
s+='''

#[inline]
fn packed_dot_many<const GROUP_FOUR: bool>(
    bank: &packed_bank::Bank<'_>, row: usize, rows: &TileRows<'_, '_>,
    occurrences: &[usize], sums: &mut [f32], scratch: &mut [f32; 256],
) -> Result<()> {
    let width = bank.block_width();
    for block in 0..rows.width() / width {
        let weights = bank.decode_block(row, block, scratch);
        let offset = block * width;
        macro_rules! scalar {
            ($indices:expr, $outputs:expr) => {
                for (&index, sum) in ($indices).iter().zip(($outputs).iter_mut()) {
                    for (&a, &weight) in rows.get(index)?[offset..offset + width].iter().zip(weights) {
                        *sum += a * weight;
                    }
                }
            };
        }
        if GROUP_FOUR {
            let mut local = 0;
            while local + 4 <= occurrences.len() {
                let input = [
                    &rows.get(occurrences[local])?[offset..offset + width],
                    &rows.get(occurrences[local + 1])?[offset..offset + width],
                    &rows.get(occurrences[local + 2])?[offset..offset + width],
                    &rows.get(occurrences[local + 3])?[offset..offset + width],
                ];
                let initial = std::array::from_fn(|lane| sums[local + lane]);
                let result = crate::kernels::ordered_dot::four_rows(weights, input, initial);
                sums[local..local + 4].copy_from_slice(&result);
                local += 4;
            }
            scalar!(&occurrences[local..], &mut sums[local..]);
        } else {
            scalar!(occurrences, sums);
        }
    }
    Ok(())
}
''';p.write_text(s)
p=root/'crates/onnx-runtime-ep-cpu/src/kernels/grouped_matmul/packed.rs';s=p.read_text();start=s.index('            } else {\n                let width = bank.block_width();');end=s.index('            start = end;',start)
s=s[:start]+'''            } else if occurrences.len() < 4 {
                Self::compute_repeated::<false>(l, bank, rows, expert, occurrences, output, values)?;
            } else {
                Self::compute_repeated::<true>(l, bank, rows, expert, occurrences, output, values)?;
            }
'''+s[end:]
needle='impl Packed {\n    fn compute_groups(';assert s.count(needle)==1
helper='''impl Packed {
    #[inline]
    fn compute_repeated<const GROUP_FOUR: bool>(
        l: GroupLayout, bank: &crate::kernels::packed_bank::Bank<'_>,
        rows: &TileRows<'_, '_>, expert: usize, occurrences: &[usize],
        output: &mut [f32], values: &mut [f32; 256],
    ) -> Result<()> {
        let width = bank.block_width();
        for column in 0..l.n {
            for block in 0..l.k / width {
                let weights = bank.decode_block(expert * l.n + column, block, values);
                let offset = block * width;
                macro_rules! scalar {
                    ($indices:expr) => {
                        for &occurrence in $indices {
                            let activation = rows.get(occurrence / l.selections)?;
                            let out = &mut output[occurrence * l.n + column];
                            let mut sum = *out;
                            for (&a, &weight) in activation[offset..offset + width].iter().zip(weights) {
                                sum += a * weight;
                            }
                            *out = sum;
                        }
                    };
                }
                if GROUP_FOUR {
                    let mut local = 0;
                    while local + 4 <= occurrences.len() {
                        let ids = &occurrences[local..local + 4];
                        let input = [
                            &rows.get(ids[0] / l.selections)?[offset..offset + width],
                            &rows.get(ids[1] / l.selections)?[offset..offset + width],
                            &rows.get(ids[2] / l.selections)?[offset..offset + width],
                            &rows.get(ids[3] / l.selections)?[offset..offset + width],
                        ];
                        let initial = std::array::from_fn(|lane| output[ids[lane] * l.n + column]);
                        let result = crate::kernels::ordered_dot::four_rows(weights, input, initial);
                        for (&id, value) in ids.iter().zip(result) { output[id * l.n + column] = value; }
                        local += 4;
                    }
                    scalar!(&occurrences[local..]);
                } else {
                    scalar!(occurrences);
                }
            }
        }
        Ok(())
    }
    fn compute_groups('''
s=s.replace(needle,helper);p.write_text(s)
print('Coarse static specialization implemented; Dot trait and affine implementation unchanged')
