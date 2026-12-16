//! Complete matrix transposes embedded in a five-dimensional copy. Folding
//! axes removes singleton dimensions and treats shared leading axes as batches.

/// Copy complete rows or transpose a matrix of contiguous channel vectors.
/// Use the larger transpose axis for the hardware loop in either direction.
/// A backend may decline any strip. The generic copy can then overwrite
/// every destination from the disjoint input.
pub(super) fn blocks(
    input: &[i8],
    out: &mut [i8],
    [a, b, width]: [usize; 3],
    read: [usize; 2],
    write: [usize; 2],
    backend: &impl super::BlockKernel,
) -> bool {
    if a < 2 || b < 2 || width == 0 {
        return false;
    }
    if read[1] == width && write[1] == width {
        // Spatial padding keeps each row contiguous, even if the input and
        // output pitches differ. A vector loop must stop before the border.
        let Some(bytes) = b.checked_mul(width) else {
            return false;
        };
        let fits = |len, stride| bytes <= len && bytes <= stride && a - 1 <= (len - bytes) / stride;
        if !fits(input.len(), read[0]) || !fits(out.len(), write[0]) {
            return false;
        }
        for i in 0..a {
            let x = &input[i * read[0]..][..bytes];
            let y = &mut out[i * write[0]..][..bytes];
            if !bytes.is_multiple_of(16) || !backend.copy_rows(x, y, bytes / 16, 16, [16, 16]) {
                y.copy_from_slice(x);
            }
        }
        return true;
    }
    if !width.is_multiple_of(16) {
        return false;
    }
    let Some(bytes) = a.checked_mul(b).and_then(|n| n.checked_mul(width)) else {
        return false;
    };
    if bytes > input.len()
        || bytes > out.len()
        || read != [width, a * width]
        || write != [b * width, width]
    {
        return false;
    }
    let (strips, rows, step, stride) = if a < b { (a, b, 0, 1) } else { (b, a, 1, 0) };
    (0..strips).all(|i| {
        backend.copy_rows(
            &input[i * read[step]..bytes],
            &mut out[i * write[step]..bytes],
            rows,
            width,
            [read[stride], write[stride]],
        )
    })
}

pub(super) fn shape(
    dims: &[usize; 5],
    read: &[usize; 5],
    write: &[usize; 5],
) -> Option<[usize; 3]> {
    let mut axes = [(0usize, 0usize, 0usize); 5];
    let mut count = 0;
    for ((&dim, &r), &w) in dims.iter().zip(read).zip(write) {
        if dim == 0 {
            return None;
        }
        if dim == 1 {
            continue;
        }
        if count > 0 {
            let (prev, rs, ws) = &mut axes[count - 1];
            if Some(*rs) == dim.checked_mul(r) && Some(*ws) == dim.checked_mul(w) {
                *prev = prev.checked_mul(dim)?;
                *rs = r;
                *ws = w;
                continue;
            }
        }
        axes[count] = (dim, r, w);
        count += 1;
    }
    let (batch, matrix) = match &axes[..count] {
        [a, b] => (1, [*a, *b]),
        [(batch, rs, ws), a, b] if *rs == a.0.checked_mul(b.0)? && rs == ws => (*batch, [*a, *b]),
        _ => return None,
    };
    let [(rows, r1, w1), (cols, r2, w2)] = matrix;
    (r1 == 1 && w1 == cols && r2 == rows && w2 == 1).then_some([batch, rows, cols])
}

/// Four source words become four destination words. Each unsigned operation
/// moves entire bytes; signed values retain their bit patterns.
pub(super) fn copy(input: &[i8], output: &mut [i8], [batch, rows, cols]: [usize; 3]) -> bool {
    if !cfg!(target_endian = "little") || (rows | cols) & 3 != 0 {
        return false;
    }
    let (Ok(input), Ok(output)) = (
        bytemuck::try_cast_slice::<i8, u32>(input),
        bytemuck::try_cast_slice_mut::<i8, u32>(output),
    ) else {
        return false;
    };
    let words = rows / 4 * cols;
    if input.len() / words < batch || output.len() / words < batch {
        return false;
    }
    let src_stride = rows / 4;
    let dst_stride = cols / 4;
    for (src, dst) in input
        .chunks_exact(words)
        .zip(output.chunks_exact_mut(words))
        .take(batch)
    {
        for (y, four) in dst.chunks_exact_mut(cols).enumerate() {
            let mut dest = four.chunks_exact_mut(dst_stride);
            let [row0, row1, row2, row3] = core::array::from_fn(|_| dest.next().unwrap());
            for (x, block) in src.chunks_exact(rows).enumerate() {
                let [a, b, c, d] = core::array::from_fn(|i| block[i * src_stride + y]);
                let interleave = |a: u32, b: u32| {
                    const EVEN: u32 = 0x00ff00ff;
                    (
                        (a & EVEN) | ((b & EVEN) << 8),
                        ((a >> 8) & EVEN) | (b & !EVEN),
                    )
                };
                let (ac, bd) = interleave(a, b);
                let (eg, fh) = interleave(c, d);
                row0[x] = (ac & 0xffff) | (eg << 16);
                row1[x] = (bd & 0xffff) | (fh << 16);
                row2[x] = (ac >> 16) | (eg & 0xffff0000);
                row3[x] = (bd >> 16) | (fh & 0xffff0000);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pitched_copies_keep_borders_and_check_the_last_row_before_writing() {
        struct Vectors(core::cell::Cell<usize>);
        impl super::super::BlockKernel for Vectors {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                unreachable!()
            }
            fn copy_rows(
                &self,
                x: &[i8],
                y: &mut [i8],
                n: usize,
                width: usize,
                strides: [usize; 2],
            ) -> bool {
                assert_eq!((n * 16, width, strides), (x.len(), 16, [16, 16]));
                let count = self.0.get();
                self.0.set(count + 1);
                if count == 1 {
                    return false;
                }
                y.copy_from_slice(x);
                true
            }
        }
        let input = core::array::from_fn::<_, { 3 * 128 }, _>(|i| (i * 37) as i8);
        for width in [1, 3, 8, 16] {
            let backend = Vectors(core::cell::Cell::new(0));
            let mut out = [77; 3 * 144 + 2];
            let shape = [3, 8, width];
            let read = [128, width];
            let write = [144, width];
            let size = 8 * width;
            assert!(!blocks(
                &input[..256 + size - 1],
                &mut out,
                shape,
                read,
                write,
                &backend
            ));
            assert!(!blocks(
                &input,
                &mut out[..288 + size - 1],
                shape,
                read,
                write,
                &backend
            ));
            assert!(!blocks(
                &input,
                &mut out,
                [3, usize::MAX, width],
                read,
                write,
                &backend
            ));
            assert_eq!(out, [77; 3 * 144 + 2]);
            assert!(blocks(&input, &mut out[1..], shape, read, write, &backend));
            assert_eq!(backend.0.get(), if size % 16 == 0 { 3 } else { 0 });
            let mut expected = [77; 3 * 144 + 2];
            for i in 0..3 {
                expected[1 + i * 144..][..size].copy_from_slice(&input[i * 128..][..size]);
            }
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn channel_blocks_use_the_longer_axis_without_touching_padding() {
        struct Rows;
        impl super::super::BlockKernel for Rows {
            fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
                unreachable!()
            }
            fn copy_rows(
                &self,
                input: &[i8],
                out: &mut [i8],
                n: usize,
                width: usize,
                [read, write]: [usize; 2],
            ) -> bool {
                assert_eq!(n, 7);
                for i in 0..n {
                    out[i * write..][..width].copy_from_slice(&input[i * read..][..width]);
                }
                true
            }
        }
        let input = core::array::from_fn::<_, { 7 * 3 * 32 }, _>(|i| (37 * i) as i8);
        for (a, b) in [(3, 7), (7, 3)] {
            let mut out = [77; 7 * 3 * 32 + 2];
            let shape = [a, b, 32];
            let read = [32, a * 32];
            let write = [b * 32, 32];
            assert!(!blocks(&input[1..], &mut out, shape, read, write, &Rows));
            assert!(!blocks(&input, &mut out, shape, read, [1, 32], &Rows));
            assert!(!blocks(
                &input,
                &mut out,
                [a, usize::MAX, 32],
                read,
                write,
                &Rows
            ));
            assert!(blocks(&input, &mut out[1..], shape, read, write, &Rows));
            for i in 0..a {
                for j in 0..b {
                    assert_eq!(
                        &out[1 + (i * b + j) * 32..][..32],
                        &input[(j * a + i) * 32..][..32]
                    );
                }
            }
            assert_eq!([out[0], out[out.len() - 1]], [77, 77]);
        }
    }

    #[test]
    fn matrix_tiles_match_padded_batch_destinations_and_reject_nontransposes() {
        let dims = [2, 1, 3, 8, 12];
        assert_eq!(
            shape(&dims, &[288, 0, 96, 1, 8], &[288, 0, 96, 12, 1]),
            Some([6, 8, 12])
        );
        assert_eq!(
            shape(&dims, &[287, 0, 96, 1, 8], &[288, 0, 96, 12, 1]),
            None
        );
        assert_eq!(
            shape(&[1, 1, 8, 2, 6], &[0, 0, 1, 48, 8], &[0, 0, 12, 6, 1]),
            Some([1, 8, 12])
        );
        let storage = super::super::Aligned(core::array::from_fn::<_, { 6 * 8 * 12 }, _>(|i| {
            (i * 37) as i8
        }));
        let mut result = super::super::Aligned([0i8; 6 * 8 * 12 + 4]);
        assert!(copy(&storage.0, &mut result.0[4..], [6, 8, 12]));
        for b in 0..6 {
            for r in 0..8 {
                for c in 0..12 {
                    assert_eq!(
                        result.0[4 + b * 96 + r * 12 + c],
                        storage.0[b * 96 + c * 8 + r]
                    );
                }
            }
        }
        assert_eq!(&result.0[..4], &[0; 4]);
        assert!(!copy(&storage.0, &mut result.0, [1, 8, 11]));
    }
}
