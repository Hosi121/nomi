//! Skip a down-projection input only when its whole position tile is zero.
//! Keep the live channels in their original order for both dot products.
use super::{Error, FeatureValues, Linear, ModelIo, Vec};
use nomi::conv;

impl Linear {
    pub(super) fn add_active(
        &self,
        io: &impl ModelIo,
        source: &mut [f32],
        residual: &mut [f32],
    ) -> Result<bool, Error> {
        let positions = residual.len() / self.output;
        debug_assert_eq!(source.len(), self.input * positions);
        // A small saving in MACs cannot pay for gathering the weight rows.
        // Early dense blocks stop searching as soon as this is known.
        let limit = self.input * 3 / 4;
        let mut active = Vec::new();
        if active.try_reserve_exact(limit).is_err() {
            return self.add_to(source, residual, io.planes()).map(|()| false);
        }
        for (i, plane) in source.chunks_exact(positions).enumerate() {
            if plane.iter().any(|x| x.to_bits() << 1 != 0) {
                if active.len() == limit {
                    return self.add_to(source, residual, io.planes()).map(|()| false);
                }
                active.push(i);
            }
        }
        // A zero product may change the sign of a zero sum. Adding the
        // projection to a normal residual (or +0) erases that distinction.
        // Do not drop 0 * infinity, 0 * NaN or change NaN propagation.
        if !residual.iter().all(|x| x.is_normal() || x.to_bits() == 0)
            || !source.iter().all(|x| x.is_finite())
        {
            return self.add_to(source, residual, io.planes()).map(|()| false);
        }
        if active.is_empty() {
            for row in residual.chunks_exact_mut(self.output) {
                super::add(row, &self.biases);
            }
            return Ok(true);
        }
        // The full down matrix is 2.25 MiB. Gather only a few output
        // channels at a time alongside the original, read-only weights.
        const GROUP: usize = 48;
        let group = GROUP.min(self.output);
        let size = active.len() * group;
        if io.largest_external_block() < (size + group * positions) * 4 + (32 << 10) {
            return self.add_to(source, residual, io.planes()).map(|()| false);
        }
        let Ok(mut weights) = FeatureValues::zeros(size) else {
            return self.add_to(source, residual, io.planes()).map(|()| false);
        };
        let Ok(mut projected) = FeatureValues::zeros(group * positions) else {
            return self.add_to(source, residual, io.planes()).map(|()| false);
        };
        // Only modify the source once all optional allocations have succeeded.
        for (i, &c) in active.iter().enumerate() {
            if i != c {
                source.copy_within(c * positions..(c + 1) * positions, i * positions);
            }
        }
        let input = &source[..active.len() * positions];
        for (i, biases) in self.biases.chunks(GROUP).enumerate() {
            let first = i * GROUP;
            let coeffs = &mut weights[..biases.len() * active.len()];
            io.planes().for_each(
                coeffs,
                active.len(),
                active.len() * 3,
                &mut || {},
                &|row, out| {
                    let src = &self.weights[(first + row) * self.input..][..self.input];
                    for (v, &c) in out.iter_mut().zip(&active) {
                        *v = src[c];
                    }
                },
            );
            let y = &mut projected[..biases.len() * positions];
            for (plane, &bias) in y.chunks_exact_mut(positions).zip(biases) {
                plane.fill(bias);
            }
            conv::accumulate_pointwise(input, coeffs, y, positions, io.planes())
                .map_err(|_| Error::Shape)?;
            for (j, plane) in y.chunks_exact(positions).enumerate() {
                for (row, &delta) in residual.chunks_exact_mut(self.output).zip(plane) {
                    row[first + j] += delta;
                }
            }
        }
        Ok(active.len() < self.input / 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_io::Memory;
    use alloc::vec;

    #[test]
    fn compact_projection_preserves_reduction_order_and_zero_signs() {
        let io = Memory {
            files: core::array::from_fn(|_| Vec::new()),
        };
        let input = 43;
        let output = 51;
        let mut layer = Linear {
            input,
            output,
            weights: (0..input * output)
                .map(|i| ((i * 7 % 29) as f32 - 14.) * 0.017)
                .collect(),
            biases: (0..output).map(|i| (i as f32 - 18.) * 0.125).collect(),
        };
        layer.biases[0] = -0.;
        for n in [1, 4, 8, 24, 40, 48, 60, 96] {
            for alive in [0, 1, 13, 32, 33, 43] {
                let mut x = vec![-0.; n * input];
                for (c, plane) in x.chunks_exact_mut(n).enumerate() {
                    plane[c % n] = 0.;
                    if (19 * c) % input < alive {
                        for (i, v) in plane.iter_mut().enumerate() {
                            *v = ((i + c) % 37) as f32 * 0.0323 - 0.068;
                        }
                    }
                }
                let mut a = vec![0.; n * output];
                for (i, v) in a.iter_mut().enumerate().skip(1) {
                    *v = (i % 31) as f32 * 0.01;
                }
                let mut b = a.clone();
                layer.add_to(&x, &mut a, io.planes()).unwrap();
                layer.add_active(&io, &mut x, &mut b).unwrap();
                assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
        }
        let mut x = vec![0.; input];
        let mut a = vec![-0.; output];
        layer.weights.fill(1.);
        layer.add_active(&io, &mut x, &mut a).unwrap();
        assert_eq!(a[0].to_bits(), 0);
    }
}
