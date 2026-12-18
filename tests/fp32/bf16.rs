//! Exercise the real streamed classifier, including partial and misaligned tiles.
use super::{Aligned, check};
use nomi::{
    Error,
    conv::{PlaneExecutor, SerialPlanes},
    llm::{Config, Weights},
    stream::{Header, Layout, Precision, ReadAt, StreamWeights},
};

struct File<'a>(&'a [u8], usize);

impl ReadAt for File<'_> {
    fn projection_executor(&self) -> Option<&dyn PlaneExecutor> {
        Some(&SerialPlanes)
    }

    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
        // Fail the second classifier read once, after a completed tile.
        self.1 += 1;
        if self.1 == 3 {
            return Err(Error::ReadFailed);
        }
        self.0.read_at(offset, dst)
    }
}

#[inline(never)]
pub(super) fn run() -> usize {
    const MAX: usize = 32;
    const ROWS: usize = 9;
    let mut file = [0; 64 + 2 * MAX * (ROWS + 1)];
    let mut buf = Aligned([0; 2 * MAX * 5 + 32]);
    let inputs: Aligned<[f32; MAX + 3]> =
        Aligned(core::array::from_fn(|i| ((31 * i % 43) as f32 - 21.) / 7.));
    let mut cases = 0;
    for dim in [8, 16, 22, 24, 32] {
        let header = Header {
            config: Config {
                dim,
                hidden: 32,
                layers: 1,
                heads: 1,
                kv_heads: 1,
                vocab: ROWS + 1,
                max_context: 8,
            },
            precision: Precision::Bf16,
            tied: true,
            qkv_bias: false,
            split_rope: false,
            theta: 10000.,
            epsilon: 1e-5,
        };
        let len = Layout::new(header).unwrap().size();
        file[..64].copy_from_slice(&header.encode().unwrap());
        for (i, w) in file[64..].chunks_exact_mut(2).enumerate() {
            let f = ((i * 47 % 127) as f32 - 63.) / 23.;
            w.copy_from_slice(&f.to_le_bytes()[2..]);
        }
        for x_offset in 0..4 {
            let x = &inputs.0[x_offset..][..dim];
            let mut expected = [0.; ROWS];
            for (i, y) in expected.iter_mut().enumerate() {
                let first = 64 + 2 * dim * (i + 1);
                for (&v, w) in x.iter().zip(file[first..].chunks_exact(2)) {
                    *y += f32::from_le_bytes([0, 0, w[0], w[1]]) * v;
                }
            }
            for (start, rows, extra) in [(0, 4, 0), (4, 5, 0), (1, 3, 0), (1, 5, 15)] {
                let scratch = &mut buf.0[start..][..rows * 2 * dim + extra];
                let mut model = StreamWeights::open(File(&file, 0), len, scratch).unwrap();
                let mut got = [f32::NAN; ROWS];
                assert_eq!(
                    model.classifier_rows(x, 1, &mut got),
                    Err(Error::ReadFailed)
                );
                got.fill(f32::NAN);
                model.classifier_rows(x, 1, &mut got).unwrap();
                for (i, (&a, b)) in expected.iter().zip(got).enumerate() {
                    check(c"bf16", cases, i, a, b);
                }
                cases += 1;
            }
        }
    }
    cases
}
