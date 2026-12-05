use nomi::{
    Error,
    llm::{Config, Decoder, Llama, Tensor},
    stream::{Header, Layout, Precision, ReadAt, StreamWeights, layer_tensors},
};
use std::cell::Cell;

struct Source<'a> {
    raw: &'a [u8],
    max: usize,
    countdown: &'a Cell<Option<usize>>,
}
impl ReadAt for Source<'_> {
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
        if let Some(n) = self.countdown.get() {
            self.countdown.set(n.checked_sub(1));
            if n == 0 {
                return Err(Error::ReadFailed);
            }
        }
        assert!(dst.len() <= self.max || (offset == 0 && dst.len() == 64));
        let offset = offset as usize;
        dst.copy_from_slice(
            self.raw
                .get(offset..offset + dst.len())
                .ok_or(Error::ReadFailed)?,
        );
        Ok(())
    }
}

#[test]
fn nonaligned_reads_match_mapped_decoder_and_io_failure_can_be_retried() {
    for precision in [Precision::F32, Precision::Bf16] {
        let c = Config {
            dim: 4,
            hidden: 6,
            layers: 1,
            heads: 2,
            kv_heads: 1,
            vocab: 5,
            max_context: 8,
        };
        let h = Header {
            config: c,
            precision,
            tied: false,
            split_rope: false,
            theta: 10000.,
            epsilon: 1e-5,
        };
        let layout = Layout::new(h).unwrap();
        let mut raw = h.encode().unwrap().to_vec();
        raw.resize(layout.size() as usize, 0);
        let mut v0 = vec![4u32, 6, 1, 2, 1, (-5i32) as u32, 8];
        let mut order = vec![Tensor::Embedding];
        order.extend(layer_tensors(0));
        // llama2.c puts down before up.
        order.swap(8, 9);
        order.extend([Tensor::FinalNorm, Tensor::Classifier]);
        for (j, t) in order.into_iter().enumerate() {
            if t == Tensor::Classifier {
                v0.extend([0; 16]);
            }
            let r = layout.region(t).unwrap();
            for i in 0..r.rows * r.cols {
                let v = (((i * 13 + j * 7) % 19) as f32 - 8.) / 16.;
                v0.push(v.to_bits());
                if precision == Precision::F32 {
                    let k = r.offset as usize + i * 4;
                    raw[k..k + 4].copy_from_slice(&v.to_le_bytes());
                } else {
                    let k = r.offset as usize + i * 2;
                    raw[k..k + 2].copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
                }
            }
        }
        let count = Cell::new(None);
        let source = Source {
            raw: &raw,
            max: 13,
            countdown: &count,
        };
        let mut buffer = [0; 13];
        let w = StreamWeights::open(source, raw.len() as u64, &mut buffer).unwrap();
        let model = Llama::load_v0(bytemuck::cast_slice(&v0)).unwrap();
        let mut arena = vec![f32::NAN; c.arena_elements(4).unwrap()];
        let mut other = arena.clone();
        let mut a = Decoder::new(w, 4, &mut arena).unwrap();
        let mut b = model.session(4, &mut other).unwrap();
        assert_eq!(a.step(1).unwrap(), b.step(1).unwrap());
        count.set(Some(45));
        assert_eq!(a.prefill(&[3, 2]), Err(Error::ReadFailed));
        assert_eq!(a.position(), 1);
        assert_eq!(a.prefill(&[3, 2]).unwrap(), b.prefill(&[3, 2]).unwrap());
        assert_eq!(a.step(0).unwrap(), b.step(0).unwrap());
    }
}
