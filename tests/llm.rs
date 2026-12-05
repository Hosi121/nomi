use nomi::{Error, llm::Llama};

fn fixture(shared: bool) -> Vec<u32> {
    // D=4, FF=6, one layer, two Q heads sharing one KV head, 5 vocab rows.
    let mut words = vec![4, 6, 1, 2, 1, if shared { 5 } else { (-5i32) as u32 }, 8];
    let n = 20 + 4 + 16 + 8 + 8 + 16 + 4 + 24 + 24 + 24 + 4 + 16 + if shared { 0 } else { 20 };
    for i in 0..n {
        words.push((((i * 17 % 37) as f32 - 12.) / 19.).to_bits());
    }
    words
}
#[test]
fn prefill_matches_steps_and_validates_before_mutating_kv() {
    for shared in [true, false] {
        let words = fixture(shared);
        let model = Llama::load_v0(bytemuck::cast_slice(&words)).unwrap();
        let elems = model.config().arena_elements(4).unwrap();
        let mut a = vec![f32::NAN; elems];
        let mut b = a.clone();
        let mut s = model.session(4, &mut a).unwrap();
        let mut reference = model.session(4, &mut b).unwrap();
        let ids = [1, 4, 2];
        for id in &ids[..2] {
            reference.step(*id).unwrap();
        }
        assert_eq!(s.prefill(&ids).unwrap(), reference.step(2).unwrap());
        assert_eq!(s.prefill(&[1, 2]), Err(Error::ContextFull));
        assert_eq!(s.step(5), Err(Error::InvalidShape));
        assert_eq!(s.position(), 3);
        assert_eq!(s.step(3).unwrap(), reference.step(3).unwrap());
        s.reset();
        reference.reset();
        assert_eq!(s.step(0).unwrap(), reference.step(0).unwrap());
        assert!(model.session(4, &mut b[..elems - 1]).is_err());
    }
}
#[test]
fn truncated_checkpoint_fails_before_allocating() {
    let w = fixture(true);
    assert!(Llama::load_v0(bytemuck::cast_slice(&w[..w.len() - 1])).is_err());
    assert!(Llama::load_v0(&[]).is_err());
}

#[test]
fn bf16_cache_halves_storage_and_keeps_causal_batch_boundaries() {
    use nomi::llm::{Decoder, KvPrecision};
    let words = fixture(true);
    let m = Llama::load_v0(bytemuck::cast_slice(&words)).unwrap();
    let c = m.config();
    let required = c.arena_elements_with_kv(8, KvPrecision::Bf16).unwrap();
    assert_eq!(
        c.arena_elements(8).unwrap() - required,
        c.kv_elements(8).unwrap() / 2
    );
    let mut a = vec![f32::NAN; required];
    let mut b = a.clone();
    assert!(Decoder::with_kv(&m, 8, &mut a[..required - 1], KvPrecision::Bf16).is_err());
    let mut s = Decoder::with_kv(&m, 8, &mut a, KvPrecision::Bf16).unwrap();
    let mut t = Decoder::with_kv(&m, 8, &mut b, KvPrecision::Bf16).unwrap();
    let mut work = vec![f32::NAN; c.batch_elements(3).unwrap()];
    let ids = [4, 2, 1, 0, 3, 3, 4];
    assert_eq!(
        s.prefill_batched(&ids, 3, &mut work).unwrap(),
        t.prefill(&ids).unwrap()
    );
    assert_eq!(s.step(1).unwrap(), t.step(1).unwrap());
}

#[test]
fn partial_vocabulary_keeps_every_logit_and_retries_callback_failures() {
    use nomi::llm::{Decoder, KvPrecision};
    let raw = fixture(false);
    let m = Llama::load_v0(bytemuck::cast_slice(&raw)).unwrap();
    for rows in [1, 2, 5] {
        let c = m.config();
        let mut a = vec![0.; c.workspace(4, KvPrecision::F32, rows).unwrap()];
        let mut b = vec![0.; c.arena_elements(4).unwrap()];
        let mut s = Decoder::with_logit_rows(&m, 4, &mut a, KvPrecision::F32, rows).unwrap();
        let mut full = Decoder::new(&m, 4, &mut b).unwrap();
        let ids = [2, 4, 0];
        let mut scratch = vec![0.; c.batch_elements(3).unwrap()];
        assert_eq!(
            s.visit_logits(&ids, 3, &mut scratch, |_, _| Err(Error::ReadFailed)),
            Err(Error::ReadFailed)
        );
        assert_eq!(s.position(), 0);
        if rows < c.vocab {
            assert!(s.prefill(&ids).is_err());
            assert_eq!(s.position(), 0);
        }
        let mut v = vec![];
        s.visit_logits(&ids, 3, &mut scratch, |first, chunk| {
            assert_eq!(first, v.len());
            v.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
        assert_eq!(v, full.prefill(&ids).unwrap());
        v.clear();
        s.visit_logits(&[3], 1, &mut [], |_, chunk| {
            v.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
        assert_eq!(v, full.step(3).unwrap());
    }
}
