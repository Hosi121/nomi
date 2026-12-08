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

#[test]
fn greedy_verification_commits_only_the_matching_causal_prefix() {
    use nomi::llm::{Decoder, KvPrecision, VerifiedPrefix};
    let words = fixture(false);
    let model = Llama::load_v0(bytemuck::cast_slice(&words)).unwrap();
    let config = model.config();
    let greedy = |v: &[f32]| (1..v.len()).fold(0, |i, j| if v[j] > v[i] { j } else { i }) as u32;
    for precision in [KvPrecision::F32, KvPrecision::Bf16] {
        let mut arena = vec![0.; config.arena_elements_with_kv(8, precision).unwrap()];
        let mut reference = Decoder::with_kv(&model, 8, &mut arena, precision).unwrap();
        let prompt = [1, 3];
        let mut ids = vec![greedy(reference.prefill(&prompt).unwrap())];
        for i in 0..5 {
            ids.push(greedy(reference.step(ids[i]).unwrap()));
        }
        for rows in [1, 2, config.vocab] {
            for accepted in 0..=3 {
                let mut buf = vec![f32::NAN; config.workspace(8, precision, rows).unwrap()];
                let mut session =
                    Decoder::with_logit_rows(&model, 8, &mut buf, precision, rows).unwrap();
                let mut work = vec![f32::NAN; config.batch_elements(4).unwrap()];
                session
                    .visit_logits(&prompt, 2, &mut work, |_, _| Ok(()))
                    .unwrap();
                let mut proposal = ids[..4].to_vec();
                if accepted < 3 {
                    proposal[1 + accepted] = (proposal[1 + accepted] + 1) % config.vocab as u32;
                }
                let consumed = 1 + accepted;
                assert!(session.verify_greedy(&proposal, &mut []).is_err());
                assert_eq!(
                    session.verify_greedy(&[u32::MAX], &mut []),
                    Err(Error::InvalidShape)
                );
                assert_eq!(session.position(), prompt.len());
                assert_eq!(
                    session.verify_greedy(&proposal, &mut work).unwrap(),
                    VerifiedPrefix {
                        consumed,
                        next: ids[consumed]
                    }
                );
                assert_eq!(session.position(), prompt.len() + consumed);
                for pair in ids[consumed..].windows(2) {
                    assert_eq!(
                        session.verify_greedy(&pair[..1], &mut []).unwrap().next,
                        pair[1]
                    );
                }
                assert_eq!(
                    session.verify_greedy(&proposal, &mut work),
                    Err(Error::ContextFull)
                );
            }
        }
    }
}

#[test]
fn greedy_verification_keeps_the_first_id_on_ties_across_logit_tiles() {
    use nomi::llm::{Decoder, KvPrecision, VerifiedPrefix};
    let mut words = fixture(false);
    words[7..].fill(0);
    let model = Llama::load_v0(bytemuck::cast_slice(&words)).unwrap();
    let c = model.config();
    let mut buf = vec![0.; c.workspace(4, KvPrecision::F32, 2).unwrap()];
    let mut session = Decoder::with_logit_rows(&model, 4, &mut buf, KvPrecision::F32, 2).unwrap();
    let mut work = vec![0.; c.batch_elements(4).unwrap()];
    let prefix = session.verify_greedy(&[3, 0, 4, 1], &mut work).unwrap();
    assert_eq!(
        prefix,
        VerifiedPrefix {
            consumed: 2,
            next: 0
        }
    );
}

#[test]
fn visual_rows_replace_token_embeddings_across_tiles_and_preserve_retry() {
    use nomi::llm::Tensor;
    let raw = fixture(false);
    let m = Llama::load_v0(bytemuck::cast_slice(&raw)).unwrap();
    let config = m.config();
    let embedding = m.tensor(Tensor::Embedding).unwrap();
    let row = |id: usize| &embedding[id * config.dim..(id + 1) * config.dim];
    let mut a = vec![0.; config.arena_elements(7).unwrap()];
    let mut b = a.clone();
    let mut session = m.session(7, &mut a).unwrap();
    let mut baseline = m.session(7, &mut b).unwrap();
    session.step(2).unwrap();
    baseline.step(2).unwrap();
    let mut work = vec![0.; config.batch_elements(2).unwrap()];
    let tokens = [1, 0, 0, 2];
    assert_eq!(
        session.visit_logits_with_embeddings(
            &tokens,
            2,
            &mut work,
            |pos| (pos == 3).then_some(&[0.0][..]),
            |_, _| Ok(())
        ),
        Err(Error::Length)
    );
    assert_eq!(session.position(), 1);
    let mut out = Vec::new();
    session
        .visit_logits_with_embeddings(
            &tokens,
            2,
            &mut work,
            |pos| match pos {
                2 => Some(row(4)),
                3 => Some(row(3)),
                _ => None,
            },
            |_, part| {
                out.extend_from_slice(part);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(out, baseline.prefill(&[1, 4, 3, 2]).unwrap());
    assert_eq!(session.step(3).unwrap(), baseline.step(3).unwrap());
}
