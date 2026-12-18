use nomi::{Error, llm::Llama};

#[test]
fn projection_buffers_fit_the_larger_live_pair_and_preserve_gqa_rows() {
    use nomi::llm::Config;

    let mut config = Config {
        dim: 576,
        hidden: 1536,
        layers: 30,
        heads: 9,
        kv_heads: 3,
        vocab: 49280,
        max_context: 8192,
    };
    assert_eq!(config.batch_elements(84), Ok(360_192));
    // A single GQA query can still use both extra rows up to the full
    // hidden width. For longer prefixes the same one-row fallback applies.
    assert_eq!(config.batch_elements(1), Ok(5440));
    config.kv_heads = config.heads;
    assert_eq!(config.batch_elements(1), Ok(4288));
    config.hidden = 32;
    assert_eq!(config.batch_elements(1), Ok(4 * 576 + 64));
    config.hidden = usize::MAX;
    assert_eq!(config.batch_elements(1), Err(Error::SizeOverflow));
}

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

#[test]
fn shared_kv_matches_explicit_head_copies_across_causal_tiles() {
    use nomi::llm::{Decoder, KvPrecision};

    // Two distinct KV heads. Make the same model with each K/V matrix
    // repeated once per query head, so scalar steps need no sharing.
    fn checkpoint(head: usize, group: usize, copies: usize) -> Vec<u32> {
        let (hidden, vocab, context) = (4, 7, 17);
        let dim = 2 * group * head;
        let mut words = vec![
            dim as u32,
            hidden as u32,
            1,
            (2 * group) as u32,
            (2 * copies) as u32,
            vocab as u32,
            context as u32,
        ];
        let mut i = 0;
        let mut emit = |size, copies| {
            let start = words.len();
            for _ in 0..size {
                i += 1;
                words.push((((i * 17 % 127) as f32 - 63.) / 137.).to_bits());
            }
            for _ in 1..copies {
                words.extend_from_within(start..start + size);
            }
        };
        emit((vocab + 1 + dim) * dim, 1); // embedding, norm and Q
        for _ in 0..4 {
            emit(head * dim, copies); // two K heads, followed by two V heads
        }
        emit((dim + 2 + 3 * hidden) * dim + context * head, 1);
        words
    }

    let ids = [1, 2, 6, 0, 3, 4, 2, 5, 1, 0, 6, 4, 3, 5, 0, 2, 4];
    for (head, group) in [
        (2, 2),
        (6, 3),
        (12, 2),
        (12, 3),
        (12, 4),
        (12, 6),
        (8, 2),
        (16, 3),
        (24, 4),
        (64, 3),
    ] {
        let raw = checkpoint(head, group, 1);
        let copies = checkpoint(head, group, group);
        let model = Llama::load_v0(bytemuck::cast_slice(&raw)).unwrap();
        let expanded = Llama::load_v0(bytemuck::cast_slice(&copies)).unwrap();
        for precision in [KvPrecision::F32, KvPrecision::Bf16] {
            let arena = |m: &Llama<'_>| {
                vec![
                    f32::NAN;
                    m.config()
                        .arena_elements_with_kv(ids.len(), precision)
                        .unwrap()
                ]
            };
            let mut a = arena(&model);
            let mut b = arena(&expanded);
            let mut session = Decoder::with_kv(&model, ids.len(), &mut a, precision).unwrap();
            let mut reference = Decoder::with_kv(&expanded, ids.len(), &mut b, precision).unwrap();
            for batch in [1, 2, 3, 5] {
                session.reset();
                reference.reset();
                let mut scratch = vec![f32::NAN; model.config().batch_elements(batch).unwrap()];
                for tile in ids.chunks(batch) {
                    let want = reference.prefill(tile).unwrap();
                    let got = session.prefill_batched(tile, batch, &mut scratch).unwrap();
                    assert!(want.iter().all(|x| x.is_finite()));
                    assert_eq!(
                        bytemuck::cast_slice::<_, u32>(got),
                        bytemuck::cast_slice::<_, u32>(want)
                    );
                }
            }
        }
    }
}
