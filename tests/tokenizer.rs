use nomi::{
    Error,
    stream::ReadAt,
    tokenizer::{LETTER, MAGIC, SPACE, StoredVocab, Tokenizer},
};

struct Media<'a>(&'a [u8]);
impl ReadAt for Media<'_> {
    fn read_at(&mut self, offset: u64, dest: &mut [u8]) -> Result<(), Error> {
        let i = usize::try_from(offset).map_err(|_| Error::Length)?;
        dest.copy_from_slice(
            self.0
                .get(i..)
                .and_then(|b| b.get(..dest.len()))
                .ok_or(Error::Length)?,
        );
        Ok(())
    }
}

fn example() -> Vec<u8> {
    let mut b = MAGIC.to_vec();
    for n in [5u32, 1, 4, 1, 10, 3] {
        b.extend(n.to_le_bytes());
    }
    for byte in 0..=255u8 {
        let id = match byte {
            b'a' => 0,
            b'b' => 1,
            b' ' => 4,
            _ => u16::MAX,
        };
        b.extend(id.to_le_bytes());
    }
    for n in [3u16, 0] {
        b.extend(n.to_le_bytes());
    }
    for n in [0u32, 1, 2, 4, 9, 10] {
        b.extend(n.to_le_bytes());
    }
    for n in [0u16, 1, 2, 0] {
        b.extend(n.to_le_bytes());
    }
    for n in [32 | (SPACE << 21), 33, 97 | (LETTER << 21), 123] {
        b.extend(n.to_le_bytes());
    }
    b.extend(b"abab<EOS> ");
    b
}

#[test]
fn mapped_and_stored_vocab_agree_and_preserve_specials() {
    let bytes = example();
    let tok = Tokenizer::load(&bytes).unwrap();
    let mut r = Media(&bytes);
    let v = StoredVocab::open(&mut r, bytes.len() as u64).unwrap();
    assert_eq!(v.eos(), tok.eos());
    let mut out = [0; 16];
    let mut work = [0; 16];
    let n = tok.encode("ab  ab<EOS>a", &mut out, &mut work).unwrap();
    assert_eq!(&out[..n], &[2, 4, 4, 2, 3, 0]);
    assert_eq!(tok.encode("", &mut [], &mut []).unwrap(), 0);
    for id in 0..tok.vocab() as u32 {
        let mut buf = [0; 10];
        let n = v.read_piece(&mut r, id, &mut buf).unwrap();
        assert_eq!(&buf[..n], tok.piece(id).unwrap());
        let mut streamed = Vec::new();
        v.visit_piece(&mut r, id, &mut [0; 1], |chunk| {
            streamed.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
        assert_eq!(streamed, &buf[..n]);
    }
    assert_eq!(
        v.visit_piece(&mut r, 0, &mut [], |_| Ok(())),
        Err(Error::ScratchTooSmall { required: 1 })
    );
    let mut calls = 0;
    assert_eq!(
        v.visit_piece(&mut r, 3, &mut [0; 1], |_| {
            calls += 1;
            Err(Error::ReadFailed)
        }),
        Err(Error::ReadFailed)
    );
    assert_eq!(calls, 1);
    assert_eq!(
        v.read_piece(&mut r, 3, &mut [0; 2]),
        Err(Error::ScratchTooSmall { required: 5 })
    );
    assert_eq!(
        tok.encode("ab", &mut out, &mut []),
        Err(Error::ScratchTooSmall { required: 2 })
    );
}

#[test]
fn invalid_sections_are_rejected_before_access() {
    let mut bytes = example();
    let n = bytes.len() as u64;
    assert!(StoredVocab::open(&mut Media(&bytes), n - 1).is_err());
    bytes[548..552].copy_from_slice(&1000u32.to_le_bytes());
    assert!(Tokenizer::load(&bytes).is_err());
    let mut r = Media(&bytes);
    let v = StoredVocab::open(&mut r, n).unwrap();
    assert!(v.read_piece(&mut r, 0, &mut [0; 8]).is_err());
}

#[test]
fn qwen_normalization_and_sparse_output_ids_are_reusable_on_streamed_media() {
    use nomi::tokenizer::{Encoder, qwen};
    let mut raw = qwen::MAGIC.to_vec();
    // Every byte is its own base token. ID 256 denotes the literal end marker.
    for n in [257u32, 260, 0, 1, 0, 2, 1, 2, 1, 259, 256, 0, 0, 0] {
        raw.extend(n.to_le_bytes());
    }
    for off in (0..=256u32).chain([259]) {
        raw.extend(off.to_le_bytes());
    }
    for b in 0..256u32 {
        raw.extend(b.to_le_bytes());
    }
    for word in [
        (0x0300u32 << 8) | 230,
        (0x0315 << 8) | 232,
        0x00c0,
        2 << 24,
        0x41,
        0x300,
        0x41,
        0x300,
        0xc0,
    ] {
        raw.extend(word.to_le_bytes());
    }
    raw.extend(0..=255);
    raw.extend(b"<e>");
    let enc = Encoder::load(&raw).unwrap();
    let input = "A\u{315}\u{300}<e>\u{1100}\u{1161}\u{11a8}";
    let (capacity, words) = enc.capacity(input).unwrap();
    let mut out = vec![0u32; capacity];
    let n = enc.encode(input, &mut out, &mut vec![0; words]).unwrap();
    let mut expected = "À\u{315}"
        .as_bytes()
        .iter()
        .map(|&v| u32::from(v))
        .collect::<Vec<_>>();
    expected.push(256);
    expected.extend("각".as_bytes().iter().map(|&v| u32::from(v)));
    assert_eq!(&out[..n], expected);
    let mut file = Media(&raw);
    let stored = StoredVocab::open(&mut file, raw.len() as u64).unwrap();
    assert_eq!(stored.eos(), enc.eos());
    stored
        .visit_piece(&mut file, 259, &mut [], |_| panic!("padded ID wrote bytes"))
        .unwrap();
    for id in [0, 192, 256, 259] {
        let mut buf = [0; 8];
        let n = stored.read_piece(&mut file, id, &mut buf).unwrap();
        assert_eq!(&buf[..n], enc.piece(id).unwrap());
    }
    assert!(enc.piece(260).is_err());
}
