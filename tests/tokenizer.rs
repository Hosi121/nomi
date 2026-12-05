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
    let mut out = [0; 16];
    let mut work = [0; 16];
    let n = tok.encode("ab  ab<EOS>a", &mut out, &mut work).unwrap();
    assert_eq!(&out[..n], &[2, 4, 4, 2, 3, 0]);
    assert_eq!(tok.encode("", &mut [], &mut []).unwrap(), 0);
    for id in 0..tok.vocab() as u32 {
        let mut buf = [0; 10];
        let n = v.read_piece(&mut r, id, &mut buf).unwrap();
        assert_eq!(&buf[..n], tok.piece(id).unwrap());
    }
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
