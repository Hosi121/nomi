#[path = "../src/pie/binary.rs"]
mod binary;

#[test]
fn broadcast_vectors_never_read_or_write_outside_the_row() {
    for a in 0..16 {
        for b in 0..16 {
            for len in (0..80).chain([6906, 13812]) {
                assert!(binary::interior(a, b, a + 1, len).is_none());
                let Some((start, blocks, shifted)) = binary::interior(a, b, a, len) else {
                    assert!(len < 48);
                    continue;
                };
                let end = start + blocks * 16;
                assert!(start < end && end <= len);
                assert_eq!((a + start) % 16, 0);
                assert_eq!(shifted, (b + start) % 16 != 0);
                let first_read = (b + start) & !15;
                let last_read_end = first_read + (blocks + usize::from(shifted)) * 16;
                assert!(first_read >= b && last_read_end <= b + len);
                assert!(first_read <= b + start && last_read_end >= b + end);
            }
        }
    }
}
