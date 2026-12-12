//! Select complete PIE vectors from three equally long byte spans.

/// Return the prefix length, vector count, and whether the second input
/// needs two aligned reads to form one vector. Never borrow padding from
/// an adjacent constant or the following broadcast row.
pub fn interior(a: usize, b: usize, out: usize, len: usize) -> Option<(usize, usize, bool)> {
    if (a ^ out) & 15 != 0 {
        return None;
    }
    let mut prefix = a.wrapping_neg() & 15;
    let offset = b.wrapping_add(prefix) & 15;
    if prefix < offset {
        prefix += 16;
    }
    let suffix = offset.wrapping_neg() & 15;
    let blocks = len.checked_sub(prefix + suffix)? / 16;
    (blocks > 0).then_some((prefix, blocks, offset != 0))
}
