//! Simplify joins of two channel halves before assigning FastSAM scratch ranges.
use super::{CAT, CONV, Error, HALF, Record, Vec, filled, operands};

/// The ordered halves of a convolution with an even output width reproduce its
/// entire channel axis. Other consumers may still need either individual half.
fn rejoined(plan: &[Record], op: &Record) -> Option<u32> {
    if op[0] != CAT {
        return None;
    }
    let producer = |id: u32| plan.get(id.checked_sub(1)? as usize);
    let lo = producer(op[1])?;
    let hi = producer(op[2])?;
    if lo[0] != HALF || hi[0] != HALF || lo[1] != hi[1] || lo[3] != 0 || hi[3] != 1 {
        return None;
    }
    let source = producer(lo[1])?;
    (source[0] == CONV && (2..=1024).contains(&source[3]) && source[3].is_multiple_of(2))
        .then_some(lo[1])
}

/// `graph` has already checked topological operand IDs and output IDs.
/// The weights keep their offsets in the original archive.
pub(super) fn fold(plan: &mut Vec<Record>, outputs: &mut [u32; 10]) -> Result<(), Error> {
    let mut alias = filled(plan.len() + 1, 0u32)?;
    let mut joined = filled(alias.len(), false)?;
    let mut live = filled(alias.len(), false)?;
    for i in 0..plan.len() {
        let mut op = plan[i];
        for id in &mut op[1..1 + operands(&plan[i]).len()] {
            *id = alias[*id as usize];
        }
        alias[i + 1] = if let Some(source) = rejoined(&plan[..i], &op) {
            joined[op[1] as usize] = true;
            joined[op[2] as usize] = true;
            source
        } else {
            for &id in operands(&op) {
                live[id as usize] = true;
            }
            (i + 1) as u32
        };
        plan[i] = op;
    }
    for id in outputs.iter_mut() {
        *id = alias[*id as usize];
        live[*id as usize] = true;
    }
    let mut original = 0;
    let mut compact = 0;
    plan.retain_mut(|op| {
        original += 1;
        if alias[original] != original as u32 || (joined[original] && !live[original]) {
            return false;
        }
        let count = operands(op).len();
        for id in &mut op[1..1 + count] {
            *id = alias[*id as usize];
        }
        compact += 1;
        alias[original] = compact;
        true
    });
    for id in outputs {
        *id = alias[*id as usize];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn ordered_split_join_preserves_exposed_halves_and_weight_offsets() {
        let conv = [CONV, 0, 2, 8, 1, 1, 0, 1234];
        let lo = [HALF, 1, 0, 0, 0, 0, 0, 0];
        let hi = [HALF, 1, 0, 1, 0, 0, 0, 0];
        let join = [CAT, 2, 3, 0, 0, 0, 0, 0];
        let last = [CONV, 4, 2, 16, 3, 1, 1, 9876];
        let mut plan = vec![conv, lo, hi, join, last];
        let mut outputs = [5; 10];
        outputs[..3].copy_from_slice(&[4, 3, 0]);
        fold(&mut plan, &mut outputs).unwrap();
        let mut expected = last;
        expected[1] = 1;
        assert_eq!(plan, [conv, hi, expected]);
        assert_eq!(outputs, [1, 2, 0, 3, 3, 3, 3, 3, 3, 3]);

        for (left, right, channels) in [(3, 2, 8), (2, 2, 8), (2, 3, 7)] {
            let mut ops = vec![conv, lo, hi, join];
            ops[0][3] = channels;
            ops[3][1..3].copy_from_slice(&[left, right]);
            let before = ops.clone();
            fold(&mut ops, &mut [4; 10]).unwrap();
            assert_eq!(ops, before);
        }
    }
}
