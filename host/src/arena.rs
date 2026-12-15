//! Assign reusable float ranges to inclusive lifetimes. Inputs stay live through
//! the operation producing their consumers' outputs.
use anyhow::{Context, Result};
use nomi::graph::Span;
use std::cmp::Reverse;

#[derive(Clone, Copy, Debug)]
pub struct Lifetime {
    pub first: usize,
    pub last: usize,
    pub len: u32,
}

impl Lifetime {
    fn overlaps(self, other: Self) -> bool {
        self.first <= other.last && other.first <= self.last
    }
}

fn pack(values: &[Lifetime], order: &[usize]) -> Result<(u32, Vec<Span>)> {
    let mut peak = 0;
    let mut placed: Vec<usize> = Vec::with_capacity(values.len());
    let mut spans = vec![Span { start: 0, len: 0 }; values.len()];
    let mut occupied = Vec::new();
    for &i in order {
        let item = values[i];
        occupied.clear();
        occupied.extend(
            placed
                .iter()
                .copied()
                .filter(|&j| item.overlaps(values[j]))
                .map(|j| spans[j]),
        );
        occupied.sort_unstable_by_key(|s| s.start);
        let mut start = 0;
        for s in &occupied {
            if s.start.saturating_sub(start) >= item.len {
                break;
            }
            start = start.max(s.start + s.len);
        }
        peak = peak.max(
            start
                .checked_add(item.len)
                .context("arena exceeds u32 elements")?,
        );
        spans[i] = Span {
            start,
            len: item.len,
        };
        placed.push(i);
    }
    Ok((peak, spans))
}

pub fn plan(values: &[Lifetime]) -> Result<(u32, Vec<Span>)> {
    let mut order: Vec<_> = (0..values.len()).collect();
    let sequential = pack(values, &order)?;
    order.sort_by_key(|&i| (Reverse(values[i].len), values[i].first, i));
    let largest_first = pack(values, &order)?;
    let best = if largest_first.0 < sequential.0 {
        largest_first
    } else {
        sequential
    };
    // Equal-sized branches may die far apart. Placing the later release first
    // can leave a contiguous gap for the next output without moving any live data.
    order.sort_by_key(|&i| (Reverse(values[i].len), Reverse(values[i].last), i));
    let latest_release = pack(values, &order)?;
    Ok(if latest_release.0 < best.0 {
        latest_release
    } else {
        best
    })
}

/// Place complete vectors on a 16-byte boundary. The padding belongs to
/// the placement only. Recorded tensor lengths and hashes use live bytes.
pub fn plan_vectors(values: &[Lifetime]) -> Result<(u32, Vec<Span>)> {
    let mut rounded = values.to_vec();
    for v in &mut rounded {
        v.len = v
            .len
            .checked_next_multiple_of(16)
            .context("vector placement overflow")?;
    }
    let (_, mut spans) = plan(&rounded)?;
    let mut peak = 0;
    for (span, v) in spans.iter_mut().zip(values) {
        span.len = v.len;
        peak = peak.max(span.start + span.len);
    }
    Ok((peak, spans))
}

/// Large, long-lived reservations can fragment an input-streamed layout.
pub fn plan_stream(values: &[Lifetime]) -> Result<(u32, Vec<Span>)> {
    let best = plan(values)?;
    let mut order: Vec<_> = (0..values.len()).collect();
    order.sort_by_key(|&i| {
        let v = values[i];
        let duration = (v.last - v.first) as u128 + 1;
        (
            Reverse(u128::from(v.len) * duration),
            Reverse(v.len),
            Reverse(v.last),
            i,
        )
    });
    let by_volume = pack(values, &order)?;
    Ok(if by_volume.0 < best.0 {
        by_volume
    } else {
        best
    })
}

pub struct Binding<'a> {
    pub name: &'a str,
    pub owner: usize,
    pub offset: u32,
    pub span: Span,
    pub life: Lifetime,
}

pub fn report(unit: &str, capacity: u32, bindings: &[Binding<'_>]) -> serde_json::Value {
    let mut peak_live = 0;
    let rows: Vec<_> = bindings
        .iter()
        .map(|b| {
            let live: u64 = bindings
                .iter()
                .filter(|r| r.life.first <= b.life.first && b.life.first <= r.life.last)
                .map(|r| u64::from(r.life.len))
                .sum();
            peak_live = peak_live.max(live);
            serde_json::json!({"name":b.name,"owner":b.owner,"offset":b.offset,"start":b.span.start,
            "length":b.span.len,"reserved":b.life.len,"first":b.life.first,"last":b.life.last})
        })
        .collect();
    serde_json::json!({"unit":unit,"capacity":capacity,"peak_live":peak_live,"bindings":rows})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vector_placement_only_rounds_reserved_gaps() {
        let values = [3, 24, 64, 137].map(|len| Lifetime {
            first: 0,
            last: 2,
            len,
        });
        let (peak, spans) = plan_vectors(&values).unwrap();
        for (i, s) in spans.iter().enumerate() {
            assert_eq!(s.start % 16, 0);
            assert_eq!(s.len, values[i].len);
            for t in &spans[..i] {
                assert!(s.start + s.len <= t.start || t.start + t.len <= s.start);
            }
        }
        assert_eq!(Some(peak), spans.iter().map(|s| s.start + s.len).max());
        assert!(
            plan_vectors(&[Lifetime {
                first: 0,
                last: 1,
                len: u32::MAX
            }])
            .is_err()
        );
    }
    #[test]
    fn long_lived_small_value_does_not_fragment_large_slots() {
        let vals = [
            (0, 1, 3),
            (0, 2, 4),
            (1, 1, 2),
            (2, 3, 8),
            (3, 4, 4),
            (4, 5, 3),
        ]
        .map(|(first, last, len)| Lifetime { first, last, len });
        let (peak, spans) = plan(&vals).unwrap();
        for (i, &s) in spans.iter().enumerate() {
            assert!(s.start + s.len <= peak);
            for (j, &t) in spans[..i].iter().enumerate() {
                if vals[i].overlaps(vals[j]) {
                    assert!(s.start + s.len <= t.start || t.start + t.len <= s.start);
                }
            }
        }
    }
}
