//! Keep each tensor contiguous, but release parts of it as soon as their
//! last reader has run. The guest still sees the same ordinary byte spans.
use super::{Lifetime, Program, Span, arena};
use std::cmp::Reverse;

#[derive(Clone, Copy)]
struct Part {
    offset: u32,
    life: Lifetime,
}

pub(super) struct Sections(Vec<Vec<Part>>);

impl Sections {
    pub(super) fn new(program: &Program) -> Self {
        let streamed = program.streamed();
        let mut uses = vec![Vec::new(); program.lives.len()];
        for (step, (_, views)) in program.calls.iter().enumerate() {
            for v in views {
                uses[v.id].push((step, v.offset, v.offset + v.len));
            }
        }
        let mut sections = Vec::with_capacity(uses.len());
        for (id, accesses) in uses.into_iter().enumerate() {
            let whole = program.lives[id];
            let mut cuts = vec![0, whole.len];
            for &(_, lo, hi) in &accesses {
                cuts.extend([lo, hi]);
            }
            cuts.sort_unstable();
            cuts.dedup();
            let mut parts: Vec<Part> = Vec::new();
            for cut in cuts.windows(2) {
                let (lo, hi) = (cut[0], cut[1]);
                let mut steps = accesses
                    .iter()
                    .filter_map(|&(step, start, end)| (start < hi && lo < end).then_some(step));
                let (mut first, mut last) = match steps.next() {
                    Some(first) => (first, steps.next_back().unwrap_or(first)),
                    None => (whole.first, whole.last),
                };
                // Input is supplied before op zero. Public outputs remain
                // available after the last operation, including side heads.
                if id == 0 && !streamed {
                    first = 0;
                }
                if whole.last == program.calls.len() {
                    last = whole.last;
                }
                if let Some(prev) = parts.last_mut()
                    && prev.life.first == first
                    && prev.life.last == last
                {
                    prev.life.len += hi - lo;
                } else {
                    parts.push(Part {
                        offset: lo,
                        life: Lifetime {
                            first,
                            last,
                            len: hi - lo,
                        },
                    });
                }
            }
            sections.push(parts);
        }
        Self(sections)
    }

    pub(super) fn place(&self, program: &Program, limit: u32) -> Option<(u32, Vec<Span>)> {
        if !program.fits(limit, self.0.iter().flatten().map(|p| p.life)) {
            return None;
        }
        let lives = &program.lives;
        let mut order: Vec<_> = (0..lives.len()).collect();
        order.sort_by_key(|&id| (Reverse(lives[id].len), Reverse(lives[id].last), id));
        if let Some(layout) = self.pack(lives, &order, limit) {
            return Some(layout);
        }
        order.sort_by_key(|&id| (Reverse(lives[id].len), lives[id].first, id));
        self.pack(lives, &order, limit)
    }

    // A tensor's total size can overstate the pressure it puts on a band
    // when most of its rows die early. Try late starts and byte-time first.
    pub(super) fn compact(&self, program: &Program, limit: u32) -> Option<(u32, Vec<Span>)> {
        if !program.fits(limit, self.0.iter().flatten().map(|p| p.life)) {
            return None;
        }
        let lives = &program.lives;
        let mut order: Vec<_> = (0..lives.len()).collect();
        order.sort_by_key(|&id| (Reverse(lives[id].len), Reverse(lives[id].first), id));
        if let Some(layout) = self.pack(lives, &order, limit) {
            return Some(layout);
        }
        order.sort_by_key(|&id| {
            let v = lives[id];
            let volume = u64::from(v.len) * (v.last - v.first + 1) as u64;
            (Reverse(volume), Reverse(v.len), id)
        });
        self.pack(lives, &order, limit)
    }

    fn pack(&self, lives: &[Lifetime], order: &[usize], limit: u32) -> Option<(u32, Vec<Span>)> {
        let mut result = vec![Span { start: 0, len: 0 }; lives.len()];
        let mut placed: Vec<Part> = Vec::new();
        let mut forbidden = Vec::new();
        let mut peak = 0;
        for &id in order {
            // If [base + offset, base + end) overlaps a live reservation
            // [a, b), base must be outside (a - end, b - offset).
            forbidden.clear();
            for p in &self.0[id] {
                for q in &placed {
                    if p.life.first <= q.life.last && q.life.first <= p.life.last {
                        let lo = i64::from(q.offset) - i64::from(p.offset + p.life.len);
                        let hi = i64::from(q.offset + q.life.len) - i64::from(p.offset);
                        if hi > 0 {
                            forbidden.push((lo, hi));
                        }
                    }
                }
            }
            forbidden.sort_unstable();
            let mut base = 0;
            for &(lo, hi) in &forbidden {
                if lo >= base {
                    break;
                }
                if hi > base {
                    base = (hi + 15) & !15;
                }
            }
            let len = lives[id].len;
            if base + i64::from(len) > i64::from(limit) {
                return None;
            }
            let start = base as u32;
            result[id] = Span { start, len };
            peak = peak.max(start + len);
            for &p in &self.0[id] {
                placed.push(Part {
                    offset: start + p.offset,
                    ..p
                });
            }
        }
        Some((peak, result))
    }

    pub(super) fn report(
        &self,
        program: &Program,
        layout: &[Span],
        peak: u32,
    ) -> serde_json::Value {
        let mut bindings = Vec::new();
        let mut buffers = Vec::new();
        let mut names = Vec::new();
        for (id, parts) in self.0.iter().enumerate() {
            let name = &program.names[id];
            for part in parts {
                names.push(if parts.len() == 1 {
                    name.clone()
                } else {
                    format!(
                        "{name}[bytes {}..{}]",
                        part.offset,
                        part.offset + part.life.len
                    )
                });
            }
        }
        for (id, parts) in self.0.iter().enumerate() {
            // Group independent reservations by tensor so the host verifier
            // can compare every encoded operand with the rows live at use.
            buffers.push(serde_json::json!({
                "start": layout[id].start, "length": layout[id].len,
                "count": parts.len(), "output": program.lives[id].last == program.calls.len()
            }));
            for part in parts {
                bindings.push(arena::Binding {
                    name: &names[bindings.len()],
                    owner: bindings.len(),
                    offset: 0,
                    span: Span {
                        start: layout[id].start + part.offset,
                        len: part.life.len,
                    },
                    life: part.life,
                });
            }
        }
        let views: Vec<Vec<_>> = program
            .calls
            .iter()
            .map(|(_, v)| v.iter().map(|p| p.id).collect())
            .collect();
        let mut report = arena::report("i8", peak, &bindings);
        report["bands"] = serde_json::json!({"buffers": buffers, "views": views});
        if program.streamed() {
            report["bands"]["streams_input"] = true.into();
        }
        report
    }
}
