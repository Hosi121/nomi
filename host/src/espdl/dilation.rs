//! A stride-one dilated 3x3 is a collection of independent 3x3 convolutions.
//! Gather pixels with equal coordinates modulo the dilation into rectangles,
//! leaving one zero row/column between neighbours. The ordinary PIE kernels
//! see the original nine taps. Their outputs on the separators are discarded.
use super::{Compiler, Graph, Node, Op, elems, reader::Attr};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;

pub(super) fn lower(g: &mut Graph<'_>, mut n: Node, nodes: &mut Vec<Node>) -> Result<()> {
    let d = n.ints("dilations")?.to_vec();
    let p = n.ints("pads")?;
    ensure!(
        n.text("quant_type")? == "S8"
            && n.ints("kernel_shape")? == [3, 3]
            && n.ints("strides")? == [1, 1]
            && d.len() == 2
            && d.iter().all(|&v| v > 0)
            && p.len() == 4
            && p[..2] == d
            && p[2..] == d
            && n.outs.len() == 1,
        "spatial dilation needs INT8 stride-one 3x3 and same padding"
    );
    let x = n.ins.first().context("dilated input")?.clone();
    let y = n.outs[0].clone();
    let a = format!("{}.phases_in", n.name);
    let b = format!("{}.phases_out", n.name);
    for (tmp, base) in [(&a, &x), (&b, &y)] {
        ensure!(!g.vals.contains_key(tmp) && !g.constants.contains_key(tmp));
        let v = g.vals.get(base).context("missing dilated tensor")?.clone();
        ensure!(v.dtype == 3);
        g.vals.insert(tmp.clone(), v);
    }
    let layout = |op: &str, src: String, dst: String| Node {
        name: format!("{op}.{dst}"),
        op: op.into(),
        ins: vec![src],
        outs: vec![dst],
        attrs: HashMap::from([
            ("dilations".into(), Attr::Ints(d.clone())),
            ("quant_type".into(), Attr::Text("S8".into())),
        ]),
    };
    nodes.push(layout("GatherPhases", x, a.clone()));
    n.ins[0] = a;
    n.outs[0] = b.clone();
    n.attrs.insert("dilations".into(), Attr::Ints(vec![1, 1]));
    n.attrs.insert("pads".into(), Attr::Ints(vec![1; 4]));
    nodes.push(n);
    nodes.push(layout("ScatterPhases", b, y));
    Ok(())
}

fn extent(size: usize, step: usize) -> Result<usize> {
    ensure!(size > 0 && step > 0);
    size.checked_add(size.min(step) - 1)
        .context("dilation grid extent")
}

pub(super) fn infer(n: &Node, dims: &mut [usize]) -> Result<()> {
    let d = n.ints("dilations")?;
    ensure!(dims.len() == 4 && dims[0] == 1 && d.len() == 2);
    for (v, &d) in dims[1..3].iter_mut().zip(d) {
        let step = d.try_into()?;
        if n.op == "GatherPhases" {
            *v = extent(*v, step)?;
        } else {
            let size = (*v).div_ceil(2).max(
                v.saturating_sub(step)
                    .checked_add(1)
                    .context("dilation extent")?,
            );
            ensure!(extent(size, step)? == *v, "invalid phase grid");
            *v = size;
        }
    }
    Ok(())
}

// Residues below the remainder have one additional sample. This gives
// at most two runs on each axis, regardless of the dilation factor.
struct Run {
    first: usize,
    phases: usize,
    samples: usize,
    origin: usize,
}
fn runs(n: usize, d: usize) -> impl Iterator<Item = Run> {
    let (q, r) = (n / d, n % d);
    [
        Run {
            first: 0,
            phases: r,
            samples: q + 1,
            origin: 0,
        },
        Run {
            first: r,
            phases: d - r,
            samples: q,
            origin: r * (q + 2),
        },
    ]
    .into_iter()
    .filter(|x| x.phases != 0 && x.samples != 0)
}

impl Compiler<'_> {
    pub(super) fn phases(&self, n: &Node, ops: &mut Vec<Op>) -> Result<()> {
        let (x, y) = (&n.ins[0], &n.outs[0]);
        let gather = n.op == "GatherPhases";
        let (plain, grid) = if gather { (x, y) } else { (y, x) };
        let s = &self.shapes[plain];
        let g = &self.shapes[grid];
        ensure!(
            self.exp(x)? == self.exp(y)? && self.g.vals[x].dtype == 3 && self.g.vals[y].dtype == 3
        );
        let (h, w, c) = (s[1], s[2], s[3]);
        let (row, pitch) = (elems(&[w, c])?, elems(&[g[2], c])?);
        let d = n.ints("dilations")?;
        let (dy, dx) = (usize::try_from(d[0])?.min(h), usize::try_from(d[1])?.min(w));
        ensure!(extent(h, dy)? == g[1] && extent(w, dx)? == g[2]);
        if gather {
            ops.push(Op::Fill {
                dst: self.spans[y],
                value: 0,
            });
        }
        for a in runs(h, dy) {
            for b in runs(w, dx) {
                let dims = [a.phases, b.phases, a.samples, b.samples, c];
                let compact = [row, c, dy * row, dx * c, 1];
                let blocks = [(a.samples + 1) * pitch, (b.samples + 1) * c, pitch, c, 1];
                let src = a.first * row + b.first * c;
                let dst = a.origin * pitch + b.origin * c;
                if gather {
                    self.add_copy(ops, (x, y), &dims, &compact, &blocks, (src, dst))?;
                } else {
                    self.add_copy(ops, (x, y), &dims, &blocks, &compact, (dst, src))?;
                }
            }
        }
        Ok(())
    }
}
