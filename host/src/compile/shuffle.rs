//! Plan a stride-one ShuffleNet branch in its dying input buffer. Kernels still
//! execute independently; only their input and output spans change.
use super::*;

pub(super) const KIND: &str = "NomiShuffleBranch";

pub(super) struct Branch {
    kernels: Vec<(Node, bool)>,
    channels: u32,
}

struct Match<'a> {
    shapes: &'a HashMap<String, Vec<u32>>,
    constants: HashMap<&'a str, &'a Tensor>,
    uses: HashMap<&'a str, usize>,
}

fn layout_op(n: &Node, kind: &str, attribute: Option<&str>) -> bool {
    n.kind == kind
        && n.domain.is_empty()
        && match attribute {
            Some(key) => n.attrs.len() == 1 && n.attrs[0].name == key,
            None => n.attrs.is_empty(),
        }
}

impl Match<'_> {
    fn reshape(&self, n: &Node, source: &str) -> Option<&[u32]> {
        if !layout_op(n, "Reshape", None)
            || n.input.len() != 2
            || n.input[0] != source
            || n.output.len() != 1
        {
            return None;
        }
        let output = self.shapes.get(&n.output[0])?.as_slice();
        let requested = self.constants.get(n.input[1].as_str())?.i64s().ok()?;
        valid_reshape(self.shapes.get(source)?, output, &requested).then_some(output)
    }

    fn branch(&self, nodes: &[(Node, bool)]) -> Option<(Node, Branch, usize)> {
        let split = &nodes.first()?.0;
        if !layout_op(split, "Split", Some("axis"))
            || !(1..=2).contains(&split.input.len())
            || split.output.len() != 2
        {
            return None;
        }
        let source = &split.input[0];
        let full = self.shapes.get(source)?;
        let left = &split.output[0];
        let right = &split.output[1];
        let half = self.shapes.get(left)?;
        let &[1, channels, ref spatial @ ..] = half.as_slice() else {
            return None;
        };
        let axis = |n: &Node| normalize_axis(n.attrs[0].int, full.len()).ok() == Some(1);
        if !axis(split)
            || self.uses.get(source.as_str()) != Some(&1)
            || self.shapes.get(right)? != half
            || full.len() != half.len()
            || full[0] != 1
            || full[1] != channels.checked_mul(2)?
            || &full[2..] != spatial
        {
            return None;
        }
        if let Some(name) = split.input.get(1).filter(|v| !v.is_empty())
            && self.constants.get(name.as_str())?.i64s().ok()? != [i64::from(channels); 2]
        {
            return None;
        }
        let mut at = 1;
        let mut edge = right;
        while let Some((n, _)) = nodes.get(at) {
            if !matches!(n.kind.as_str(), "Conv" | "Relu") {
                break;
            }
            if n.input.first()? != edge
                || n.output.len() != 1
                || self.shapes.get(&n.output[0])? != half
            {
                return None;
            }
            edge = &n.output[0];
            at += 1;
        }
        if at == 1 {
            return None;
        }
        let [(join, _), (group, _), (swap, _), (flatten, _), ..] = nodes.get(at..)? else {
            return None;
        };
        if !layout_op(join, "Concat", Some("axis"))
            || !axis(join)
            || join.input.len() != 2
            || &join.input[0] != left
            || &join.input[1] != edge
            || join.output.len() != 1
            || self.shapes.get(&join.output[0])? != full
        {
            return None;
        }
        let groups = self.reshape(group, &join.output[0])?;
        if groups.len() < 3
            || groups[..3] != [1, 2, channels]
            || !layout_op(swap, "Transpose", Some("perm"))
            || swap.input != group.output
            || swap.output.len() != 1
        {
            return None;
        }
        let mut perm: Vec<_> = (0..groups.len() as i64).collect();
        perm.swap(1, 2);
        let transposed = self.shapes.get(&swap.output[0])?;
        if swap.attrs[0].ints != perm
            || !transposed
                .iter()
                .copied()
                .eq(perm.iter().map(|&i| groups[i as usize]))
            || self.reshape(flatten, &swap.output[0])? != full.as_slice()
        {
            return None;
        }

        // Count exported edges too. Every elided value has exactly its reader
        // inside this region, including both split results and reshape views.
        if !nodes[..at + 3]
            .iter()
            .flat_map(|(n, _)| &n.output)
            .all(|s| self.uses.get(s.as_str()) == Some(&1))
        {
            return None;
        }
        let n = Node {
            name: split.name.clone(),
            kind: KIND.into(),
            input: vec![source.clone()],
            // The old private branch input supplies a name and shape for scratch.
            output: vec![flatten.output[0].clone(), right.clone()],
            ..Default::default()
        };
        Some((
            n,
            Branch {
                kernels: nodes[1..at].to_vec(),
                channels,
            },
            at + 4,
        ))
    }
}

type Candidate = (Vec<(Node, bool)>, HashMap<String, Branch>);

pub(super) fn candidate(g: &Graph, nodes: &[(Node, bool)], layout: &Layout) -> Option<Candidate> {
    if !nodes.iter().any(|(n, _)| n.kind == "Split") {
        return None;
    }
    let mut uses = HashMap::new();
    for name in nodes
        .iter()
        .flat_map(|(n, _)| &n.input)
        .chain(g.outputs.iter().map(|o| &o.name))
    {
        *uses.entry(name.as_str()).or_default() += 1;
    }
    let m = Match {
        shapes: &layout.shapes,
        uses,
        constants: g
            .initializers
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect(),
    };
    let mut blocks = HashMap::new();
    let mut retained = Vec::new();
    // A chain of single-use full reshapes still owns the entire allocation.
    // A split subview or a reshape with another reader cannot donate it.
    let mut shared = HashSet::new();
    let mut i = 0;
    while i < nodes.len() {
        let n = &nodes[i].0;
        if n.kind == "Split"
            && let Some(src) = n.input.first()
            && !shared.contains(src)
            && let Some((region, block, consumed)) = m.branch(&nodes[i..])
        {
            blocks.insert(region.output[0].clone(), block);
            retained.push((region, false));
            i += consumed;
        } else {
            if n.kind == "Split"
                || (matches!(n.kind.as_str(), "Reshape" | "Squeeze")
                    && n.input.first().is_some_and(|src| {
                        shared.contains(src) || m.uses.get(src.as_str()) != Some(&1)
                    }))
            {
                shared.extend(n.output.iter().cloned());
            }
            retained.push(nodes[i].clone());
            i += 1;
        }
    }
    (!blocks.is_empty()).then_some((retained, blocks))
}

fn copy(src: Span, dst: Span, plane: u32, stride: u32, offset: u32) -> Op {
    Op::CopyBlocks {
        src,
        dst,
        from_block: plane,
        to_block: stride,
        from: 0,
        to: offset,
        count: plane,
    }
}

impl Branch {
    pub(super) fn lower(&self, c: &mut Compiler<'_>, region: &Node) -> Result<()> {
        let output = c.layout.spans[&region.output[0]];
        let scratch_name = &region.output[1];
        let scratch = c.layout.spans[scratch_name];
        ensure!(output == c.layout.spans[&region.input[0]] && output.len == 2 * scratch.len);
        let half = Span {
            start: output.start + scratch.len,
            len: scratch.len,
        };
        let (mut src, mut dst) = (half, scratch);
        for (n, silu) in &self.kernels {
            c.layout.spans.insert(n.input[0].clone(), src);
            c.layout.spans.insert(n.output[0].clone(), dst);
            c.lower(n, *silu)?;
            std::mem::swap(&mut src, &mut dst);
        }
        for (n, _) in &self.kernels {
            c.layout.spans.remove(&n.output[0]);
        }
        c.layout.spans.insert(scratch_name.clone(), scratch);
        if src != scratch {
            c.ops.push(copy(src, scratch, src.len, src.len, 0));
        }
        // Spread the skip channels from the back. In each instruction the
        // source ends before the destination starts. Channel zero is in place.
        let plane = scratch.len / self.channels;
        let mut end = self.channels;
        while end > 1 {
            let first = end.div_ceil(2);
            let len = (end - first) * plane;
            let src = Span {
                start: output.start + first * plane,
                len,
            };
            let dst = Span {
                start: output.start + 2 * first * plane,
                len: 2 * len,
            };
            c.ops.push(copy(src, dst, plane, 2 * plane, 0));
            end = first;
        }
        c.ops.push(copy(scratch, output, plane, 2 * plane, plane));
        Ok(())
    }
}

#[cfg(test)]
mod tests;
