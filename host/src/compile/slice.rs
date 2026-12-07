//! Canonicalize fixed ONNX crops before buffer planning. PyTorch expresses
//! channel splits as two Slice nodes, with scalar bounds in Constant tensors.
use super::*;

pub(super) fn bounds(
    n: &Node,
    dims: &[u32],
    constants: &HashMap<&str, &Tensor>,
) -> Result<(usize, u32, u32)> {
    ensure!(
        n.domain.is_empty()
            && n.kind == "Slice"
            && n.attrs.is_empty()
            && (3..=5).contains(&n.input.len())
            && n.output.len() == 1,
        "expected opset-13 Slice"
    );
    let scalar = |i: usize, default: Option<i64>| {
        let Some(name) = n.input.get(i).filter(|v| !v.is_empty()) else {
            return default.context("missing slice index");
        };
        let t = constants
            .get(name.as_str())
            .context("constant slice index required")?;
        ensure!(t.dims == [1], "expected a single slice axis");
        Ok(t.i64s()?[0])
    };
    ensure!(
        scalar(4, Some(1))? == 1,
        "only unit positive slice steps are supported"
    );
    let axis = normalize_axis(scalar(3, Some(0))?, dims.len())?;
    let extent = i64::from(dims[axis]);
    let clip = |i: i64| if i < 0 { (i+extent).max(0) } else { i.min(extent) } as u32;
    let (start, end) = (clip(scalar(1, None)?), clip(scalar(2, None)?));
    ensure!(start < end, "empty slice");
    Ok((axis, start, end))
}

fn lift_constants(g: &mut Graph) -> Result<()> {
    let mut lifted = HashSet::new();
    let mut operators = Vec::with_capacity(g.nodes.len());
    for mut n in std::mem::take(&mut g.nodes) {
        if n.domain.is_empty() && n.kind == "Constant" {
            ensure!(
                n.input.is_empty()
                    && n.output.len() == 1
                    && n.attrs.len() == 1
                    && n.attrs[0].name == "value",
                "expected a tensor-valued Constant"
            );
            let mut t = n.attrs[0]
                .tensor
                .take()
                .context("missing constant tensor")?;
            t.name = n.output.pop().unwrap();
            ensure!(
                !g.outputs.iter().any(|v| v.name == t.name),
                "constant graph outputs are unsupported"
            );
            lifted.insert(t.name.clone());
            g.initializers.push(*t);
        } else {
            operators.push(n);
        }
    }
    g.nodes = operators;
    g.values.retain(|v| !lifted.contains(&v.name));
    Ok(())
}

pub(super) fn normalize(g: &mut Graph) -> Result<()> {
    if g.nodes.iter().any(|n| n.kind == "Constant") {
        lift_constants(g)?;
    }
    if !g
        .nodes
        .windows(2)
        .any(|ops| ops[0].kind == "Slice" && ops[1].kind == "Slice")
    {
        return Ok(());
    }
    let values: HashMap<_, _> = g
        .inputs
        .iter()
        .chain(&g.values)
        .chain(&g.outputs)
        .map(|v| (v.name.as_str(), v))
        .collect();
    let constants = g
        .initializers
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();
    let pair_axis = |a: &Node, b: &Node| -> Option<usize> {
        if a.kind != "Slice" || b.kind != "Slice" || a.input.first()? != b.input.first()? {
            return None;
        }
        let dims = values.get(a.input[0].as_str())?.fp32_shape().ok()?;
        let (axis, start, mid) = bounds(a, &dims, &constants).ok()?;
        let (next, begin, end) = bounds(b, &dims, &constants).ok()?;
        (axis == next && start == 0 && mid == begin && mid == end - mid && end == dims[axis])
            .then_some(axis)
    };
    let mut nodes = std::mem::take(&mut g.nodes).into_iter().peekable();
    while let Some(mut n) = nodes.next() {
        if let Some(axis) = nodes.peek().and_then(|b| pair_axis(&n, b)) {
            n.kind = "Split".into();
            n.input.truncate(1);
            n.output.extend(nodes.next().unwrap().output);
            n.attrs.push(onnx::Attr {
                name: "axis".into(),
                int: axis as i64,
                ..Default::default()
            });
        }
        g.nodes.push(n);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_slices_clip_negative_bounds_and_require_one_axis() {
        let make = |name: &str, i| Tensor {
            name: name.into(),
            dtype: 7,
            dims: vec![1],
            ints: vec![i],
            ..Default::default()
        };
        let tensors = [
            make("start", -3),
            make("end", i64::MAX),
            make("axis", -2),
            make("step", 1),
            make("back", -1),
        ];
        let constants = tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        let mut n = Node {
            kind: "Slice".into(),
            input: ["x", "start", "end", "axis", "step"]
                .map(String::from)
                .into(),
            output: vec!["part".into()],
            ..Default::default()
        };
        assert_eq!(bounds(&n, &[1, 5, 2], &constants).unwrap(), (1, 2, 5));
        n.input[4] = "back".into();
        assert!(bounds(&n, &[1, 5, 2], &constants).is_err());
        n.input.pop();
        n.input[1] = "end".into();
        assert!(bounds(&n, &[1, 5, 2], &constants).is_err());
    }
}
