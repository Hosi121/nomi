//! Full-length aliases retain the flat byte order and the quantization scale.
//! Shape inference has already validated element counts and permutations.
use super::{Graph, Step, axis};
use anyhow::Result;
use std::collections::HashMap;

pub(super) fn same_bytes(
    g: &Graph<'_>,
    shapes: &HashMap<String, Vec<usize>>,
    step: &Step<'_>,
) -> Result<bool> {
    let node = step.n;
    let ([output], Some(input)) = (step.outputs(), node.ins.first()) else {
        return Ok(false);
    };
    if step.fused.is_some()
        || !matches!(
            node.op.as_str(),
            "Reshape" | "Squeeze" | "Unsqueeze" | "Flatten" | "Transpose" | "RequantizeLinear"
        )
    {
        return Ok(false);
    }
    let (Some(a), Some(b)) = (g.vals.get(input), g.vals.get(output)) else {
        return Ok(false);
    };
    if !matches!(a.dtype, 3 | 5) || b.dtype != a.dtype || a.exp != b.exp {
        return Ok(false);
    }
    if node.op == "Transpose" {
        let shape = &shapes[input];
        let perm = node
            .ints("perm")?
            .iter()
            .map(|&i| axis(i, shape.len()))
            .collect::<Result<Vec<_>>>()?;
        return Ok(perm
            .into_iter()
            .filter(|&i| shape[i] > 1)
            .eq((0..shape.len()).filter(|&i| shape[i] > 1)));
    }
    Ok(true)
}
