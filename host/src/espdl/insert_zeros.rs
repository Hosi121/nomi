//! ESP-DL zero insertion on the spatial axes of NWC and NHWC tensors.
use super::reader::Node;
use anyhow::{Result, ensure};

pub(super) fn geometry(n: &Node, rank: usize) -> Result<(Vec<usize>, Vec<usize>)> {
    ensure!(matches!(rank, 3 | 4), "InsertZeros requires NWC or NHWC");
    let spatial = rank - 2;
    let expand = |name| -> Result<Vec<usize>> {
        let values = n.ints(name)?;
        ensure!(
            values.len() == 1 || values.len() == spatial,
            "invalid InsertZeros {name}"
        );
        (0..spatial)
            .map(|i| Ok(values[i % values.len()].try_into()?))
            .collect()
    };
    let stride = expand("stride")?;
    ensure!(!stride.contains(&0), "zero InsertZeros stride");
    Ok((stride, expand("output_padding")?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::espdl::{
        PlanMode, compile_graph,
        reader::{Attr, Graph, Value},
    };
    use std::collections::HashMap;

    fn graph(shape: &[usize], stride: &[i64], pad: &[i64]) -> Graph<'static> {
        let insert = Node {
            name: "insert".into(),
            op: "InsertZeros".into(),
            ins: vec!["x".into()],
            outs: vec!["z".into()],
            attrs: HashMap::from([
                ("quant_type".into(), Attr::Text("S8".into())),
                ("stride".into(), Attr::Ints(stride.to_vec())),
                ("output_padding".into(), Attr::Ints(pad.to_vec())),
            ]),
        };
        let value = Value {
            dims: shape.to_vec(),
            exp: -3,
            dtype: 3,
        };
        Graph {
            nodes: vec![insert],
            input: "x".into(),
            outputs: vec!["z".into()],
            vals: HashMap::from([("x".into(), value.clone()), ("z".into(), value)]),
            constants: HashMap::new(),
        }
    }

    fn run(pack: &[u8], input: &[i8]) -> Vec<Vec<i8>> {
        let model = nomi::qgraph::Model::load(pack).unwrap();
        let mut arena = vec![-101; model.arena_bytes()];
        model.input_mut(&mut arena).unwrap().copy_from_slice(input);
        model.run(&mut arena).unwrap();
        (0..model.output_count())
            .map(|i| model.output(i).unwrap().0.read(&arena).unwrap().to_vec())
            .collect()
    }

    #[test]
    fn strided_copy_preserves_batches_channels_and_trailing_padding() {
        let g = graph(&[2, 2, 2], &[3], &[1]);
        let pack = compile_graph(g, "s3", PlanMode::Full, None).unwrap();
        assert_eq!(
            run(&pack, &[1, 2, 3, 4, -1, -2, -3, -4])[0],
            [
                1, 2, 0, 0, 0, 0, 3, 4, 0, 0, -1, -2, 0, 0, 0, 0, -3, -4, 0, 0
            ]
        );
        let g = graph(&[1, 2, 2, 1], &[2], &[0, 1]);
        let pack = compile_graph(g, "p4", PlanMode::Full, None).unwrap();
        assert_eq!(
            run(&pack, &[1, 2, 3, 4])[0],
            [1, 0, 2, 0, 0, 0, 0, 0, 3, 0, 4, 0]
        );
    }

    #[test]
    fn invalid_stride_and_changed_scale_fail_import() {
        for stride in [&[0, 1][..], &[-1][..], &[][..], &[1, 1, 1][..]] {
            assert!(
                compile_graph(
                    graph(&[1, 2, 2, 1], stride, &[0]),
                    "s3",
                    PlanMode::Full,
                    None
                )
                .is_err()
            );
        }
        let mut g = graph(&[1, 2, 2, 1], &[2], &[0]);
        g.vals.get_mut("z").unwrap().exp += 1;
        assert!(compile_graph(g, "s3", PlanMode::Full, None).is_err());
    }
}
