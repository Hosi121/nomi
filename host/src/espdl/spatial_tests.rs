use super::reader::{Attr, Graph, Tensor};
use super::test_graph::{graph, node, run};
use super::{PlanMode, compile_graph};
use nomi::qgraph::Model;

fn pool(size: usize, ceil: Option<Attr>) -> Graph<'static> {
    let mut op = node(
        "MaxPool",
        &["x"],
        "y",
        &[
            ("kernel_shape", Attr::Ints(vec![3, 3])),
            ("strides", Attr::Ints(vec![2, 2])),
        ],
    );
    if let Some(value) = ceil {
        op.attrs.insert("ceil_mode".into(), value);
    }
    graph(&[1, size, size, 1], vec![op], &["y"])
}

#[test]
fn max_pool_defaults_to_floor_and_keeps_aligned_ceil_windows() {
    let compile = |g| compile_graph(g, "s3", PlanMode::Full, None);
    let plain = compile(pool(5, None)).unwrap();
    let input: Vec<_> = (-25..0).collect();
    assert_eq!(
        run(&Model::load(&plain).unwrap(), &input)[0],
        [-13, -11, -3, -1]
    );
    for mode in [0, 1] {
        assert_eq!(compile(pool(5, Some(Attr::Int(mode)))).unwrap(), plain);
    }
    for invalid in [Attr::Float(0.), Attr::Int(2), Attr::Int(-1)] {
        assert!(compile(pool(5, Some(invalid))).is_err());
    }
    assert!(compile(pool(6, Some(Attr::Int(1)))).is_err());
}

#[test]
fn signed_relu_rescales_every_code_with_the_target_rounding_rule() {
    let input: Vec<_> = (i8::MIN..=i8::MAX).collect();
    for chip in ["s3", "p4"] {
        for exp in [-1, 0, 1] {
            let mut g = graph(
                &[1, 16, 16, 1],
                vec![node("Relu", &["x"], "y", &[])],
                &["y"],
            );
            g.vals.get_mut("y").unwrap().exp = exp;
            let pack = compile_graph(g, chip, PlanMode::Full, None).unwrap();
            let out = run(&Model::load(&pack).unwrap(), &input);
            for (&v, &y) in input.iter().zip(&out[0]) {
                let scaled = f32::from(v.max(0)) * 2f32.powi(-exp);
                let expected = if chip == "s3" {
                    scaled.round()
                } else {
                    scaled.round_ties_even()
                };
                assert_eq!(y, expected as i8);
            }
        }
    }
}

#[test]
fn leaky_relu_uses_the_exported_table_and_rejects_missing_codes() {
    let table: Vec<u8> = (i8::MIN..=i8::MAX).map(|v| v.max(v / 7) as u8).collect();
    let input: Vec<_> = (i8::MIN..=i8::MAX).collect();
    for len in [255, 256] {
        let mut g = graph(
            &[1, 16, 16, 1],
            vec![node(
                "LeakyRelu",
                &["x"],
                "y",
                &[("lut", Attr::Text("t".into()))],
            )],
            &["y"],
        );
        g.constants.insert(
            "t".into(),
            Tensor {
                dtype: 3,
                dims: vec![len],
                exp: vec![0],
                raw: &table[..len],
            },
        );
        let pack = compile_graph(g, "p4", PlanMode::Full, None);
        if len < 256 {
            assert!(pack.is_err());
        } else {
            let pack = pack.unwrap();
            let out = run(&Model::load(&pack).unwrap(), &input);
            assert!(
                out[0]
                    .iter()
                    .zip(&table)
                    .all(|(&y, &expected)| y as u8 == expected)
            );
        }
    }
}

#[test]
fn linear_resize_accepts_the_exported_half_pixel_modes_without_antialiasing() {
    let sizes: Vec<u8> = [1i64, 1, 4, 4]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let compile = |mode: &str, aa: Option<Attr>| {
        let mut op = node(
            "Resize",
            &["x", "", "", "size"],
            "y",
            &[
                ("mode", Attr::Text("linear".into())),
                ("coordinate_transformation_mode", Attr::Text(mode.into())),
            ],
        );
        if let Some(value) = aa {
            op.attrs.insert("antialias".into(), value);
        }
        let mut g = graph(&[1, 2, 2, 1], vec![op], &["y"]);
        g.constants.insert(
            "size".into(),
            Tensor {
                dtype: 7,
                dims: vec![4],
                exp: vec![0],
                raw: &sizes,
            },
        );
        compile_graph(g, "s3", PlanMode::Full, None)
    };
    let base = compile("half_pixel", Some(Attr::Int(0))).unwrap();
    for mode in ["half_pixel", "pytorch_half_pixel"] {
        assert_eq!(compile(mode, None).unwrap(), base);
        assert!(compile(mode, Some(Attr::Int(1))).is_err());
    }
    assert!(compile("align_corners", None).is_err());
    assert_eq!(
        run(&Model::load(&base).unwrap(), &[0, 16, 32, 48])[0],
        [0, 4, 12, 16, 8, 12, 20, 24, 24, 28, 36, 40, 32, 36, 44, 48]
    );
}
