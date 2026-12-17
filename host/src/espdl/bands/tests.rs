use super::{Axis, Lifetime, Op, Program, Rows, Sections, Span, View};

#[test]
fn long_lived_feature_keeps_a_contiguous_slot_across_two_peaks() {
    let mut program = Program::default();
    for (first, last, lanes) in [(0, 4, 4), (1, 3, 5), (2, 2, 2), (4, 4, 3), (4, 4, 4)] {
        program.lives.push(Lifetime {
            first,
            last,
            len: lanes * 16,
        });
    }
    let blank = Op::Fill {
        dst: Span { start: 0, len: 16 },
        value: 0,
    };
    for i in 0..5 {
        let accesses = program
            .lives
            .iter()
            .enumerate()
            .filter(|(_, v)| v.first == i || v.last == i)
            .map(|(id, v)| View {
                id,
                offset: 0,
                len: v.len,
            })
            .collect();
        program.calls.push((blank.clone(), accesses));
    }
    let parts = Sections::new(&program);
    let limit = 11 * 16;
    assert!(parts.place(&program, limit).is_none());
    assert!(parts.compact(&program, limit - 1).is_none());
    let (peak, spans) = parts.compact(&program, limit).unwrap();
    assert_eq!(peak, limit);
    for (i, a) in program.lives.iter().enumerate() {
        for (j, b) in program.lives.iter().enumerate().take(i) {
            if a.first <= b.last && b.first <= a.last {
                assert!(
                    spans[i].start + a.len <= spans[j].start
                        || spans[j].start + b.len <= spans[i].start
                );
            }
        }
    }
}

#[test]
fn only_leaf_outputs_can_be_deferred_past_their_siblings() {
    use super::{Graph, Map, Order};
    let map = |inputs: &[usize]| Map {
        name: String::new(),
        height: 1,
        pitch: 16,
        ops: vec![],
        inputs: inputs.to_vec(),
        axis: Axis::Same,
    };
    let graph = Graph {
        split_queries: false,
        maps: vec![map(&[]), map(&[0]), map(&[1]), map(&[1]), map(&[2])],
        outputs: vec![2, 3, 4],
    };
    let order = graph.late_order(Order::OutputsLast, &[false, true, false, false, false]);
    assert_eq!(order, [0, 1, 2, 4, 3]);
}

fn conv(input: usize, channels: u32, pitch: u32, stride: u32) -> super::Map {
    use super::Map;
    let empty = Span { start: 0, len: 0 };
    Map {
        name: String::new(),
        height: 16,
        pitch,
        ops: vec![Op::Conv {
            src: empty,
            dst: empty,
            weights: empty,
            bias: empty,
            shifts: empty,
            hwc: [16 * stride, 1, channels],
            kernel: [1; 2],
            stride: [stride, 1],
            pad: [0; 2],
            groups: 1,
            lut: None,
        }],
        inputs: vec![input],
        axis: Axis::Window {
            input: 16 * stride,
            kernel: 1,
            stride,
            pad: 0,
        },
    }
}

#[test]
fn one_narrow_band_does_not_limit_an_independent_branch() {
    use super::{Graph, Map, Order};
    // Both projections have 16 rows. The larger expansion cannot fit as
    // a whole but the 512-byte one fits alongside both outputs and input.
    let graph = Graph {
        split_queries: false,
        maps: vec![
            Map {
                name: "image".into(),
                height: 16,
                pitch: 16,
                ops: vec![],
                inputs: vec![],
                axis: Axis::Whole,
            },
            conv(0, 16, 256, 1),
            conv(1, 256, 16, 1),
            conv(0, 16, 32, 1),
            conv(3, 32, 16, 1),
        ],
        outputs: vec![2, 4],
    };
    let sliced = [false, true, false, true, false];
    let limit = 1536;
    let mut uniform = None;
    graph
        .fit_sections(&sliced, limit, Order::Compact, &mut uniform)
        .unwrap();
    let uniform = uniform.unwrap();
    let mut best = None;
    graph
        .fit_independent(&sliced, limit, Order::Compact, &mut best)
        .unwrap();
    let best = best.unwrap();
    assert!(best.peak <= limit);
    assert_eq!(best.program.macs(), uniform.program.macs());
    assert!(best.program.calls.len() < uniform.program.calls.len());
    let mut small = best.program.calls.iter().filter_map(|(op, _)| match op {
        Op::Conv {
            hwc: [h, _, 32], ..
        } => Some(*h),
        _ => None,
    });
    assert_eq!(small.next(), Some(16));
    assert_eq!(small.next(), None);
}

#[test]
fn retaining_a_head_also_keeps_its_repeated_backbone_when_it_fits() {
    use super::{Graph, Map};
    let empty = Span { start: 0, len: 0 };
    let arm = Span { start: 0, len: 128 };
    let graph = Graph {
        split_queries: false,
        maps: vec![
            Map {
                name: "image".into(),
                height: 32,
                pitch: 16,
                ops: vec![],
                inputs: vec![],
                axis: Axis::Whole,
            },
            conv(0, 16, 16, 2),
            conv(1, 16, 48, 1),
            conv(2, 48, 32, 1),
            conv(3, 32, 8, 1),
            conv(3, 32, 8, 1),
            Map {
                name: "shared".into(),
                height: 16,
                pitch: 32,
                inputs: vec![4, 5],
                axis: Axis::Same,
                ops: vec![Op::JoinedPointwise {
                    sources: [arm, arm, empty, empty],
                    channels: [8, 8, 0, 0],
                    upsample: 0,
                    spatial: [16, 1],
                    dst: empty,
                    weights: empty,
                    bias: empty,
                    shifts: empty,
                    lut: None,
                }],
            },
            conv(6, 32, 8, 1),
            conv(6, 32, 8, 1),
            conv(6, 32, 8, 1),
        ],
        outputs: vec![7, 8, 9],
    };
    // The 512-byte projection feeds two separately materialized arms.
    // The three heads also need the result of joining the arms.
    let limit = 1664;
    let plan = graph.keep_branches(limit).unwrap().unwrap();
    assert!(plan.peak <= limit);
    assert_eq!(plan.program.calls.len(), 9);
}

fn strip_copy(halo: u32) -> Program {
    let mut program = Program {
        names: vec!["image".into(), "result".into()],
        lives: vec![
            Lifetime {
                first: 0,
                last: 3,
                len: 64,
            },
            Lifetime {
                first: 0,
                last: 4,
                len: 64,
            },
        ],
        calls: Vec::new(),
    };
    let blank = Span { start: 0, len: 0 };
    for offset in (0u32..64).step_by(16) {
        let start = offset.saturating_sub(halo);
        program.emit(
            Op::PadCopy {
                src: blank,
                dst: blank,
                prefix: 0,
            },
            vec![View {
                id: 0,
                offset: start,
                len: offset + 16 - start,
            }],
            View {
                id: 1,
                offset,
                len: 16,
            },
        );
    }
    program.lives[1].last = program.calls.len();
    program
}

#[test]
fn equal_compute_prefers_fewer_input_bytes_even_with_more_calls() {
    let reads = |rows: &[(u32, u32)]| {
        let mut p = Program::default();
        p.lives.push(Lifetime {
            first: 0,
            last: 0,
            len: 64,
        });
        for &(offset, len) in rows {
            p.emit(
                Op::ReadInput {
                    dst: Span { start: 0, len: 0 },
                    offset,
                },
                vec![],
                View {
                    id: 0,
                    offset: 0,
                    len,
                },
            );
        }
        p.work()
    };
    let split = reads(&[(0, 16), (16, 32), (48, 16)]);
    let overlap = reads(&[(0, 48), (32, 32)]);
    assert!(reads(&[(0, 64)]) < split);
    assert!(split < overlap);
    assert_eq!(overlap, (0, 80, 2));
}

#[test]
fn reuse_consumed_rows_but_never_the_current_row_or_a_future_halo() {
    for (halo, bytes) in [(0, 80), (1, 96), (16, 96), (17, 112), (48, 128)] {
        let program = strip_copy(halo);
        let sections = Sections::new(&program);
        assert!(sections.place(&program, bytes - 1).is_none());
        let (peak, layout) = sections.place(&program, bytes).unwrap();
        assert_eq!(peak, bytes);
        assert!(layout.iter().all(|b| b.start % 16 == 0));

        let mut arena = vec![0u8; bytes as usize];
        let input = layout[0].start as usize;
        for i in 0..64 {
            arena[input + i] = i as u8;
        }
        for (_, views) in &program.calls {
            let src = views[0].span(&layout);
            let dst = views[1].span(&layout);
            assert!(src.start + src.len <= dst.start || dst.start + dst.len <= src.start);
            for i in 0..src.len {
                assert_eq!(arena[(src.start + i) as usize], (views[0].offset + i) as u8);
            }
            for i in 0..dst.len {
                arena[(dst.start + i) as usize] = !(views[1].offset + i) as u8;
            }
        }
        for i in 0..64 {
            assert_eq!(arena[layout[1].start as usize + i], !(i as u8));
        }
    }
}

#[test]
fn one_read_of_a_complete_input_prevents_early_reuse() {
    let mut program = strip_copy(0);
    program.calls[3].1[0] = View {
        id: 0,
        offset: 0,
        len: 64,
    };
    let sections = Sections::new(&program);
    assert!(sections.place(&program, 127).is_none());
    let (peak, layout) = sections.place(&program, 128).unwrap();
    let report = sections.report(&program, &layout, peak);
    assert_eq!(report["peak_live"], 128);
    assert_eq!(report["bands"]["buffers"][0]["count"], 1);
    assert_eq!(report["bands"]["buffers"][1]["count"], 4);
}

#[test]
fn nearest_neighbors_keep_the_global_phase_even_for_partial_repeats() {
    for k in 1..=5 {
        let height = 9 * k;
        for lo in 0..height {
            for hi in lo + 1..=height {
                let (input, output) = Axis::Repeat(k).window(Rows { lo, hi }, height);
                assert_eq!(input.lo, lo / k);
                assert_eq!(input.hi - 1, (hi - 1) / k);
                assert!(output.lo <= lo && hi <= output.hi && output.hi <= height);
                assert_eq!(input.len() * k, output.len());
                for y in lo..hi {
                    assert_eq!(input.lo + (y - output.lo) / k, y / k);
                }
            }
        }
    }
}

#[test]
fn joined_rows_retain_the_global_phase_for_each_source() {
    let height = 18;
    for mask in 1..16 {
        let axis = Axis::Joined2x(mask);
        for lo in 0..height {
            for hi in lo + 1..=height {
                let (rows, output) = axis.window(Rows { lo, hi }, height);
                assert!(output.lo <= lo && hi <= output.hi && output.hi <= height);
                for i in 0..4 {
                    let x = axis.operand(i, rows);
                    let scale = if mask & (1 << i) == 0 { 1 } else { 2 };
                    assert_eq!(x.len() * scale, output.len());
                    for y in lo..hi {
                        assert_eq!(x.lo + (y - output.lo) / scale, y / scale);
                    }
                }
            }
        }
    }
}

#[test]
fn channel_scales_must_repeat_within_every_row() {
    use super::Map;
    let span = |len| Span { start: 0, len };
    let map = |pitch, height| Map {
        name: String::new(),
        pitch,
        height,
        inputs: vec![],
        ops: vec![],
        axis: Axis::Whole,
    };
    for (pitch, height) in [(8, 1), (8, 2), (12, 1)] {
        let sources = [map(32, 6), map(pitch, height)];
        let product = Map {
            inputs: vec![0, 1],
            ops: vec![Op::Mul {
                left: span(192),
                right: span(pitch * height),
                dst: span(192),
                shift: 0,
            }],
            ..map(32, 6)
        };
        let axis = product.operand_axis(&sources);
        if (pitch, height) == (8, 1) {
            let axis = axis.unwrap();
            let rows = Rows { lo: 3, hi: 6 };
            assert_eq!(axis.operand(0, rows), rows);
            assert_eq!(axis.operand(1, rows), Rows { lo: 0, hi: 1 });
        } else {
            assert!(axis.is_none());
        }
    }
}

#[test]
fn every_window_preserves_stride_phase_and_taps_at_both_edges() {
    for input in 1..=17 {
        for kernel in 1..=7 {
            for pad in 0..kernel {
                if input + 2 * pad < kernel {
                    continue;
                }
                for stride in 1..=4 {
                    let axis = Axis::Window {
                        input,
                        kernel,
                        stride,
                        pad,
                    };
                    let height = (input + 2 * pad - kernel) / stride + 1;
                    for lo in 0..height {
                        for hi in lo + 1..=height {
                            let (x, y) = axis.window(Rows { lo, hi }, height);
                            assert!(x.lo < x.hi && x.hi <= input);
                            assert!(y.lo <= lo && hi <= y.hi && y.hi <= height);
                            let border = if x.lo + pad == y.lo * stride { 0 } else { pad };
                            assert_eq!(y.len(), (x.len() + 2 * border - kernel) / stride + 1);
                            for row in lo..hi {
                                for tap in 0..kernel {
                                    let global = (row * stride + tap)
                                        .checked_sub(pad)
                                        .filter(|&v| v < input);
                                    let local = ((row - y.lo) * stride + tap)
                                        .checked_sub(border)
                                        .filter(|&v| v < x.len())
                                        .map(|v| v + x.lo);
                                    assert_eq!(local, global);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn padded_windows_cover_every_real_row_but_never_read_padding() {
    for input in 1..=6 {
        for top in 0..=3 {
            let axis = Axis::Pad { input, top };
            let height = top + input + 5;
            for lo in 0..height {
                for hi in lo + 1..=height {
                    let (x, y) = axis.window(Rows { lo, hi }, height);
                    assert!(x.lo < x.hi && x.hi <= input);
                    assert!(y.lo <= lo && hi <= y.hi && y.hi <= height);
                    let offset = top + x.lo - y.lo;
                    assert!(offset + x.len() <= y.len());
                    for row in lo..hi {
                        let local = (row - y.lo)
                            .checked_sub(offset)
                            .filter(|&v| v < x.len())
                            .map(|v| v + x.lo);
                        assert_eq!(local, row.checked_sub(top).filter(|&v| v < input));
                    }
                }
            }
        }
    }
}

#[test]
fn frame_projection_and_per_channel_bias_reuse_one_band() {
    use super::super::{
        PlanMode, compile_graph,
        reader::{Attr, Tensor},
        test_graph::{graph, node, run},
    };
    use nomi::qgraph::Model;
    let (frames, ic, oc) = (29, 16, 66);
    for (dtype, width, weights_width) in [(3, 1, 1), (5, 2, 2), (5, 2, 1)] {
        let mut g = graph(
            &[1, frames, ic],
            vec![
                node(
                    "Gemm",
                    &["x", "w"],
                    "project",
                    &[("activation", Attr::Text("Linear".into()))],
                ),
                node("Add", &["project", "bias"], "scores", &[]),
            ],
            &["scores"],
        );
        if width == 2 {
            for v in g.vals.values_mut() {
                v.dtype = dtype;
            }
            for n in &mut g.nodes {
                n.attrs
                    .insert("quant_type".into(), Attr::Text("S16".into()));
            }
        }
        let weights = (0..ic * oc * weights_width)
            .map(|i| {
                if i % weights_width == 0 {
                    (i % 13) as u8
                } else {
                    0
                }
            })
            .collect::<Vec<_>>();
        let bias = (0..oc * width)
            .map(|i| (i * 5 + 101) as u8)
            .collect::<Vec<_>>();
        g.constants.insert(
            "w".into(),
            Tensor {
                dtype: if weights_width == 1 { 3 } else { 5 },
                raw: &weights,
                dims: vec![1, 1, ic, oc],
                exp: vec![-5],
            },
        );
        g.constants.insert(
            "bias".into(),
            Tensor {
                dtype,
                raw: &bias,
                dims: vec![oc],
                exp: vec![0],
            },
        );
        let input: Vec<_> = (0..frames * ic * width)
            .map(|i| (i * 37 + i / 5) as i8)
            .collect();
        for chip in ["s3", "p4"] {
            let full = compile_graph(g.clone(), chip, PlanMode::Full, None).unwrap();
            let full = Model::load(&full).unwrap();
            // An observable projection forbids updating the scores in place.
            let mut exported = g.clone();
            exported.outputs.push("project".into());
            let reference = compile_graph(exported, chip, PlanMode::Full, None).unwrap();
            let reference = Model::load(&reference).unwrap();
            assert!(full.arena_bytes() < reference.arena_bytes());
            assert_eq!(run(&full, &input)[0], run(&reference, &input)[0]);
            // Below one input plus one output, even an in-place bias is
            // insufficient. The planner can reuse rows as it consumes them.
            let cap = (frames * oc * width * 9 / 8) as u32;
            assert!(full.arena_bytes() > cap as usize);
            let packed = compile_graph(g.clone(), chip, PlanMode::Budget(cap), None).unwrap();
            let limited = Model::load(&packed).unwrap();
            assert!(limited.arena_bytes() <= cap as usize);
            assert!(limited.operations().count() > full.operations().count());
            assert_eq!(run(&limited, &input), run(&full, &input));
        }
    }
}
