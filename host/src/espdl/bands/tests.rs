use super::{Axis, Lifetime, Op, Program, Rows, Sections, Span, View};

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
