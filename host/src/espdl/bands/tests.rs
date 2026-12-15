use super::{Axis, Rows};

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
