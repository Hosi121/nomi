//! Reuse the geometry of a clipped depthwise layer across channel blocks.
use super::{Projection, nomi_depth3_strip16};
use nomi::{qgraph::Depthwise3x3, quant::Rounding};

// The offsets point into the first 16-channel block. A 3x3 window clipped
// on one or two sides contains 2x3, 3x2 or 2x2 taps. Advance from the last
// tap in a row to the first tap below it, or to the next output's window.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Edge {
    input: u32,
    output: u32,
    pixels: u32,
    next_row: u32,
    next_window: u32,
    output_step: u32,
    weight: u8,
    rows: u8,
    columns: u8,
}

const _: () = {
    assert!(core::mem::size_of::<Edge>() == 28);
    assert!(core::mem::offset_of!(Edge, weight) == 24);
};

unsafe extern "C" {
    fn nomi_depth3_edges16(
        params: &Projection,
        x: *const i8,
        w: *const i8,
        y: *mut i8,
        first: *const Edge,
        end: *const Edge,
    );
}

#[inline(never)]
pub(super) fn run(layer: &Depthwise3x3<'_>, out: &mut [i8]) -> bool {
    let input = layer.input.as_ptr();
    let weights = layer.weights.as_ptr();
    let output_start = out.as_ptr().addr();
    if (input.addr() | weights.addr() | output_start) & 15 != 0 || out.is_empty() {
        return false;
    }
    let blocks = layer
        .bias
        .as_chunks::<16>()
        .0
        .iter()
        .zip(layer.shifts.as_chunks::<16>().0);
    #[cfg(target_arch = "riscv32")]
    if layer.rounding != Rounding::HalfEven {
        return false;
    }
    #[cfg(target_arch = "xtensa")]
    if layer.rounding != Rounding::HalfUp
        || !blocks.clone().all(|(bias, shifts)| {
            let s = shifts[0];
            (0..=19).contains(&s)
                && *shifts == [s; 16]
                && bias.iter().all(|&b| {
                    b.checked_add((1 << s) / 2)
                        .is_some_and(|v| v.unsigned_abs() <= 524287 - 9 * 16384)
                })
        })
    {
        return false;
    }

    let mut params = Projection {
        column: if layer.relu { Projection::RELU } else { 0 },
        ..Projection::default()
    };
    let mut edges = [Edge::default(); 8];
    let mut len = 0;
    let mut interior = None;
    if !layer.visit_first_block(out, |strip, dst, grid| {
        let x = strip.input.as_ptr().addr() - input.addr();
        let y = dst.as_ptr().addr() - output_start;
        if strip.rows == 3 && strip.columns == 3 {
            params.set_strip(&strip, dst, true);
            interior = Some((x, y, strip.pixels, Projection::row_steps(&strip, grid)));
            return;
        }
        debug_assert_eq!(grid.count, 1);
        debug_assert!((2..=3).contains(&strip.rows) && (2..=3).contains(&strip.columns));
        debug_assert!(strip.rows != 2 || strip.columns != 2 || strip.pixels == 1);
        let right = (strip.columns - 1) * strip.input_channels;
        let last = (strip.rows - 1) * strip.input_row_stride + right;
        edges[len] = Edge {
            input: x as u32,
            output: y as u32,
            pixels: strip.pixels as u32,
            next_row: (strip.input_row_stride - right) as u32,
            next_window: strip.input_pixel_stride.wrapping_sub(last) as u32,
            output_step: strip.output_pixel_stride as u32,
            weight: (strip.weights.as_ptr().addr() - weights.addr()) as u8,
            rows: strip.rows as u8,
            columns: strip.columns as u8,
        };
        len += 1;
    }) {
        return false;
    }

    let output = out.as_mut_ptr();
    params.channels = layer.bias.len() as u32;
    let range = edges[..len].as_ptr_range();
    for (block, (bias, shifts)) in blocks.enumerate() {
        params.set_scales(bias, shifts);
        let base = 16 * block;
        // Each checked pixel has all channels. The clipped taps exist at
        // the same offsets in every block of nine aligned weight vectors.
        // Neither kernel reads past the last visible tap.
        unsafe {
            let x = input.add(base);
            let w = weights.add(9 * base);
            let y = output.add(base);
            if let Some((dx, dy, pixels, steps)) = &interior {
                nomi_depth3_strip16(&params, x.add(*dx), w, y.add(*dy), *pixels, steps.as_ptr());
            }
            if len > 0 {
                nomi_depth3_edges16(&params, x, w, y, range.start, range.end);
            }
        }
    }
    true
}
