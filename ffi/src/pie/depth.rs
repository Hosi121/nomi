//! Reuse the geometry of a clipped depthwise layer across channel blocks.
use super::{Projection, nomi_depth_rows16, nomi_depth3_strip16};
use nomi::{qgraph::Depthwise3x3, quant::Rounding};

// Byte offsets refer to the first sixteen channels. The weight offset and
// row stride are both smaller than a single 144-byte filter block.
#[derive(Clone, Copy, Default)]
struct Run {
    input: usize,
    output: usize,
    pixels: usize,
    input_row_stride: u32,
    input_step: u32,
    output_gap: u32,
    weight: u8,
    weight_row_stride: u8,
    rows: u8,
    columns: u8,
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
    // At most four edges, four corners and a single interior rectangle.
    let mut runs = [Run::default(); 9];
    let mut len = 0;
    let mut steps = [0; 3];
    if !layer.visit_first_block(out, |strip, dst, grid| {
        params.set_strip(&strip, dst, true);
        if strip.rows == 3 && strip.columns == 3 {
            steps = Projection::row_steps(&strip, grid);
        } else {
            debug_assert_eq!(grid.count, 1);
            params.advance_depth_rows();
        }
        runs[len] = Run {
            input: strip.input.as_ptr().addr() - input.addr(),
            output: dst.as_ptr().addr() - output_start,
            pixels: strip.pixels,
            input_row_stride: params.input_row_stride,
            input_step: params.input_step,
            output_gap: params.output_gap,
            weight: (strip.weights.as_ptr().addr() - weights.addr()) as u8,
            weight_row_stride: params.weight_row_stride as u8,
            rows: strip.rows as u8,
            columns: strip.columns as u8,
        };
        len += 1;
    }) {
        return false;
    }

    let output = out.as_mut_ptr();
    for (block, (bias, shifts)) in blocks.enumerate() {
        params.set_scales(bias, shifts);
        let base = 16 * block;
        for run in &runs[..len] {
            params.rows = run.rows.into();
            params.tiles = run.columns.into();
            params.input_row_stride = run.input_row_stride;
            params.weight_row_stride = run.weight_row_stride.into();
            params.input_step = run.input_step;
            params.output_gap = run.output_gap;
            // Each checked pixel has all channels. The same clipped taps
            // exist in every block of nine aligned weight vectors. Neither
            // counted kernel accesses a pixel beyond its last live lane.
            unsafe {
                let x = input.add(run.input + base);
                let w = weights.add(usize::from(run.weight) + 9 * base);
                let y = output.add(run.output + base);
                if run.rows == 3 && run.columns == 3 {
                    nomi_depth3_strip16(&params, x, w, y, run.pixels, steps.as_ptr());
                } else {
                    nomi_depth_rows16(&params, x, w, y, run.pixels);
                }
            }
        }
    }
    true
}
