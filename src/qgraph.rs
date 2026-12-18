//! Compact symmetric INT8 execution plans. Activations use the layout of the
//! exported ESP-DL graph. Convolutions operate on NHWC and blocked weights.
#[cfg(feature = "espdl-transformer")]
pub mod attention;
mod block;
#[cfg(feature = "espdl-transformer")]
pub mod detector;
mod expand;
pub use expand::MAX_PREFIX_BYTES;
mod rows;
#[cfg(feature = "espdl-transformer")]
pub mod tensor;
#[cfg(feature = "espdl-transformer")]
pub mod transformer;
mod transpose;
pub mod wide;
pub use block::{
    ChannelBlock, ConvBlock, ConvStrip, Depthwise3x3, Depthwise16, GatheredBlock, JoinedBlock,
    LaneBounds, PATCH_CAPACITY, PointwiseBand, RangeCache, RgbStrip, SmallStrip, StripRows,
    pack_s3_bias, rounded_bias,
};
pub use rows::{RowExecutor, RowWork, Serial};

#[cfg(all(
    feature = "espdl-transformer",
    not(all(feature = "esp32p4-fp", target_arch = "riscv32"))
))]
use libm::sqrtf;
#[cfg(all(
    feature = "espdl-transformer",
    feature = "esp32p4-fp",
    target_arch = "riscv32"
))]
use nomi_esp_kernels::sqrtf;

use crate::{
    Error, Image,
    conv::Conv2d,
    graph::{Span, separate},
    quant::{Requant, Rounding},
};
use serde::{Deserialize, Serialize};
pub const MAGIC: &[u8; 8] = b"NOMIQ801";
/// In a reader plan the input start word stores the extent in the external source.
pub const STREAM_INPUT: u32 = 4;
/// External tensor descriptors encode their element width in the upper 16 bits.
pub const TYPED_IO: u32 = 8;
/// The arena contains persistent temporal history. Old readers reject this bit.
pub const STATEFUL: u32 = 16;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Op {
    Conv {
        src: Span,
        dst: Span,
        weights: Span,
        bias: Span,
        shifts: Span,
        hwc: [u32; 3],
        kernel: [u32; 2],
        stride: [u32; 2],
        pad: [u32; 2],
        groups: u32,
        lut: Option<Span>,
    },
    Lut {
        src: Span,
        dst: Span,
        table: Span,
    },
    Add {
        left: Span,
        right: Span,
        dst: Span,
    },
    /// Map dense intervals along an arbitrary permutation or slice. Strides use elements.
    Copy {
        src: Span,
        dst: Span,
        dims: [u32; 5],
        read: [u32; 5],
        write: [u32; 5],
        from: u32,
        to: u32,
    },
    Pool {
        src: Span,
        dst: Span,
        hwc: [u32; 3],
        kernel: [u32; 2],
        stride: [u32; 2],
        pad: [u32; 2],
    },
    Upsample2x {
        src: Span,
        dst: Span,
        hwc: [u32; 3],
    },
    MatMul {
        left: Span,
        right: Span,
        dst: Span,
        m: u32,
        k: u32,
        n: u32,
        shift: i8,
        packed: bool,
    },
    Softmax {
        src: Span,
        dst: Span,
        width: u32,
        exp_table: Span,
        inv_output_scale: f32,
    },
    /// Fuse up to four NHWC channel ranges into a single pointwise dot product.
    /// Each bit in upsample selects 2x nearest sampling for that operand.
    JoinedPointwise {
        sources: [Span; 4],
        channels: [u32; 4],
        upsample: u8,
        spatial: [u32; 2],
        dst: Span,
        weights: Span,
        bias: Span,
        shifts: Span,
        lut: Option<Span>,
    },
    /// Gather a small receptive field into one aligned vector tile.
    AlignedConv {
        src: Span,
        dst: Span,
        weights: Span,
        bias: Span,
        shifts: Span,
        hwc: [u32; 3],
        kernel: [u32; 2],
        stride: [u32; 2],
        pad: [u32; 2],
        groups: u32,
        lut: Option<Span>,
    },
    /// Copy a contiguous source into a zero-padded destination band.
    PadCopy {
        src: Span,
        dst: Span,
        prefix: u32,
    },
    /// Read a contiguous NHWC input band. Adjacent bands can request a halo twice.
    ReadInput {
        dst: Span,
        offset: u32,
    },
    GlobalAverage {
        src: Span,
        dst: Span,
        factor: f32,
    },
    PRelu {
        src: Span,
        dst: Span,
        alpha: Span,
        positive: i8,
        negative: i8,
    },
    Fill {
        dst: Span,
        value: i8,
    },
    Mul {
        left: Span,
        right: Span,
        dst: Span,
        shift: i8,
    },
    AveragePool {
        src: Span,
        dst: Span,
        hwc: [u32; 3],
        kernel: [u32; 2],
        stride: [u32; 2],
        factor: f32,
    },
    AddConstant {
        src: Span,
        dst: Span,
        values: Span,
    },
    UpsampleNearest {
        src: Span,
        dst: Span,
        hwc: [u32; 3],
        factor: u8,
    },
    Wide(wide::WideOp),
    #[cfg(feature = "espdl-transformer")]
    Transformer(transformer::TransformerOp),
    #[cfg(feature = "espdl-transformer")]
    Attention(attention::Attention),
    #[cfg(feature = "espdl-transformer")]
    Tensor(tensor::TensorOp),
    #[cfg(feature = "espdl-transformer")]
    Detector(detector::DetectorOp),
    /// Self-attention with V stored as [heads, width / lanes, tokens, lanes].
    /// A vector holds 16 INT8 or 8 INT16 channels.
    #[cfg(feature = "espdl-transformer")]
    BlockedAttention(attention::Attention),
    /// As BlockedAttention, with every complete group of 16 keys also
    /// transposed into a dense filter. Remaining keys stay row-major.
    #[cfg(feature = "espdl-transformer")]
    BlockedKeyValueAttention(attention::Attention),
}

fn product(shape: &[usize]) -> Result<usize, Error> {
    shape.iter().try_fold(1usize, |n, &v| {
        if v == 0 {
            Err(Error::InvalidShape)
        } else {
            n.checked_mul(v).ok_or(Error::SizeOverflow)
        }
    })
}
fn as_i8(bytes: &[u8]) -> &[i8] {
    bytemuck::cast_slice(bytes)
}
fn copy_bounds(
    dims: &[usize; 5],
    strides: &[usize; 5],
    start: usize,
    len: usize,
) -> Result<(), Error> {
    let mut last = start;
    for (&d, &s) in dims.iter().zip(strides) {
        if d == 0 {
            return Err(Error::InvalidShape);
        }
        last = last
            .checked_add((d - 1).checked_mul(s).ok_or(Error::SizeOverflow)?)
            .ok_or(Error::SizeOverflow)?;
    }
    if last >= len {
        Err(Error::Length)
    } else {
        Ok(())
    }
}

fn strided_copy(
    input: &[i8],
    out: &mut [i8],
    dims: [usize; 5],
    read: [usize; 5],
    write: [usize; 5],
    from: usize,
    to: usize,
) -> Result<(), Error> {
    copy_bounds(&dims, &read, from, input.len())?;
    copy_bounds(&dims, &write, to, out.len())?;
    if let Some(shape) = transpose::shape(&dims, &read, &write)
        && transpose::copy(&input[from..], &mut out[to..], shape)
    {
        return Ok(());
    }
    for a in 0..dims[0] {
        for b in 0..dims[1] {
            for c in 0..dims[2] {
                for d in 0..dims[3] {
                    let r = from + a * read[0] + b * read[1] + c * read[2] + d * read[3];
                    let w = to + a * write[0] + b * write[1] + c * write[2] + d * write[3];
                    if read[4] == 1 && write[4] == 1 {
                        out[w..w + dims[4]].copy_from_slice(&input[r..r + dims[4]]);
                    } else {
                        for e in 0..dims[4] {
                            out[w + e * write[4]] = input[r + e * read[4]];
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[repr(align(16))]
#[derive(Clone, Copy)]
struct Aligned<T>(T);

struct OutputScales {
    shifts: Aligned<[i8; 16]>,
    rounding: Rounding,
    right_only: bool,
    uniform_half_up: Option<u8>,
}

impl OutputScales {
    fn uniform(shift: i8, rounding: Rounding) -> Self {
        Self {
            shifts: Aligned([shift; 16]),
            rounding,
            right_only: shift >= 0,
            uniform_half_up: (rounding == Rounding::HalfUp && shift > 0)
                .then_some((shift - 1) as u8),
        }
    }
}

fn scales(
    biases: &[i32],
    shifts: &[i8],
    taps: usize,
    rounding: Rounding,
) -> Result<OutputScales, Error> {
    // Each tap contributes at most 128² to an INT8 dot. All lanes
    // share the tap count. Keep the check in one native word even on RV32.
    if taps > i32::MAX as usize / 16384 {
        return Err(Error::InvalidQuantization);
    }
    let headroom = i32::MAX as u32 - taps as u32 * 16384;
    if taps != 0 && biases.iter().any(|b| b.unsigned_abs() > headroom) {
        return Err(Error::InvalidQuantization);
    }
    let values = if biases.len() == 16 {
        *shifts.first_chunk::<16>().unwrap()
    } else {
        let mut tail = [shifts[0]; 16];
        tail[..biases.len()].copy_from_slice(&shifts[..biases.len()]);
        tail
    };
    // The usual right shifts occupy only the low five bits of each
    // byte. Validate four at a time and keep signed shifts on the general path.
    let words: [u32; 4] = bytemuck::cast(values);
    let bits = words[0] | words[1] | words[2] | words[3];
    if bits & 0xe0e0_e0e0 != 0 {
        for &shift in &values[..biases.len()] {
            Requant::new(shift, rounding)?;
        }
    }
    let first = values[0];
    let uniform_half_up = (rounding == Rounding::HalfUp
        && first > 0
        && words == [u32::from_ne_bytes([first as u8; 4]); 4])
        .then_some((first - 1) as u8);
    Ok(OutputScales {
        right_only: bits & 0x8080_8080 == 0,
        uniform_half_up,
        shifts: Aligned(values),
        rounding,
    })
}

/// Compact signed-index lookup, or one byte column of a shared word bank.
/// In the latter each of the 256 words can hold four different activations.
#[derive(Clone, Copy)]
pub struct Lookup<'a>(LookupLayout<'a>);

#[derive(Clone, Copy)]
enum LookupLayout<'a> {
    Relu,
    Compact(&'a [u8; 256]),
    Interleaved { bank: &'a [u8; 1024], column: u8 },
}

impl<'a> Lookup<'a> {
    /// A parameter-free rectifier in a quantized model's lookup descriptor.
    pub const RELU: Span = Span { start: 0, len: 0 };

    pub fn is_relu(self) -> bool {
        matches!(self.0, LookupLayout::Relu)
    }

    fn load(data: &'a [u8], span: Span) -> Result<Self, Error> {
        match span.len {
            0 if span == Self::RELU => Ok(Self(LookupLayout::Relu)),
            256 => Ok(Self(LookupLayout::Compact(
                span.read(data)?.try_into().map_err(|_| Error::Length)?,
            ))),
            1021 => {
                let column = (span.start % 4) as u8;
                let group = Span {
                    start: span.start - u32::from(column),
                    len: 1024,
                };
                Ok(Self(LookupLayout::Interleaved {
                    bank: group.read(data)?.try_into().map_err(|_| Error::Length)?,
                    column,
                }))
            }
            _ => Err(Error::Length),
        }
    }
    /// Contiguous entries in signed input order, from -128 through 127.
    pub fn compact(self) -> Option<&'a [u8; 256]> {
        match self.0 {
            LookupLayout::Compact(table) => Some(table),
            _ => None,
        }
    }

    /// A word for each unsigned index, with the selected column in 0..4.
    pub fn word_bank(self) -> Option<(&'a [u8; 1024], u8)> {
        match self.0 {
            LookupLayout::Interleaved { bank, column } => Some((bank, column)),
            _ => None,
        }
    }

    #[inline]
    pub fn apply(self, x: i8) -> i8 {
        match self.0 {
            LookupLayout::Relu => x.max(0),
            LookupLayout::Compact(table) => table[usize::from(x as u8 ^ 128)] as i8,
            LookupLayout::Interleaved { bank, column } => {
                bank[4 * usize::from(x as u8) + usize::from(column)] as i8
            }
        }
    }
}

/// Contiguous pixels for a dense 1×1 layer. Each input vector feeds
/// all sixteen-lane filter blocks, sharing one stride and lookup table.
pub struct PointwiseLayer<'a> {
    pub input: &'a [i8],
    pub input_channels: usize,
    pub weights: &'a [i8],
    /// For half-up, each 16-word bias block ends with an additional
    /// u32::MAX word certifying every signed input. Half-even has no suffix.
    pub bias: &'a [i32],
    pub shifts: &'a [i8],
    pub rounding: Rounding,
    pub lut: Option<Lookup<'a>>,
}

/// A contiguous band of depthwise output pixels with one shared tap pitch.
/// Each tap is one vector for every complete group of sixteen channels.
pub struct DepthwiseLine<'a> {
    pub input: &'a [i8],
    pub weights: &'a [i8],
    pub bias: &'a [i32],
    pub shifts: &'a [i8],
    pub rounding: Rounding,
    pub relu: bool,
    pub taps: usize,
    pub pitch: usize,
}

/// Integer reductions over two adjacent NHWC pixels per input row.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AveragePair {
    /// Four signed bytes scaled by 1/4.
    Quarter,
    /// Six signed bytes scaled by 1/3.
    Third,
    /// Six little-endian signed halfwords scaled by 1/3.
    Third16,
}

impl AveragePair {
    pub fn rows(self) -> usize {
        if self == Self::Quarter { 2 } else { 3 }
    }
}

/// A row of complete, non-overlapping two-column windows. All lengths
/// including channel and row pitches are in bytes for both sample widths.
#[derive(Clone, Copy)]
pub struct AverageStrip<'a> {
    pub input: &'a [i8],
    pub pitch: usize,
    pub pixel: usize,
    pub kind: AveragePair,
    pub rounding: Rounding,
}

impl AverageStrip<'_> {
    // A worker can start or finish partway through a row. Never join two
    // rows even when the input happens to have an even width.
    fn reduce(
        self,
        backend: &impl BlockKernel,
        mut pos: usize,
        width: usize,
        stride_y: usize,
        mut out: &mut [i8],
    ) -> bool {
        let extra = (self.kind.rows() - 1) * self.pitch;
        while !out.is_empty() {
            let x = pos % width;
            let from = pos / width * stride_y * self.pitch + 2 * x * self.pixel;
            let (row, rest) = out.split_at_mut(out.len().min((width - x) * self.pixel));
            let strip = Self {
                input: &self.input[from..][..extra + 2 * row.len()],
                ..self
            };
            if !backend.average_strip(strip, row) {
                return false;
            }
            pos += row.len() / self.pixel;
            out = rest;
        }
        true
    }
}

/// Optional 16-output NHWC multiply-accumulate implementation. The weights
/// contain one 16-element row per input. Return false without changing sums
/// to select the portable implementation.
pub trait BlockKernel {
    fn accumulate(&self, sums: &mut [i32; 16], x: &[i8], weights: &[i8]) -> bool;
    /// Softmax over complete rows. Preserve the scalar order of the FP32
    /// sum and rescaling. Decline before writing for unsupported tables.
    fn softmax(
        &self,
        _src: &[i8],
        _out: &mut [i8],
        _width: usize,
        _table: &[f32; 256],
        _scale: f32,
        _rounding: Rounding,
    ) -> bool {
        false
    }
    /// Apply a prepared lookup table to a contiguous signed activation.
    fn lookup(&self, _table: Lookup<'_>, _x: &[i8], _out: &mut [i8]) -> bool {
        false
    }
    /// Transform rounded bytes in place. Decline before changing any byte.
    fn lookup_in_place(&self, _table: Lookup<'_>, _values: &mut [i8]) -> bool {
        false
    }
    /// Request a single contiguous lookup after all channel blocks are written.
    /// Blocks then receive no table. If `lookup_in_place` declines, the
    /// executor applies the table to the saturated bytes itself.
    fn prefer_band_lookup(&self, _table: Lookup<'_>, _values: &[i8]) -> bool {
        false
    }
    /// Apply a signed halfword lookup to a band. The parameter bank and
    /// table extent let vector backends validate complete gather loads.
    fn lookup16(
        &self,
        _bank: &[u8],
        _table: Span,
        _input: &[u8],
        _out: &mut [i8],
        _round: Rounding,
    ) -> bool {
        false
    }
    /// Interleave equal-width channel intervals from two NHWC byte tensors.
    /// Input rows have `stride` bytes. Output rows have `pairs * 2` bytes.
    fn interleave(
        &self,
        _left: &[u8],
        _right: &[u8],
        _out: &mut [i8],
        _layout: [usize; 3],
    ) -> bool {
        false
    }
    /// Copy equal-width channel rows between disjoint tensors with byte strides.
    fn copy_rows(
        &self,
        _input: &[i8],
        _out: &mut [i8],
        _rows: usize,
        _width: usize,
        _strides: [usize; 2],
    ) -> bool {
        false
    }
    /// Saturating signed byte addition. Return false before writing to fall back.
    fn add(&self, _left: &[i8], _right: &[i8], _out: &mut [i8]) -> bool {
        false
    }
    /// Add one row of signed, saturating biases to its destination. Return
    /// the byte range updated in place. Wide rows contain LE halfwords.
    fn add_bias_in_place(
        &self,
        _row: &mut [i8],
        _bias: &[i8],
        _wide: bool,
    ) -> Option<core::ops::Range<usize>> {
        None
    }
    /// Saturating signed little-endian halfword addition or subtraction.
    /// Return the number of complete bytes consumed from all three slices.
    fn add_sub16(&self, _left: &[u8], _right: &[u8], _out: &mut [u8], _subtract: bool) -> usize {
        0
    }
    /// Multiply signed halfwords, rounding the shifted product once to nearest even.
    fn mul16(&self, _left: &[u8], _right: &[u8], _out: &mut [u8], _shift: u8) -> bool {
        false
    }
    /// Requantize a band of signed samples using the model rounding mode.
    /// Widths give the input and output element sizes in bytes.
    fn requantize_band(
        &self,
        _input: &[u8],
        _out: &mut [i8],
        _widths: [usize; 2],
        _shift: i8,
        _round: Rounding,
    ) -> bool {
        false
    }
    /// Sum sixteen adjacent channels across pixels. The slice ends immediately
    /// after the final sixteen lanes. Return false to use the scalar reduction.
    fn sum_channels(&self, _input: &[i8], _stride: usize, _sums: &mut [i32; 16]) -> bool {
        false
    }
    /// Sum rounded squared deviations of signed bytes widened by eight
    /// bits. Subtract the supplied LE halfword centers with saturation,
    /// square each difference and round to nearest even before summing.
    fn sum_centered_squares(
        &self,
        _input: &[i8],
        _stride: usize,
        _centers: &[u8],
        _shift: u8,
        _sums: &mut [i32; 16],
    ) -> bool {
        false
    }
    /// Sum eight adjacent signed halfwords across pixels, with stride in bytes.
    /// The slice ends after the final group. No rounding or scaling is applied.
    fn sum_channels16(&self, _input: &[u8], _stride: usize, _sums: &mut [i64; 8]) -> bool {
        false
    }
    /// Merge a row of signed maxima. Return false before writing to fall back.
    fn max_assign(&self, _out: &mut [i8], _input: &[i8]) -> bool {
        false
    }
    /// Compute a row of complete square max-pool windows at horizontal stride
    /// two. Input ends at the last live channel of the last tap. Pitch is in
    /// bytes. Decline before writing to use the clipped reference loop.
    fn max_pool_strip(
        &self,
        _input: &[i8],
        _out: &mut [i8],
        _pitch: usize,
        _channels: usize,
        _kernel: usize,
    ) -> bool {
        false
    }
    /// Average an entire row strip with target rounding. Decline before
    /// writing to fall back to the portable implementation.
    fn average_strip(&self, _strip: AverageStrip<'_>, _out: &mut [i8]) -> bool {
        false
    }
    /// One signed INT16 pointwise channel, including its final requantization.
    /// The destination ends after the last sample. Decline before writing.
    fn pointwise16(&self, _channel: &wide::Pointwise16<'_>, _out: &mut [u8]) -> bool {
        false
    }
    /// Eight adjacent INT16 outputs with a complete vector of weights per tap.
    fn projection16(&self, _block: &wide::Projection16<'_>, _out: &mut [u8]) -> bool {
        false
    }
    /// All complete groups of eight INT16 filters over one contiguous band.
    /// The caller writes any remaining output channels separately.
    fn pointwise_layer16(&self, _layer: &wide::PointwiseLayer16<'_>, _out: &mut [u8]) -> bool {
        false
    }
    /// Signed INT16 depthwise convolution with up to nine taps per channel.
    /// Decline before writing any pixels.
    fn depthwise16(&self, _band: &Depthwise16<'_>, _out: &mut [i8]) -> bool {
        false
    }
    /// Exact dot product of two contiguous rows of signed
    /// little-endian samples in an unblocked filter.
    fn wide_dot(&self, _input: &[u8], _weights: &[u8], _widths: [usize; 2]) -> Option<i64> {
        None
    }
    /// Clamp a band of signed little-endian halfwords. Decline before writing.
    #[cfg(feature = "espdl-transformer")]
    fn clip16(&self, _input: &[u8], _out: &mut [u8], _low: i16, _high: i16) -> bool {
        false
    }
    /// Sum signed rows times scalar coefficients, then shift once with
    /// nearest-even rounding and saturate to INT8. Decline before writing.
    #[cfg(feature = "espdl-transformer")]
    fn mix_i8(&self, _rows: &[(&[i8], i8)], _shift: u8, _out: &mut [i8]) -> bool {
        false
    }
    /// Four exact Q6 interpolation coefficients, with one final rounding.
    #[cfg(feature = "espdl-transformer")]
    fn bilinear_i8(&self, rows: &[(&[i8], i8); 4], round: Rounding, out: &mut [i8]) -> bool {
        round == Rounding::HalfEven && self.mix_i8(rows, 6, out)
    }
    /// Evaluate four Q8 interpolation weights with no intermediate rounding.
    #[cfg(feature = "espdl-transformer")]
    fn bilinear_q8(&self, _rows: &[(&[i8], u8); 4], _round: Rounding, _out: &mut [i8]) -> bool {
        false
    }
    /// Return the exact sum and sum of squares of a signed INT8 or INT16 row.
    #[cfg(feature = "espdl-transformer")]
    fn row_moments(&self, _row: &[i8], _wide: bool) -> Option<(i32, i64)> {
        None
    }
    /// Request one shared table of scaled LayerNorm gains and biases.
    #[cfg(feature = "espdl-transformer")]
    fn uses_scaled_norm(&self) -> bool {
        false
    }
    /// Apply a prepared affine transform with separate FP32 operations
    /// and half-even rounding. Return false without writing to decline.
    #[cfg(feature = "espdl-transformer")]
    fn normalize_scaled(
        &self,
        _row: &[i8],
        _affine: &transformer::ScaledNorm<'_>,
        _out: &mut [i8],
        _stats: [f32; 2],
    ) -> bool {
        false
    }
    /// Apply a layer normalization row using [mean, norm, gain scale, bias scale].
    /// Keep FP32 products and sums separate. Round to nearest even, mapping NaN to zero.
    #[cfg(feature = "espdl-transformer")]
    fn normalize_row(
        &self,
        _row: &[i8],
        _gain: &[u8],
        _bias: &[u8],
        _out: &mut [i8],
        _wide: bool,
        _params: [f32; 4],
    ) -> bool {
        false
    }
    /// As for `normalize_row`, using floor(value + 0.5) at the final store.
    #[cfg(feature = "espdl-transformer")]
    fn normalize_row_half_up(
        &self,
        _row: &[i8],
        _gain: &[u8],
        _bias: &[u8],
        _out: &mut [i8],
        _wide: bool,
        _params: [f32; 4],
    ) -> bool {
        false
    }
    /// Rotate a split INT8 row using signed INT16 cosines and sines.
    /// Round both products together to nearest even, then saturate.
    #[cfg(feature = "espdl-transformer")]
    fn rotary_row(
        &self,
        _input: &[i8],
        _cos: &[u8],
        _sin: &[u8],
        _out: &mut [i8],
        _shift: u8,
    ) -> bool {
        false
    }
    /// Dot one query with a tile of keys. INT8 returns raw dots. INT16
    /// divides by the next power of two of the head width, rounding ties
    /// to even. Decline before writing if the tile is unsupported.
    #[cfg(feature = "espdl-transformer")]
    fn attention_dots(&self, _query: &[i8], _keys: &[i8], _wide: bool, _dots: &mut [i32]) -> bool {
        false
    }
    /// Round the INT16 dots, scale them into FP32 score bits and return
    /// the maximum including the previous peak. On None leave scores intact.
    #[cfg(feature = "espdl-transformer")]
    fn attention_scores16(
        &self,
        _q: &[i8],
        _keys: &[i8],
        _scores: &mut [i32],
        _scale: f32,
        _peak: f32,
    ) -> Option<f32> {
        None
    }
    /// Scale rounded INT16 attention dots into FP32 score bits in place
    /// and return the maximum including the peak of previous tiles.
    /// On None leave the dots unchanged.
    #[cfg(feature = "espdl-transformer")]
    fn attention_logits(&self, _dots: &mut [i32], _scale: f32, _previous: f32) -> Option<f32> {
        None
    }
    /// Process the four queries in key-panel order, sharing only the
    /// temporary vectors. Groups that decline are replayed one row at a time.
    #[cfg(feature = "espdl-transformer")]
    fn attention_group(&self, _group: &mut attention::ByteGroup<'_>) -> bool {
        false
    }

    /// Write each blocked key panel's 64 signed maxima followed by the
    /// 64 minima. The first panel has no previous peak, so it is excluded.
    /// Return false to run without skipping dot products.
    #[cfg(feature = "espdl-transformer")]
    fn attention_bounds(&self, _keys: &[[i8; 4096]], _boxes: &mut [[i8; 128]]) -> bool {
        false
    }
    /// Accumulate every full 64-key panel of a fresh query, calling
    /// `advance` once per panel before adding its weighted values.
    /// Return false without changing the accumulator to decline the row.
    #[cfg(feature = "espdl-transformer")]
    fn attention_panels(&self, _panels: &mut attention::BytePanels<'_>) -> bool {
        false
    }
    /// Multiply a row by consecutive groups of 16 filters. Each group
    /// starts at a byte multiple of `stride`. Replace or add to sums,
    /// or decline without modifying them.
    #[cfg(feature = "espdl-transformer")]
    fn attention_project(
        &self,
        _x: &[i8],
        _weights: &[i8],
        _stride: usize,
        _sums: &mut [i32],
        _add: bool,
    ) -> bool {
        false
    }
    /// Return the updated peak and sum of the unsigned byte factors.
    /// The lookup is constant from index 255 onwards. Leave any
    /// unsupported tile to the portable 512-entry path.
    #[cfg(feature = "espdl-transformer")]
    fn attention_scores(
        &self,
        _dots: &[i32],
        _previous: i32,
        _shift: u8,
        _scores: &[u32; 256],
        _factors: &mut [i8],
    ) -> Option<(i32, u32)> {
        None
    }
    /// As above, with a precomputed distance in raw dot-product units
    /// beyond which all scores are zero. When the returned subtotal
    /// is zero, the caller does not read the factor buffer.
    #[cfg(feature = "espdl-transformer")]
    fn attention_scores_sparse(
        &self,
        dots: &[i32],
        previous: i32,
        shift: u8,
        scores: &[u32; 256],
        factors: &mut [i8],
        _zero_distance: u32,
    ) -> Option<(i32, u32)> {
        self.attention_scores(dots, previous, shift, scores, factors)
    }
    /// Rescale a running signed attention row in FP32 and truncate toward zero.
    /// Return false without changing the row to use the portable conversion.
    #[cfg(feature = "espdl-transformer")]
    fn attention_rescale(&self, _acc: &mut [i32], _scale: f32) -> bool {
        false
    }
    /// Add a weighted sum of complete row-major value vectors to an attention row.
    #[cfg(feature = "espdl-transformer")]
    fn weighted_sum(&self, _acc: &mut [i32], _factors: &[i8], _values: &[i8]) -> bool {
        false
    }
    /// Fill one fresh attention subtotal from signed INT16 rows and exact
    /// nonnegative coefficients. Decline before writing any subtotal.
    #[cfg(feature = "espdl-transformer")]
    fn weighted_sum16(&self, _totals: &mut [i64], _factors: &[u32], _values: &[i8]) -> bool {
        false
    }
    /// As weighted_sum16, with eight consecutive channels per vector and
    /// the next group of eight channels a full head's token count away.
    #[cfg(feature = "espdl-transformer")]
    fn weighted_blocks16(
        &self,
        _totals: &mut [i64],
        _factors: &[u32],
        _values: &[i8],
        _block_bytes: usize,
    ) -> bool {
        false
    }
    /// Signed elementwise multiplication with repeating channel factors.
    /// PReLU supplies a distinct shift for unscaled nonnegative inputs.
    fn scale_channels(
        &self,
        _input: &[i8],
        _factors: &[i8],
        _out: &mut [i8],
        _shift: i8,
        _positive: Option<i8>,
        _rounding: Rounding,
    ) -> bool {
        false
    }
    /// Offer a complete layer with right shifts and INT32
    /// headroom validated. Decline before writing any output.
    fn pointwise_layer(&self, _layer: &PointwiseLayer<'_>, _out: &mut [i8]) -> bool {
        false
    }
    /// Half-even 1×1 filters ending in a partial group. Write only the
    /// complete groups, leaving the last 1..15 channels of each pixel to
    /// the caller. The full shift slice gives the output pitch in bytes.
    fn pointwise_prefix(&self, _layer: &PointwiseLayer<'_>, _out: &mut [i8]) -> bool {
        false
    }
    /// Offer all complete channel blocks of a temporal depthwise layer.
    fn depthwise_line(&self, _layer: &DepthwiseLine<'_>, _out: &mut [i8]) -> bool {
        false
    }
    /// Offer a whole depthwise band with right shifts and INT32 headroom
    /// validated. Decline before writing to use the per-block path.
    fn depthwise_3x3(&self, _layer: &Depthwise3x3<'_>, _out: &mut [i8]) -> bool {
        false
    }
    /// Run a complete 16-channel block when the target can fuse its convolution
    /// and requantization. Return false before modifying any output to fall back.
    fn convolve(&self, _block: &ConvBlock<'_>, _out: &mut [i8]) -> bool {
        false
    }
    /// Pointwise or depthwise convolution with an eight-channel tail. The
    /// last block has only eight weights per tap. Only visit its live lanes
    /// via visit_partial_strips. Return false before writing to fall back.
    fn convolve_partial(&self, _block: &ConvBlock<'_>, _out: &mut [i8]) -> bool {
        false
    }
    /// Dense rows with sixteen weights per tap but possibly fewer live outputs.
    fn padded_windows(&self, _block: &ConvBlock<'_>, _out: &mut [i8]) -> bool {
        false
    }
    /// Project one small, padded receptive field per output pixel.
    fn gathered(&self, _block: &GatheredBlock<'_>, _out: &mut [i8]) -> bool {
        false
    }

    /// Project multiple aligned NHWC sources without materializing their concatenation.
    fn joined_pointwise(&self, _block: &JoinedBlock<'_>, _out: &mut [i8]) -> bool {
        false
    }

    /// Reuse a low-resolution projection for each exact 2x2 nearest block.
    fn joined_nearest(
        &self,
        _block: &JoinedBlock<'_>,
        _low: usize,
        _width: usize,
        _out: &mut [i8],
    ) -> bool {
        false
    }

    /// Requantize 16 sums with validated shifts in 0..=31. Return false
    /// without modifying it for unsupported alignments, shifts or tie modes.
    fn requantize(
        &self,
        _sums: &[i32; 16],
        _shifts: &[i8; 16],
        _rounding: Rounding,
        _out: &mut [i8; 16],
    ) -> bool {
        false
    }
    /// Number of consecutive 16-tap tiles that fit in each lane. Implementations
    /// may use a weight-dependent bound for narrow hardware accumulators.
    fn tile_limit(&self, _weights: &[i8]) -> usize {
        1
    }
    /// A bound shared by all filters of a single-pixel dense projection.
    fn input_tile_limit(&self, _input: &[i8]) -> Option<usize> {
        None
    }
    fn accumulate_bounded(
        &self,
        sums: &mut [i32; 16],
        x: &[i8],
        weights: &[i8],
        _limit: usize,
    ) -> bool {
        self.accumulate(sums, x, weights)
    }
}
pub struct Portable;
impl BlockKernel for Portable {
    #[inline]
    fn accumulate(&self, _: &mut [i32; 16], _: &[i8], _: &[i8]) -> bool {
        false
    }
}

// An unaligned group of n tiles can touch n+1 of the measured tiles.
#[inline]
fn aligned_limit(limit: usize, tap: usize) -> usize {
    if tap.is_multiple_of(16) {
        limit
    } else {
        limit.saturating_sub(1).max(1)
    }
}

/// Maximum absolute weight sum over 16 taps of any one output lane.
/// Each input contributes at most 128 times its absolute weight. Signed S3
/// QACC has 19 magnitude bits, including intermediate prefixes.
pub fn s3_tile_limit(weights: &[i8]) -> usize {
    let mut maximum = 0u32;
    for tile in weights.chunks(256) {
        let mut sums = [0u32; 16];
        for tap in tile.chunks(16) {
            for (sum, &w) in sums.iter_mut().zip(tap) {
                *sum += u32::from(w.unsigned_abs());
            }
        }
        maximum = maximum.max(sums.into_iter().max().unwrap_or(0));
    }
    ((524287 / 128) / maximum.max(1)) as usize
}

#[inline]
fn dot_block(
    kernel: &impl BlockKernel,
    sums: &mut [i32; 16],
    x: &[i8],
    weights: &[i8],
    lanes: usize,
    limit: usize,
) {
    if lanes == 16 && kernel.accumulate_bounded(sums, x, weights, limit) {
        return;
    }
    match lanes {
        1 => {
            let part = kernel.wide_dot(
                bytemuck::cast_slice(x),
                bytemuck::cast_slice(weights),
                [1, 1],
            );
            if let Some(v) = part {
                // scales() checked the INT32 bound for all taps plus bias.
                sums[0] += v as i32;
            } else {
                dot_lanes::<1>(sums, x, weights);
            }
        }
        16 => dot_lanes::<16>(sums, x, weights),
        8 => dot_lanes::<8>(sums, x, weights),
        4 => dot_lanes::<4>(sums, x, weights),
        3 => dot_lanes::<3>(sums, x, weights),
        _ => {
            for (&a, f) in x.iter().zip(weights.chunks_exact(lanes)) {
                for (s, &b) in sums.iter_mut().zip(f) {
                    *s += i32::from(a) * i32::from(b);
                }
            }
        }
    }
}

#[inline]
fn dot_lanes<const N: usize>(sums: &mut [i32; 16], input: &[i8], weights: &[i8]) {
    for (&value, row) in input.iter().zip(weights.as_chunks::<N>().0) {
        for j in 0..N {
            sums[j] += i32::from(value) * i32::from(row[j]);
        }
    }
}

#[inline]
fn activate_band(backend: &impl BlockKernel, table: Option<Lookup<'_>>, out: &mut [i8]) {
    if let Some(t) = table
        && !backend.lookup_in_place(t, out)
    {
        for v in out {
            *v = t.apply(*v);
        }
    }
}

#[inline]
fn finish_block(
    backend: &impl BlockKernel,
    out: &mut [i8],
    sums: &[i32; 16],
    scales: &OutputScales,
    lut: Option<Lookup<'_>>,
) {
    if scales.right_only
        && let Ok(block) = <&mut [i8; 16]>::try_from(&mut *out)
        && backend.requantize(sums, &scales.shifts.0, scales.rounding, block)
    {
        if let Some(table) = lut {
            for o in block {
                *o = table.apply(*o);
            }
        }
        return;
    }
    if let Some(shift) = scales.uniform_half_up {
        for (o, &sum) in out.iter_mut().zip(sums) {
            let twice = sum >> shift;
            let value = ((twice >> 1) + (twice & 1)).clamp(-128, 127) as i8;
            *o = lut.map_or(value, |table| table.apply(value));
        }
        return;
    }
    for (j, o) in out.iter_mut().enumerate() {
        let v = crate::quant::requantize(sums[j], scales.shifts.0[j], scales.rounding);
        *o = lut.map_or(v, |t| t.apply(v));
    }
}

// Keep the target rounding sequence out of the unrolled sixteen-lane store.
#[inline(never)]
fn average_value(sum: f32, factor: f32, rounding: Rounding) -> i8 {
    rounding.to_i8(sum * factor)
}

// Six signed halfwords sum exactly in f32. With factor 1/3 the product
// stays within 0.01 of the exact quotient, which is always at least 1/6
// from a half-integer. Both rounding modes therefore pick this integer.
#[inline]
fn third_of_six(at: impl Fn(usize) -> i32) -> i32 {
    let sum = at(0) + at(1) + at(2) + at(3) + at(4) + at(5);
    (sum + if sum < 0 { -1 } else { 1 }) / 3
}

// Check each tap's entire channel range once. Keep a small loop independent
// of the general pooling kernel and the target's executor dispatch.
#[inline(never)]
fn pool_thirds<T: Copy>(
    input: &[T],
    row: usize,
    pixel: usize,
    out: &mut [T],
    decode: impl Fn(T) -> i32,
    encode: impl Fn(i32) -> T,
) {
    let taps = [0, pixel, row, row + pixel, 2 * row, 2 * row + pixel]
        .map(|offset| &input[offset..][..out.len()]);
    for (ch, o) in out.iter_mut().enumerate() {
        *o = encode(third_of_six(|tap| decode(taps[tap][ch])));
    }
}

// Share the reduction loop across serial and parallel executor instantiations.
#[inline(never)]
fn average_channels(
    backend: &impl BlockKernel,
    input: &[i8],
    channels: usize,
    first: usize,
    dst: &mut [i8],
    factor: f32,
    rounding: Rounding,
) {
    let pixels = input.len() / channels;
    // Up to 2^17 signed bytes sum exactly in f32. For a divisor up
    // to 2^23, the half-up addition cannot round a sub-half into a tie.
    let shift = wide::product_shift(factor).filter(|&s| s <= 23 && pixels <= (1 << 17));
    for (block, lanes) in dst.chunks_mut(16).enumerate() {
        let channel = first + block * 16;
        let span = (pixels - 1) * channels + lanes.len();
        let values = &input[channel..][..span];
        let mut sums = Aligned([0i32; 16]);
        if lanes.len() == 16 && backend.sum_channels(values, channels, &mut sums.0) {
            if let Some(s) = shift {
                let scales = OutputScales {
                    right_only: true,
                    uniform_half_up: (rounding == Rounding::HalfUp).then_some(s - 1),
                    shifts: Aligned([s as i8; 16]),
                    rounding,
                };
                finish_block(backend, lanes, &sums.0, &scales, None);
                continue;
            }
            for (value, sum) in lanes.iter_mut().zip(sums.0) {
                *value = average_value(sum as f32, factor, rounding);
            }
        } else {
            for (c, value) in lanes.iter_mut().enumerate() {
                let sum: i64 = values[c..]
                    .iter()
                    .step_by(channels)
                    .map(|&x| i64::from(x))
                    .sum();
                *value = average_value(crate::quant::accumulator_f32(sum), factor, rounding);
            }
        }
    }
}

fn bias_in_place<K: BlockKernel>(
    out: &mut [i8],
    bias: &[i8],
    wide: bool,
    backend: &K,
    executor: &impl RowExecutor<K>,
) -> Result<(), Error> {
    let width = bias.len();
    if width == 0 || (wide && !width.is_multiple_of(2)) || !out.len().is_multiple_of(width) {
        return Err(Error::Length);
    }
    let scalar = |row: &mut [i8], bias: &[i8]| {
        if wide {
            for (x, y) in row.chunks_exact_mut(2).zip(bias.chunks_exact(2)) {
                let left = i16::from_le_bytes([x[0] as u8, x[1] as u8]);
                let right = i16::from_le_bytes([y[0] as u8, y[1] as u8]);
                x.copy_from_slice(as_i8(&left.saturating_add(right).to_le_bytes()));
            }
        } else {
            for (x, &y) in row.iter_mut().zip(bias) {
                *x = x.saturating_add(y);
            }
        }
    };
    executor.run(backend, out, RowWork::new(width, 1), |backend, _, out| {
        for row in out.chunks_exact_mut(width) {
            let Some(done) = backend.add_bias_in_place(row, bias, wide) else {
                scalar(row, bias);
                continue;
            };
            if done.start > done.end || done.end > width || wide && (done.start | done.end) & 1 != 0
            {
                return Err(Error::Length);
            }
            scalar(&mut row[..done.start], &bias[..done.start]);
            scalar(&mut row[done.end..], &bias[done.end..]);
        }
        Ok(())
    })
}

impl Op {
    /// Initial value for caller-owned slots passed to [Model::prepare].
    pub const EMPTY: Self = Self::Fill {
        dst: Span { start: 0, len: 0 },
        value: 0,
    };

    /// Destination occupied by this operator when its row workers have joined.
    pub fn destination(&self) -> Span {
        use Op::*;
        use wide::WideOp as W;
        match *self {
            Conv { dst, .. }
            | AlignedConv { dst, .. }
            | Lut { dst, .. }
            | Add { dst, .. }
            | Copy { dst, .. }
            | Pool { dst, .. }
            | Upsample2x { dst, .. }
            | MatMul { dst, .. }
            | Softmax { dst, .. }
            | JoinedPointwise { dst, .. }
            | PadCopy { dst, .. }
            | ReadInput { dst, .. }
            | GlobalAverage { dst, .. }
            | PRelu { dst, .. }
            | Fill { dst, .. }
            | Mul { dst, .. }
            | AveragePool { dst, .. }
            | AddConstant { dst, .. }
            | UpsampleNearest { dst, .. }
            | Wide(
                W::Requant { dst, .. }
                | W::Lookup { dst, .. }
                | W::Conv { dst, .. }
                | W::PackedConv { dst, .. }
                | W::PackedConv3x3 { dst, .. }
                | W::PackedConvW8 { dst, .. }
                | W::StreamingCache { dst, .. }
                | W::Interleave { dst, .. }
                | W::Binary { dst, .. }
                | W::Average { dst, .. }
                | W::FrameMean { dst, .. },
            ) => dst,
            #[cfg(feature = "espdl-transformer")]
            Attention(op) | BlockedAttention(op) | BlockedKeyValueAttention(op) => op.dst,
            #[cfg(feature = "espdl-transformer")]
            Transformer(op) => {
                use transformer::TransformerOp::*;
                match op {
                    LayerNorm { dst, .. } | Rotary { dst, .. } | RotaryKeys { dst, .. } => dst,
                }
            }
            #[cfg(feature = "espdl-transformer")]
            Tensor(op) => {
                use tensor::TensorOp::*;
                match op {
                    Reduce { dst, .. }
                    | Bilinear { dst, .. }
                    | Broadcast { dst, .. }
                    | Clip { dst, .. }
                    | Logit { dst, .. }
                    | Softmax16 { dst, .. }
                    | Quantize16 { dst, .. } => dst,
                }
            }
            #[cfg(feature = "espdl-transformer")]
            Detector(op) => {
                use detector::DetectorOp::*;
                match op {
                    ProposalIndices { dst, .. }
                    | Gather { dst, .. }
                    | TopValues { dst, .. }
                    | Deformable { dst, .. }
                    | GatedNorm { dst, .. }
                    | Boxes { dst, .. } => dst,
                }
            }
        }
    }

    pub fn execute(&self, data: &[u8], rounding: Rounding, arena: &mut [i8]) -> Result<(), Error> {
        self.execute_with(data, rounding, arena, &Portable, &rows::Serial)
    }
    fn execute_with<K: BlockKernel>(
        &self,
        data: &[u8],
        rounding: Rounding,
        arena: &mut [i8],
        backend: &K,
        executor: &impl RowExecutor<K>,
    ) -> Result<(), Error> {
        if self.expands_prefix() {
            return self.expand(data, rounding, arena, backend, executor);
        }
        self.execute_disjoint(data, rounding, arena, backend, executor, None)
    }
    fn execute_disjoint<K: BlockKernel>(
        &self,
        data: &[u8],
        rounding: Rounding,
        arena: &mut [i8],
        backend: &K,
        executor: &impl RowExecutor<K>,
        saved: Option<&[i8]>,
    ) -> Result<(), Error> {
        use Op::*;
        match *self {
            #[cfg(feature = "espdl-transformer")]
            Detector(op) => return op.execute(data, rounding, arena, backend, executor),
            #[cfg(feature = "espdl-transformer")]
            Tensor(op) => return op.execute(data, rounding, arena, backend, executor),
            #[cfg(feature = "espdl-transformer")]
            Attention(op) | BlockedAttention(op) | BlockedKeyValueAttention(op) => {
                let layout = match self {
                    BlockedKeyValueAttention(_) => attention::Layout::KeysAndValues,
                    BlockedAttention(_) => attention::Layout::Values,
                    _ => attention::Layout::Rows,
                };
                return op.execute(data, rounding, arena, backend, executor, layout);
            }
            #[cfg(feature = "espdl-transformer")]
            Transformer(op) => return op.execute(data, rounding, arena, backend, executor),
            Wide(op) => return op.execute(data, rounding, arena, backend, executor, saved),
            ReadInput { .. } => return Err(Error::ReadFailed),
            PadCopy { src, dst, prefix } => {
                let (inputs, out) = separate(arena, dst)?;
                let at = prefix as usize;
                let end = at
                    .checked_add(src.len as usize)
                    .ok_or(Error::SizeOverflow)?;
                if end > out.len() {
                    return Err(Error::Length);
                }
                if src.len != 0 {
                    out[at..end].copy_from_slice(inputs.get(src)?);
                }
                out[..at].fill(0);
                out[end..].fill(0);
            }
            Conv {
                src,
                dst,
                weights,
                bias,
                shifts,
                hwc,
                kernel,
                stride,
                pad,
                groups,
                lut,
            }
            | AlignedConv {
                src,
                dst,
                weights,
                bias,
                shifts,
                hwc,
                kernel,
                stride,
                pad,
                groups,
                lut,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let x = match saved {
                    Some(x) => x,
                    None => inputs.get(src)?,
                };
                let weights = as_i8(weights.read(data)?);
                let bias: &[i32] =
                    bytemuck::try_cast_slice(bias.read(data)?).map_err(|_| Error::InvalidModel)?;
                let shifts = as_i8(shifts.read(data)?);
                let lut = lut.map(|s| Lookup::load(data, s)).transpose()?;
                let [h, w, ic] = hwc.map(|v| v as usize);
                let oc = shifts.len();
                let groups = groups as usize;
                let [kh, kw] = kernel.map(|v| v as usize);
                let [sy, sx] = stride.map(|v| v as usize);
                let [py, px] = pad.map(|v| v as usize);
                let spec = Conv2d::new(
                    Image {
                        channels: ic,
                        height: h,
                        width: w,
                    },
                    oc,
                    [kh, kw],
                    [sy, sx],
                    [py, px],
                    groups,
                )?;
                let o = spec.output();
                let aligned = matches!(self, AlignedConv { .. });
                // Aligned input rows need no patch buffer. Preserve the
                // specialized pointwise and 16-input, 8-output strip kernels.
                let direct = aligned
                    && ic.is_multiple_of(16)
                    && (kernel != [1, 1] || (h == 1 && w == 1 && ic > 144))
                    && !(matches!(kernel, [2, 2] | [3, 3]) && ic == 16 && oc == 8);
                let taps = spec.weight_elements() / oc;
                let padded = taps
                    .checked_next_multiple_of(16)
                    .ok_or(Error::SizeOverflow)?;
                let weight_count = if aligned {
                    if groups != 1 || (!direct && padded > block::PATCH_CAPACITY) {
                        return Err(Error::InvalidShape);
                    }
                    oc.div_ceil(16)
                        .checked_mul(padded.checked_mul(16).ok_or(Error::SizeOverflow)?)
                        .ok_or(Error::SizeOverflow)?
                } else {
                    spec.weight_elements()
                };
                // S3 dense 1×1 and 3×3 records can append a weight-energy limit to
                // each sixteen bias words. Original packs have only bias words.
                // A dense vector may append one shared, weight-certified
                // number of tiles per zero-initialized partial. Strip it
                // before partitioning the filters. Earlier readers reject
                // this record count, and older packs keep their input scan.
                let (bias, spill) = if bias.len().checked_sub(oc) == Some(oc / 16 + 1) {
                    let (&interval, records) = bias.split_last().ok_or(Error::InvalidShape)?;
                    if !oc.is_multiple_of(16)
                        || [h, w, kh, kw] != [1; 4]
                        || pad != [0, 0]
                        || stride != [1, 1]
                        || !ic.is_multiple_of(16)
                        || !(1..=(ic / 16).min(4095)).contains(&(interval as usize))
                    {
                        return Err(Error::InvalidShape);
                    }
                    (records, Some(interval as usize))
                } else {
                    (bias, None)
                };
                let has_limits = bias.len() != oc;
                if has_limits
                    && !(rounding == Rounding::HalfUp
                        && !aligned
                        && groups == 1
                        && matches!([kh, kw], [3, 3] | [1, 1])
                        && oc.is_multiple_of(16)
                        && bias.len().checked_sub(oc) == Some(oc / 16))
                {
                    return Err(Error::InvalidShape);
                }
                if x.len() != spec.input().elements()?
                    || out.len() != o.elements()?
                    || weights.len() != weight_count
                    || (groups != 1 && (groups != ic || ic != oc))
                {
                    return Err(Error::InvalidShape);
                }
                // A temporal convolution may have only one row. A dense 1x1
                // projection on odd-height maps can also balance the two tasks
                // across a row boundary: its receptive field is a single pixel.
                let columns = pad == [0, 0]
                    && if h == 1 {
                        // With only one pixel on either task, setup dominates.
                        kh == 1 && o.width >= 4
                    } else {
                        h % 2 == 1 && w > 1 && kernel == [1, 1] && stride == [1, 1] && groups == 1
                    };
                // A single spatial position has no rows to divide. Its packed
                // groups of sixteen filters each own disjoint output bytes.
                let by_filter = [h, w, kh, kw] == [1; 4]
                    && pad == [0, 0]
                    && stride == [1, 1]
                    && groups == 1
                    && !aligned
                    && oc >= 32
                    && oc.is_multiple_of(16);
                let width = if by_filter {
                    16
                } else if columns {
                    oc
                } else {
                    o.width * oc
                };
                let work = RowWork::new(width, taps);
                let full_len = out.len();
                executor.run(backend, out, work, |backend, first, out| {
                    if out.is_empty() {
                        return Ok(());
                    }
                    let record_width = 16 + usize::from(has_limits);
                    let (spec, weights, bias, shifts, first) = if by_filter && out.len() != full_len
                    {
                        let count = out.len();
                        let offset = first * 16;
                        (
                            spec.filter_window(count),
                            &weights[offset * ic..][..count * ic],
                            &bias[first * record_width..][..count / 16 * record_width],
                            &shifts[offset..][..count],
                            0,
                        )
                    } else {
                        (spec, weights, bias, shifts, first)
                    };
                    let oc = spec.output().channels;
                    let (spec, x, first_row) = if columns && out.len() != full_len {
                        let local = spec.column_window(out.len() / oc);
                        let start = first * sx * ic;
                        (local, &x[start..][..local.input().width * ic], 0)
                    } else {
                        (spec, x, first)
                    };
                    let o = spec.output();
                    let row_bytes = o.width * oc;
                    let w = spec.input().width;
                    let h = spec.input().height;
                    // Offer all channel blocks at once. This avoids repeatedly
                    // setting up the same strip for small spatial maps.
                    // A vertical line (including columns of a dilated time
                    // filter) and a single-row horizontal line both advance by
                    // one pixel per output. There are no clipped windows.
                    if groups != 1
                        && pad == [0, 0]
                        && stride == [1, 1]
                        && (kw == 1 || h == 1)
                        && (2..=7).contains(&taps)
                        && oc.is_multiple_of(16)
                        && lut.is_none_or(Lookup::is_relu)
                    {
                        let pitch = if kw == 1 { w * ic } else { ic };
                        let start = first_row * row_bytes;
                        let band = &x[start..][..out.len() + (taps - 1) * pitch];
                        if backend.depthwise_line(
                            &DepthwiseLine {
                                input: band,
                                weights,
                                bias,
                                shifts,
                                rounding,
                                relu: lut.is_some(),
                                taps,
                                pitch,
                            },
                            out,
                        ) {
                            return Ok(());
                        }
                    }
                    if groups != 1
                        && kernel == [3, 3]
                        && oc.is_multiple_of(16)
                        && h >= 3
                        && w >= 3
                        && py <= 1
                        && px <= 1
                        && shifts.iter().all(|&s| (0..=31).contains(&s))
                        && bias
                            .iter()
                            .all(|b| b.unsigned_abs() <= i32::MAX as u32 - 9 * 16384)
                        && backend.depthwise_3x3(
                            &Depthwise3x3 {
                                spec: &spec,
                                first_row,
                                input: x,
                                weights,
                                bias,
                                shifts,
                                rounding,
                                relu: lut.is_some_and(Lookup::is_relu),
                            },
                            out,
                        )
                    {
                        // The filter writes all channels of this worker's
                        // band. Apply non-linear tables once in address
                        // order, after requantization and saturation.
                        activate_band(backend, lut.filter(|t| !t.is_relu()), out);
                        return Ok(());
                    }
                    let mut lut = lut;
                    let deferred = lut.take_if(|t| backend.prefer_band_lookup(*t, out));
                    let mut skip = 0;
                    if (rounding == Rounding::HalfEven || has_limits)
                        && !aligned
                        && groups == 1
                        && ic.is_multiple_of(16)
                        && (oc.is_multiple_of(16)
                            || (rounding == Rounding::HalfEven && oc >= 32 && oc.is_multiple_of(2)))
                        && kernel == [1, 1]
                        && stride == [1, 1]
                        && pad == [0, 0]
                        && ic <= i32::MAX as usize / 16384
                        && shifts.iter().all(|&s| (0..=31).contains(&s))
                        && bias.chunks_exact(record_width).all(|record| {
                            (!has_limits || record[16] as u32 == u32::MAX)
                                && record[..16].iter().all(|b| {
                                    b.unsigned_abs() <= i32::MAX as u32 - ic as u32 * 16384
                                })
                        })
                    {
                        let start = first_row * w * ic;
                        let layer = PointwiseLayer {
                            input: &x[start..][..out.len() / oc * ic],
                            input_channels: ic,
                            weights,
                            bias,
                            shifts,
                            rounding,
                            lut,
                        };
                        if oc.is_multiple_of(16) {
                            if backend.pointwise_layer(&layer, out) {
                                activate_band(backend, deferred, out);
                                return Ok(());
                            }
                        } else if backend.pointwise_prefix(&layer, out) {
                            skip = oc / 16;
                        }
                    }
                    if aligned && !direct {
                        for (index, (block_bias, weights)) in bias
                            .chunks(16)
                            .zip(weights.chunks_exact(padded * 16))
                            .enumerate()
                        {
                            let first_channel = index * 16;
                            let len = block_bias.len();
                            let shifts = &shifts[first_channel..first_channel + len];
                            let scales = scales(block_bias, shifts, taps, rounding)?;
                            let mut biases = [0; 16];
                            biases[..len].copy_from_slice(block_bias);
                            let block = GatheredBlock {
                                spec,
                                first_row,
                                first_channel,
                                input: x,
                                padded,
                                channels: ChannelBlock {
                                    weights,
                                    bias: &biases,
                                    shifts: &scales.shifts.0,
                                    rounding,
                                    lut,
                                },
                            };
                            if !backend.gathered(&block, out) {
                                let limit = backend.tile_limit(weights);
                                block.visit_patches(out, |patch, output| {
                                    let mut sums = Aligned(biases);
                                    dot_block(backend, &mut sums.0, patch, weights, 16, limit);
                                    finish_block(backend, output, &sums.0, &scales, lut);
                                });
                            }
                        }
                        activate_band(backend, deferred, out);
                        return Ok(());
                    }
                    let ig = ic / groups;
                    let taps = kh * kw * ig;
                    // Only complete weight vectors use the 20-bit QACC.
                    // A scalar score already has a wide dot accumulator.
                    let input_limit = if (direct || oc >= 16)
                        && [h, w, kh, kw] == [1; 4]
                        && [py, px] == [0, 0]
                        && groups == 1
                    {
                        spill.or_else(|| backend.input_tile_limit(x))
                    } else {
                        None
                    };
                    let range_cache = RangeCache::new();
                    let energy_cache = core::cell::OnceCell::new();
                    let partial = oc % 16 == 8
                        && ic.is_multiple_of(8)
                        && (groups != 1 || (kernel == [1, 1] && stride == [1, 1] && pad == [0, 0]));
                    for (block, record) in bias.chunks(record_width).enumerate().skip(skip) {
                        let biases = &record[..record.len().min(16)];
                        let base = block * 16;
                        let lanes = biases.len();
                        let scales = scales(biases, &shifts[base..], taps, rounding)?;
                        let stored = if direct { 16 } else { lanes };
                        let block_weights = &weights[base * taps..][..stored * taps];
                        if input_limit.is_none() && (stored == 16 || partial) {
                            let mut tail;
                            let bias = if let Ok(full) = biases.try_into() {
                                full
                            } else {
                                tail = [0; 16];
                                tail[..lanes].copy_from_slice(biases);
                                &tail
                            };
                            let block = ConvBlock {
                                range_cache: &range_cache,
                                energy_cache: &energy_cache,
                                energy_limit: record.get(16).map(|&n| n as u32),
                                spec,
                                first_row,
                                base,
                                input: x,
                                channels: ChannelBlock {
                                    weights: block_weights,
                                    bias,
                                    shifts: &scales.shifts.0,
                                    rounding,
                                    lut,
                                },
                            };
                            let done = if direct {
                                backend.padded_windows(&block, out)
                            } else {
                                (partial && backend.convolve_partial(&block, out))
                                    || (lanes == 16 && backend.convolve(&block, out))
                            };
                            if done {
                                continue;
                            }
                        }
                        let limit = if groups == 1 && stored == 16 {
                            input_limit.unwrap_or_else(|| backend.tile_limit(block_weights))
                        } else {
                            1
                        };
                        for local_y in 0..out.len() / row_bytes {
                            let y = first_row + local_y;
                            let ky0 = py.saturating_sub(y * sy).min(kh);
                            let ky1 = (h + py).saturating_sub(y * sy).min(kh);
                            for col in 0..o.width {
                                let kx0 = px.saturating_sub(col * sx).min(kw);
                                let kx1 = (w + px).saturating_sub(col * sx).min(kw);
                                let mut accum = Aligned([0; 16]);
                                let sums = &mut accum.0;
                                sums[..lanes].copy_from_slice(biases);
                                for ky in ky0..ky1 {
                                    if kx0 >= kx1 {
                                        continue;
                                    }
                                    let pixel = ((y * sy + ky - py) * w + col * sx + kx0 - px) * ic;
                                    let count = (kx1 - kx0) * ig;
                                    let start = (ky * kw + kx0) * ig * stored;
                                    let filters = &block_weights[start..][..count * stored];
                                    if groups == 1 {
                                        dot_block(
                                            backend,
                                            sums,
                                            &x[pixel..][..count],
                                            filters,
                                            stored,
                                            aligned_limit(limit, start / stored),
                                        );
                                    } else {
                                        for (kx, filter) in filters.chunks_exact(lanes).enumerate()
                                        {
                                            let start = pixel + kx * ic + base;
                                            for ((sum, &a), &w) in sums
                                                .iter_mut()
                                                .zip(&x[start..][..lanes])
                                                .zip(filter)
                                            {
                                                *sum += i32::from(a) * i32::from(w);
                                            }
                                        }
                                    }
                                }
                                let index = (local_y * o.width + col) * oc + base;
                                finish_block(
                                    backend,
                                    &mut out[index..][..lanes],
                                    sums,
                                    &scales,
                                    lut,
                                );
                            }
                        }
                    }
                    activate_band(backend, deferred, out);
                    Ok(())
                })?;
            }
            JoinedPointwise {
                sources,
                channels,
                upsample,
                spatial,
                dst,
                weights,
                bias,
                shifts,
                lut,
            } => {
                let (input, out) = separate(arena, dst)?;
                let [h, w] = spatial.map(|d| d as usize);
                let pixels = product(&[h, w])?;
                let channels = channels.map(|n| n as usize);
                let count = channels.iter().position(|&c| c == 0).unwrap_or(4);
                if count < 2
                    || channels[count..].iter().any(|&c| c != 0)
                    || upsample >> count != 0
                    || (upsample != 0 && (h % 2 != 0 || w % 2 != 0))
                {
                    return Err(Error::InvalidShape);
                }
                let mut views: [&[i8]; 4] = [&[]; 4];
                let mut taps = 0usize;
                for i in 0..count {
                    taps = taps.checked_add(channels[i]).ok_or(Error::SizeOverflow)?;
                    views[i] = input.get(sources[i])?;
                    let num = if upsample & (1 << i) != 0 {
                        pixels / 4
                    } else {
                        pixels
                    };
                    if product(&[num, channels[i]])? != views[i].len() {
                        return Err(Error::Length);
                    }
                }
                let weights = as_i8(weights.read(data)?);
                let biases: &[i32] =
                    bytemuck::try_cast_slice(bias.read(data)?).map_err(|_| Error::InvalidModel)?;
                let oc = biases.len();
                let shifts = as_i8(shifts.read(data)?);
                let lut = lut.map(|s| Lookup::load(data, s)).transpose()?;
                if weights.len() != product(&[taps, oc])?
                    || out.len() != product(&[pixels, oc])?
                    || shifts.len() != oc
                {
                    return Err(Error::Length);
                }
                let row_bytes = w * oc;
                let work = RowWork {
                    row_bytes,
                    rows_per_group: if upsample == 0 { 1 } else { 2 },
                    cost_per_output: taps,
                };
                executor.run(backend, out, work, |backend, first_row, out| {
                    let h = out.len() / row_bytes;
                    let mut lut = lut;
                    let deferred = lut.take_if(|t| backend.prefer_band_lookup(*t, out));
                    let mut views = views;
                    for i in 0..count {
                        let divisor = if upsample & (1 << i) != 0 { 4 } else { 1 };
                        let start = first_row * w / divisor * channels[i];
                        let length = h * w / divisor * channels[i];
                        views[i] = &views[i][start..start + length];
                    }
                    let range_cache = RangeCache::new();
                    for (block, bs) in biases.chunks(16).enumerate() {
                        let base = block * 16;
                        let lanes = bs.len();
                        let scales = scales(bs, &shifts[base..], taps, rounding)?;
                        let filter = &weights[base * taps..][..lanes * taps];
                        if let Ok(bias) = bs.try_into() {
                            let block = JoinedBlock {
                                range_cache: &range_cache,
                                sources: &views[..count],
                                input_channels: &channels[..count],
                                output_channels: oc,
                                base,
                                channels: ChannelBlock {
                                    weights: filter,
                                    bias,
                                    shifts: &scales.shifts.0,
                                    rounding,
                                    lut,
                                },
                            };
                            let projected = match (count, upsample) {
                                (_, 0) => backend.joined_pointwise(&block, out),
                                (2, 1 | 2) => backend.joined_nearest(
                                    &block,
                                    upsample.trailing_zeros() as usize,
                                    w,
                                    out,
                                ),
                                _ => false,
                            };
                            if projected {
                                continue;
                            }
                        }
                        let limit = if lanes == 16 {
                            backend.tile_limit(filter)
                        } else {
                            1
                        };
                        if count == 2 && upsample.count_ones() == 1 {
                            let low = upsample.trailing_zeros() as usize;
                            let high = 1 - low;
                            let channel0 = channels[0];
                            let (f0, f1) = filter.split_at(channel0 * lanes);
                            let filters = [f0, f1];
                            let limits = [limit, aligned_limit(limit, channel0)];
                            let mut bias = [0; 16];
                            bias[..lanes].copy_from_slice(bs);
                            let cw = w / 2;
                            for (i, coarse) in views[low].chunks_exact(channels[low]).enumerate() {
                                // All four nearest neighbours have the same low-resolution dot.
                                // The checked INT32 bound permits adding the operands in either order.
                                let mut shared = bias;
                                dot_block(
                                    backend,
                                    &mut shared,
                                    coarse,
                                    filters[low],
                                    lanes,
                                    limits[low],
                                );
                                let top = i / cw * 2 * w + i % cw * 2;
                                for cell in [top, top + 1, top + w, top + w + 1] {
                                    let mut accum = Aligned(shared);
                                    let sums = &mut accum.0;
                                    let c = channels[high];
                                    dot_block(
                                        backend,
                                        sums,
                                        &views[high][cell * c..][..c],
                                        filters[high],
                                        lanes,
                                        limits[high],
                                    );
                                    finish_block(
                                        backend,
                                        &mut out[cell * oc + base..][..lanes],
                                        sums,
                                        &scales,
                                        lut,
                                    );
                                }
                            }
                            continue;
                        }
                        for y in 0..h {
                            for x in 0..w {
                                let cell = y * w + x;
                                let mut accum = Aligned([0; 16]);
                                let sums = &mut accum.0;
                                sums[..lanes].copy_from_slice(bs);
                                let mut start = 0;
                                for i in 0..count {
                                    let p = if upsample & (1 << i) != 0 {
                                        y / 2 * (w / 2) + x / 2
                                    } else {
                                        cell
                                    };
                                    let c = channels[i];
                                    dot_block(
                                        backend,
                                        sums,
                                        &views[i][p * c..][..c],
                                        &filter[start..][..c * lanes],
                                        lanes,
                                        aligned_limit(limit, start / lanes),
                                    );
                                    start += c * lanes;
                                }
                                finish_block(
                                    backend,
                                    &mut out[cell * oc + base..][..lanes],
                                    sums,
                                    &scales,
                                    lut,
                                );
                            }
                        }
                    }
                    activate_band(backend, deferred, out);
                    Ok(())
                })?;
            }
            Fill { dst, value } => separate(arena, dst)?.1.fill(value),
            Mul {
                left,
                right,
                dst,
                shift,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let a = inputs.get(left)?;
                let b = inputs.get(right)?;
                if a.len() != out.len() || b.is_empty() || !a.len().is_multiple_of(b.len()) {
                    return Err(Error::Length);
                }
                let q = Requant::new(shift, rounding)?;
                let row = if b.len() == a.len() { 16 } else { b.len() };
                executor.run(backend, out, RowWork::new(row, 4), |backend, first, out| {
                    let offset = first * row;
                    let x = &a[offset..][..out.len()];
                    let y = if b.len() == a.len() {
                        &b[offset..][..out.len()]
                    } else {
                        b
                    };
                    if !backend.scale_channels(x, y, out, shift, None, rounding) {
                        for ((o, &v), &w) in out.iter_mut().zip(x).zip(y.iter().cycle()) {
                            *o = q.apply(i32::from(v) * i32::from(w));
                        }
                    }
                    Ok(())
                })?;
            }
            AveragePool {
                src,
                dst,
                hwc,
                kernel,
                stride,
                factor,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let x = inputs.get(src)?;
                let [h, w, c] = hwc.map(|v| v as usize);
                let [kh, kw] = kernel.map(|v| v as usize);
                let [sy, sx] = stride.map(|v| v as usize);
                if kh == 0
                    || kw == 0
                    || sy == 0
                    || sx == 0
                    || kh > h
                    || kw > w
                    || !factor.is_finite()
                    || product(&[h, w, c])? != x.len()
                {
                    return Err(Error::InvalidShape);
                }
                let ow = (w - kw) / sx + 1;
                let oh = (h - kh) / sy + 1;
                if product(&[oh, ow, c])? != out.len() {
                    return Err(Error::Length);
                }
                let pairs = match [kh, kw, sx] {
                    [2, 2, 2] if factor == 0.25 => Some(AveragePair::Quarter),
                    [3, 2, 2] if factor == 1. / 3. => Some(AveragePair::Third),
                    _ => None,
                };
                executor.run(
                    backend,
                    out,
                    RowWork::new(c, kh * kw),
                    |backend, first, out| {
                        if let Some(kind) = pairs {
                            let strip = AverageStrip {
                                input: x,
                                pitch: w * c,
                                pixel: c,
                                kind,
                                rounding,
                            };
                            if strip.reduce(backend, first, ow, sy, out) {
                                return Ok(());
                            }
                        }
                        for (i, pixel) in out.chunks_exact_mut(c).enumerate() {
                            let pos = first + i;
                            let start = (pos / ow * sy * w + pos % ow * sx) * c;
                            if [kh, kw] == [1, 3] && (factor == 1. / 3. || factor == 2. / 3.) {
                                // The reciprocal has error 1/3072. Even at sum = -384
                                // this moves the product by only 1/8, less than the
                                // 1/6 distance to a rounding boundary for either factor.
                                let multiplier = if factor == 2. / 3. { 683 } else { 341 };
                                let (left, rest) = x[start..][..3 * c].split_at(c);
                                let (mid, right) = rest.split_at(c);
                                for (((a, b), d), o) in left.iter().zip(mid).zip(right).zip(pixel) {
                                    let sum = i32::from(*a) + i32::from(*b) + i32::from(*d);
                                    *o = ((sum * multiplier + 512) >> 10).clamp(-128, 127) as i8;
                                }
                                continue;
                            }
                            if [kh, kw] == [3, 2] && factor == 1. / 3. {
                                pool_thirds(&x[start..], w * c, c, pixel, i32::from, |v| {
                                    v.clamp(-128, 127) as i8
                                });
                                continue;
                            }
                            if [kh, kw] == [2, 2] && factor == 0.25 {
                                // The four-byte sum and division by four are both exact in f32.
                                let top = &x[start..][..2 * c];
                                let bottom = &x[start + w * c..][..2 * c];
                                for (ch, o) in pixel.iter_mut().enumerate() {
                                    let sum = i32::from(top[ch])
                                        + i32::from(top[ch + c])
                                        + i32::from(bottom[ch])
                                        + i32::from(bottom[ch + c]);
                                    *o = crate::quant::requantize(sum, 2, rounding);
                                }
                                continue;
                            }
                            for (ch, o) in pixel.iter_mut().enumerate() {
                                let mut sum = 0i64;
                                for ky in 0..kh {
                                    for kx in 0..kw {
                                        sum += i64::from(x[start + (ky * w + kx) * c + ch]);
                                    }
                                }
                                *o = rounding.to_i8(sum as f32 * factor);
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            GlobalAverage { src, dst, factor } => {
                let (inputs, out) = separate(arena, dst)?;
                let input = inputs.get(src)?;
                let channels = out.len();
                if channels == 0
                    || input.is_empty()
                    || !input.len().is_multiple_of(channels)
                    || !factor.is_finite()
                {
                    return Err(Error::InvalidShape);
                }
                let pixels = input.len() / channels;
                executor.run(
                    backend,
                    out,
                    RowWork::new(16, pixels),
                    |backend, first, dst| {
                        average_channels(
                            backend,
                            input,
                            channels,
                            first * 16,
                            dst,
                            factor,
                            rounding,
                        );
                        Ok(())
                    },
                )?;
            }
            PRelu {
                src,
                dst,
                alpha,
                positive,
                negative,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let x = inputs.get(src)?;
                let alpha = as_i8(alpha.read(data)?);
                if x.len() != out.len() || alpha.is_empty() || !x.len().is_multiple_of(alpha.len())
                {
                    return Err(Error::InvalidShape);
                }
                let pos = Requant::new(positive, rounding)?;
                let neg = Requant::new(negative, rounding)?;
                executor.run(
                    backend,
                    out,
                    RowWork::new(alpha.len(), 4),
                    |backend, first, out| {
                        let x = &x[first * alpha.len()..][..out.len()];
                        if !backend.scale_channels(
                            x,
                            alpha,
                            out,
                            negative,
                            Some(positive),
                            rounding,
                        ) {
                            for ((o, &v), &a) in out.iter_mut().zip(x).zip(alpha.iter().cycle()) {
                                *o = if v >= 0 {
                                    pos.apply(i32::from(v))
                                } else {
                                    neg.apply(i32::from(v) * i32::from(a))
                                };
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            Lut { src, dst, table } => {
                let (inputs, out) = separate(arena, dst)?;
                let x = inputs.get(src)?;
                let t = Lookup::load(data, table)?;
                if x.len() != out.len() {
                    return Err(Error::Length);
                }
                executor.run(backend, out, RowWork::new(16, 4), |backend, first, out| {
                    let x = &x[first * 16..][..out.len()];
                    if !backend.lookup(t, x, out) {
                        for (o, &v) in out.iter_mut().zip(x) {
                            *o = t.apply(v);
                        }
                    }
                    Ok(())
                })?;
            }
            Add { left, right, dst } => {
                let (inputs, out) = separate(arena, dst)?;
                let a = inputs.get(left)?;
                let b = inputs.get(right)?;
                if a.len() != out.len() || b.len() != out.len() {
                    return Err(Error::Length);
                }
                executor.run(backend, out, RowWork::new(16, 1), |backend, first, out| {
                    let a = &a[first * 16..][..out.len()];
                    let b = &b[first * 16..][..out.len()];
                    if backend.add(a, b, out) {
                        return Ok(());
                    }
                    for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
                        *o = a.saturating_add(b);
                    }
                    Ok(())
                })?;
            }
            Copy {
                src,
                dst,
                dims,
                read,
                write,
                from,
                to,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let input = inputs.get(src)?;
                if dims[..2] == [1, 1]
                    && read[4] == 1
                    && write[4] == 1
                    && let Some(x) = input.get(from as usize..)
                    && let Some(o) = out.get_mut(to as usize..)
                    && (if dims[2] == 1 {
                        backend.copy_rows(
                            x,
                            o,
                            dims[3] as usize,
                            dims[4] as usize,
                            [read[3] as usize, write[3] as usize],
                        )
                    } else {
                        transpose::blocks(
                            x,
                            o,
                            [dims[2] as usize, dims[3] as usize, dims[4] as usize],
                            [read[2] as usize, read[3] as usize],
                            [write[2] as usize, write[3] as usize],
                            backend,
                        )
                    })
                {
                    return Ok(());
                }
                strided_copy(
                    input,
                    out,
                    dims.map(|v| v as usize),
                    read.map(|v| v as usize),
                    write.map(|v| v as usize),
                    from as usize,
                    to as usize,
                )?;
            }
            Pool {
                src,
                dst,
                hwc,
                kernel,
                stride,
                pad,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let x = inputs.get(src)?;
                let [h, w, c] = hwc.map(|v| v as usize);
                let [kh, kw] = kernel.map(|v| v as usize);
                let [sy, sx] = stride.map(|v| v as usize);
                let [py, px] = pad.map(|v| v as usize);
                let s = Conv2d::new(
                    Image {
                        channels: c,
                        height: h,
                        width: w,
                    },
                    c,
                    [kh, kw],
                    [sy, sx],
                    [py, px],
                    c,
                )?;
                if x.len() != s.input().elements()? || out.len() != s.output().elements()? {
                    return Err(Error::Length);
                }
                let work = RowWork::new(s.output().width * c, kh * kw);
                executor.run(backend, out, work, |backend, first, out| {
                    let merge = |dest: &mut [i8], sample: &[i8]| {
                        if !backend.max_assign(dest, sample) {
                            for (v, &s) in dest.iter_mut().zip(sample) {
                                *v = (*v).max(s);
                            }
                        }
                    };
                    // For each horizontal tap, consecutive output pixels
                    // read a contiguous row. Clip the two ends separately.
                    let ow = s.output().width;
                    if sx == 1 {
                        for (dy, row) in out.chunks_exact_mut(ow * c).enumerate() {
                            let top = (first + dy) * sy;
                            row.fill(i8::MIN);
                            for iy in top.saturating_sub(py)..(top + kh).saturating_sub(py).min(h) {
                                for kx in (px + 1).saturating_sub(ow)..kw.min(px + w) {
                                    let dst = px.saturating_sub(kx);
                                    let src = kx.saturating_sub(px);
                                    let n = (ow - dst).min(w - src) * c;
                                    let start = (iy * w + src) * c;
                                    merge(&mut row[dst * c..][..n], &x[start..][..n]);
                                }
                            }
                        }
                        return Ok(());
                    }
                    let start = px.div_ceil(sx).min(ow);
                    let end = if sx == 2 && kh == kw && matches!(kh, 2 | 3) && w >= kw {
                        ((w - kw + px) / sx + 1).min(ow)
                    } else {
                        0
                    };
                    for (dy, row) in out.chunks_exact_mut(ow * c).enumerate() {
                        let top = (first + dy) * sy;
                        let y0 = top.saturating_sub(py);
                        let y1 = (top + kh).saturating_sub(py).min(h);
                        let mut col = 0;
                        while col < ow {
                            if col == start && start < end && y1 == y0 + kh {
                                let from = y0 * w + start * sx - px;
                                let to = (y1 - 1) * w + (end - 1) * sx - px + kw;
                                if backend.max_pool_strip(
                                    &x[from * c..to * c],
                                    &mut row[start * c..end * c],
                                    w * c,
                                    c,
                                    kh,
                                ) {
                                    col = end;
                                    continue;
                                }
                            }
                            let left = col * sx;
                            let cell = &mut row[col * c..][..c];
                            cell.fill(i8::MIN);
                            for iy in y0..y1 {
                                for ix in
                                    left.saturating_sub(px)..(left + kw).saturating_sub(px).min(w)
                                {
                                    merge(cell, &x[(iy * w + ix) * c..][..c]);
                                }
                            }
                            col += 1;
                        }
                    }
                    Ok(())
                })?;
            }
            AddConstant { src, dst, values } => {
                if src == dst {
                    return bias_in_place(
                        arena.get_mut(dst.range()?).ok_or(Error::Length)?,
                        as_i8(values.read(data)?),
                        false,
                        backend,
                        executor,
                    );
                }
                let (inputs, out) = separate(arena, dst)?;
                let x = inputs.get(src)?;
                let values = as_i8(values.read(data)?);
                if values.is_empty()
                    || x.len() != out.len()
                    || !x.len().is_multiple_of(values.len())
                {
                    return Err(Error::Length);
                }
                let width = values.len();
                executor.run(
                    backend,
                    out,
                    RowWork::new(width, 1),
                    |backend, first, out| {
                        let x = &x[first * width..][..out.len()];
                        if width >= 16 {
                            for (dest, input) in
                                out.chunks_exact_mut(width).zip(x.chunks_exact(width))
                            {
                                if !backend.add(input, values, dest) {
                                    for ((o, &a), &b) in dest.iter_mut().zip(input).zip(values) {
                                        *o = a.saturating_add(b);
                                    }
                                }
                            }
                        } else {
                            for ((o, &a), &b) in out.iter_mut().zip(x).zip(values.iter().cycle()) {
                                *o = a.saturating_add(b);
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            UpsampleNearest {
                src,
                dst,
                hwc,
                factor,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let input = inputs.get(src)?;
                let [h, w, c] = hwc.map(|v| v as usize);
                let factor = usize::from(factor);
                if product(&[h, w, c])? != input.len()
                    || product(&[h, w, c, factor, factor])? != out.len()
                {
                    return Err(Error::Length);
                }
                for (row, band) in input
                    .chunks_exact(w * c)
                    .zip(out.chunks_exact_mut(w * c * factor * factor))
                {
                    let (first, rest) = band.split_at_mut(w * c * factor);
                    for (pixel, wide) in row.chunks_exact(c).zip(first.chunks_exact_mut(c * factor))
                    {
                        for o in wide.chunks_exact_mut(c) {
                            o.copy_from_slice(pixel);
                        }
                    }
                    for dest in rest.chunks_exact_mut(first.len()) {
                        dest.copy_from_slice(first);
                    }
                }
            }
            Upsample2x { src, dst, hwc } => {
                let (inputs, out) = separate(arena, dst)?;
                let x = inputs.get(src)?;
                let [h, w, c] = hwc.map(|v| v as usize);
                if x.len() != product(&[h, w, c])? || x.len().checked_mul(4) != Some(out.len()) {
                    return Err(Error::Length);
                }
                for (row, rows) in x.chunks_exact(w * c).zip(out.chunks_exact_mut(4 * w * c)) {
                    let (top, bottom) = rows.split_at_mut(2 * w * c);
                    for (i, o) in row.chunks_exact(c).zip(top.chunks_exact_mut(2 * c)) {
                        o[..c].copy_from_slice(i);
                        o[c..].copy_from_slice(i);
                    }
                    bottom.copy_from_slice(top);
                }
            }
            MatMul {
                left,
                right,
                dst,
                m,
                k,
                n,
                shift,
                packed,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let a = inputs.get(left)?;
                let b = inputs.get(right)?;
                let [m, k, n] = [m, k, n].map(|v| v as usize);
                let (na, nb, no) = (product(&[m, k])?, product(&[k, n])?, product(&[m, n])?);
                if !out.len().is_multiple_of(no)
                    || (out.len() / no).checked_mul(na) != Some(a.len())
                    || (out.len() / no).checked_mul(nb) != Some(b.len())
                    || k > i32::MAX as usize / 16384
                {
                    return Err(Error::Length);
                }
                let scale = Requant::new(shift, rounding)?;
                let aligned = n / 16 * 16;
                for ((a, b), o) in a
                    .chunks_exact(na)
                    .zip(b.chunks_exact(nb))
                    .zip(out.chunks_exact_mut(no))
                {
                    executor.run(backend, o, RowWork::new(n, k), |backend, first, o| {
                        let a = &a[first * k..][..o.len() / n * k];
                        if packed {
                            let scales = OutputScales::uniform(shift, rounding);
                            // Each packed panel is already a tap-major 1x1 filter.
                            // Treat this worker's rows as one strip. Range checks
                            // belong to this band, including on the second core.
                            let strip =
                                if !o.is_empty() && k >= 16 && (b.as_ptr() as usize & 15) == 0 {
                                    Some(Conv2d::new(
                                        Image {
                                            height: 1,
                                            width: o.len() / n,
                                            channels: k,
                                        },
                                        n,
                                        [1, 1],
                                        [1, 1],
                                        [0, 0],
                                        1,
                                    )?)
                                } else {
                                    None
                                };
                            let range_cache = RangeCache::new();
                            let energy_cache = core::cell::OnceCell::new();
                            for base in (0..aligned).step_by(16) {
                                let filter = &b[base * k..][..k * 16];
                                if let Some(spec) = strip {
                                    let block = ConvBlock {
                                        spec,
                                        first_row: 0,
                                        base,
                                        input: a,
                                        range_cache: &range_cache,
                                        energy_cache: &energy_cache,
                                        energy_limit: None,
                                        channels: ChannelBlock {
                                            weights: filter,
                                            bias: &[0; 16],
                                            shifts: &scales.shifts.0,
                                            rounding,
                                            lut: None,
                                        },
                                    };
                                    if backend.convolve(&block, o) {
                                        continue;
                                    }
                                }
                                let limit = backend.tile_limit(filter);
                                for (input, row) in a.chunks_exact(k).zip(o.chunks_exact_mut(n)) {
                                    let mut sums = Aligned([0; 16]);
                                    // A partial final group has only its actual weight rows.
                                    let bulk = k / 16 * 16;
                                    if input.as_ptr() as usize & 15 == 0 {
                                        dot_block(
                                            backend,
                                            &mut sums.0,
                                            &input[..bulk],
                                            &filter[..bulk * 16],
                                            16,
                                            limit,
                                        );
                                    } else {
                                        let mut tile = Aligned([0i8; 128]);
                                        for (x, w) in input[..bulk]
                                            .chunks(128)
                                            .zip(filter[..bulk * 16].chunks(128 * 16))
                                        {
                                            tile.0[..x.len()].copy_from_slice(x);
                                            dot_block(
                                                backend,
                                                &mut sums.0,
                                                &tile.0[..x.len()],
                                                w,
                                                16,
                                                limit,
                                            );
                                        }
                                    }
                                    for (&a, w) in input[bulk..]
                                        .iter()
                                        .zip(filter[bulk * 16..].chunks_exact(16))
                                    {
                                        for (s, &v) in sums.0.iter_mut().zip(w) {
                                            *s += i32::from(a) * i32::from(v);
                                        }
                                    }
                                    finish_block(
                                        backend,
                                        &mut row[base..base + 16],
                                        &sums.0,
                                        &scales,
                                        None,
                                    );
                                }
                            }
                        }
                        let start = if packed { aligned } else { 0 };
                        for (input, row) in a.chunks_exact(k).zip(o.chunks_exact_mut(n)) {
                            for (j, value) in row.iter_mut().enumerate().skip(start) {
                                let mut sum = 0;
                                for (i, &v) in input.iter().enumerate() {
                                    let idx = if packed { j * k + i } else { i * n + j };
                                    sum += i32::from(v) * i32::from(b[idx]);
                                }
                                *value = scale.apply(sum);
                            }
                        }
                        Ok(())
                    })?;
                }
            }
            Softmax {
                src,
                dst,
                width,
                exp_table,
                inv_output_scale,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let x = inputs.get(src)?;
                let width = width as usize;
                let table: &[f32; 256] = bytemuck::try_cast_slice(exp_table.read(data)?)
                    .map_err(|_| Error::InvalidModel)?
                    .try_into()
                    .map_err(|_| Error::Length)?;
                if width == 0
                    || x.len() != out.len()
                    || !x.len().is_multiple_of(width)
                    || !inv_output_scale.is_finite()
                {
                    return Err(Error::Length);
                }
                executor.run(
                    backend,
                    out,
                    RowWork::new(width, 8),
                    |backend, first, out| {
                        let x = &x[first * width..][..out.len()];
                        if backend.softmax(x, out, width, table, inv_output_scale, rounding) {
                            return Ok(());
                        }
                        for (row, o) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
                            let max = *row.iter().max().unwrap() as u8;
                            // A signed byte never lies more than 255 below this
                            // row's maximum. Subtract modulo 256 to index directly.
                            let e = |v| table[max.wrapping_sub(v as u8) as usize];
                            let inv = 1. / row.iter().map(|&v| e(v)).sum::<f32>();
                            for (v, &x) in o.iter_mut().zip(row) {
                                let y = e(x) * inv * inv_output_scale;
                                *v = rounding.to_i8(y);
                            }
                        }
                        Ok(())
                    },
                )?;
            }
        }
        Ok(())
    }
}

type InputReader<'a> = dyn FnMut(usize, &mut [i8]) -> Result<(), Error> + 'a;

fn notify(mut completed: impl FnMut()) -> impl FnMut(&Op, &[i8]) -> Result<(), Error> {
    move |_, _| {
        completed();
        Ok(())
    }
}

enum Program<'a> {
    Pack(&'a [u8]),
    Ready(&'a [Op]),
}

// Little-endian header words after magic: arena bytes, input start/len/exponent,
// output count, operation bytes, weight bytes, target rounding (0 S3, 1 P4).
pub struct Model<'a> {
    words: &'a [u32],
    program: Program<'a>,
    weights: &'a [u8],
    rounding: Rounding,
}
impl<'a> Model<'a> {
    pub fn load(bytes: &'a [u8]) -> Result<Self, Error> {
        if !cfg!(target_endian = "little") || bytes.get(..8) != Some(MAGIC) {
            return Err(Error::InvalidModel);
        }
        let prefix: &[u32] = bytemuck::try_cast_slice(bytes.get(8..40).ok_or(Error::Length)?)
            .map_err(|_| Error::InvalidModel)?;
        let n = prefix[4] as usize;
        let end = 40usize
            .checked_add(n.checked_mul(12).ok_or(Error::SizeOverflow)?)
            .ok_or(Error::SizeOverflow)?;
        let words = bytemuck::try_cast_slice(bytes.get(8..end).ok_or(Error::Length)?)
            .map_err(|_| Error::InvalidModel)?;
        let op_end = end
            .checked_add(prefix[5] as usize)
            .ok_or(Error::SizeOverflow)?;
        let ops = bytes.get(end..op_end).ok_or(Error::Length)?;
        let weights = bytes
            .get(
                op_end
                    .checked_next_multiple_of(if prefix[7] & 2 == 0 { 4 } else { 16 })
                    .ok_or(Error::SizeOverflow)?..,
            )
            .ok_or(Error::Length)?;
        let rounding = match prefix[7] & !(2 | STREAM_INPUT | TYPED_IO | STATEFUL) {
            0 => Rounding::HalfUp,
            1 => Rounding::HalfEven,
            _ => return Err(Error::InvalidModel),
        };
        let model = Self {
            words,
            program: Program::Pack(ops),
            weights,
            rounding,
        };
        if !(model.input_bytes() as usize).is_multiple_of(model.element_bytes(words[3])?)
            || (model.streams_input() && (prefix[1] == 0 || prefix[2] != 0))
            || weights.len() != prefix[6] as usize
            || !(-126..=126).contains(&model.input().1)
            || model.input().0.range()?.end > model.arena_bytes()
        {
            return Err(Error::InvalidModel);
        }
        for i in 0..n {
            let (span, exponent) = model.output(i)?;
            if !(span.len as usize).is_multiple_of(model.output_element_bytes(i)?)
                || !(-126..=126).contains(&exponent)
                || span.range()?.end > model.arena_bytes()
            {
                return Err(Error::InvalidModel);
            }
        }
        Ok(model)
    }
    pub fn rounding(&self) -> Rounding {
        self.rounding
    }
    pub fn arena_bytes(&self) -> usize {
        self.words[0] as usize
    }
    /// Unmodified parameter bank used by the decoded operators.
    pub fn parameters(&self) -> &'a [u8] {
        self.weights
    }
    fn exponent(&self, descriptor: u32) -> i32 {
        if self.words[7] & TYPED_IO == 0 {
            descriptor as i32
        } else {
            i32::from(descriptor as i16)
        }
    }
    fn element_bytes(&self, descriptor: u32) -> Result<usize, Error> {
        if self.words[7] & TYPED_IO == 0 {
            return Ok(1);
        }
        match descriptor >> 16 {
            0 => Ok(1),
            1 => Ok(2),
            _ => Err(Error::InvalidModel),
        }
    }
    pub fn input_element_bytes(&self) -> usize {
        self.element_bytes(self.words[3]).unwrap_or(1)
    }
    pub fn output_element_bytes(&self, i: usize) -> Result<usize, Error> {
        if i >= self.output_count() {
            return Err(Error::Length);
        }
        self.element_bytes(self.words[8 + 3 * i + 2])
    }
    pub fn input(&self) -> (Span, i32) {
        (
            Span {
                start: if self.streams_input() {
                    0
                } else {
                    self.words[1]
                },
                len: self.words[2],
            },
            self.exponent(self.words[3]),
        )
    }
    /// Logical input length, including when only a band resides in the arena.
    pub fn input_bytes(&self) -> u32 {
        if self.streams_input() {
            self.words[1]
        } else {
            self.words[2]
        }
    }
    pub fn streams_input(&self) -> bool {
        self.words[7] & STREAM_INPUT != 0
    }
    /// Each successful run advances the history in the supplied arena.
    /// Keep one arena per sequence. Start with zeroed storage or reset it.
    pub fn is_stateful(&self) -> bool {
        self.words[7] & STATEFUL != 0
    }
    /// Start a new sequence without clearing unrelated scratch or the input.
    /// Reset after a failed run, which may have advanced only some caches.
    pub fn reset_state(&self, arena: &mut [i8]) -> Result<(), Error> {
        if !self.is_stateful() {
            return Ok(());
        }
        let arena = arena
            .get_mut(..self.arena_bytes())
            .ok_or(Error::ScratchTooSmall {
                required: self.arena_bytes(),
            })?;
        for op in self.operations() {
            if let Op::Wide(wide::WideOp::StreamingCache { dst, .. }) = op? {
                arena.get_mut(dst.range()?).ok_or(Error::Length)?.fill(0);
            }
        }
        Ok(())
    }

    pub fn output_count(&self) -> usize {
        self.words[4] as usize
    }
    pub fn output(&self, i: usize) -> Result<(Span, i32), Error> {
        if i >= self.output_count() {
            return Err(Error::Length);
        }
        let j = 8 + i * 3;
        Ok((
            Span {
                start: self.words[j],
                len: self.words[j + 1],
            },
            self.exponent(self.words[j + 2]),
        ))
    }
    pub fn input_mut<'b>(&self, arena: &'b mut [i8]) -> Result<&'b mut [i8], Error> {
        arena.get_mut(self.input().0.range()?).ok_or(Error::Length)
    }
    /// Decode plan metadata without executing operators or allocating the arena.
    pub fn operations(&self) -> impl Iterator<Item = Result<Op, Error>> + '_ {
        let (bytes, prepared): (&[u8], &[Op]) = match self.program {
            Program::Pack(bytes) => (bytes, &[]),
            Program::Ready(ops) => (&[], ops),
        };
        crate::graph::decode_plan(bytes).chain(prepared.iter().cloned().map(Ok))
    }

    /// Required number of [Op] slots. Decodes metadata, without running any kernels.
    pub fn operation_count(&self) -> Result<usize, Error> {
        match self.program {
            Program::Ready(ops) => Ok(ops.len()),
            Program::Pack(bytes) => {
                crate::graph::decode_plan::<Op>(bytes).try_fold(0, |n, op| op.map(|_| n + 1))
            }
        }
    }

    /// Decode once into caller-owned slots (initially [Op::EMPTY]). The result
    /// borrows the original model and the used prefix of the slots. Independent
    /// streams can share it with separate arenas. On failure slots may have
    /// changed. ScratchTooSmall reports the required number of slots.
    pub fn prepare<'b>(&self, slots: &'b mut [Op]) -> Result<Model<'b>, Error>
    where
        'a: 'b,
    {
        let mut required = 0;
        for op in self.operations() {
            let op = op?;
            if let Some(slot) = slots.get_mut(required) {
                *slot = op;
            }
            required += 1;
        }
        let ops = slots
            .get(..required)
            .ok_or(Error::ScratchTooSmall { required })?;
        Ok(Model {
            words: self.words,
            program: Program::Ready(ops),
            weights: self.weights,
            rounding: self.rounding,
        })
    }

    pub fn run(&self, arena: &mut [i8]) -> Result<(), Error> {
        self.run_with(arena, || {})
    }
    pub fn run_with(&self, arena: &mut [i8], completed: impl FnMut()) -> Result<(), Error> {
        self.run_with_kernel(arena, completed, &Portable)
    }
    pub fn run_with_kernel(
        &self,
        arena: &mut [i8],
        completed: impl FnMut(),
        backend: &impl BlockKernel,
    ) -> Result<(), Error> {
        self.run_scheduled(arena, completed, backend, &rows::Serial)
    }

    /// Supply input bytes by offset. Budgeted bands may seek backwards and
    /// reread overlapping ranges, which must refer to the same input.
    pub fn run_from_reader(
        &self,
        arena: &mut [i8],
        read: impl FnMut(usize, &mut [i8]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.run_from_reader_scheduled(arena, read, || {}, &Portable, &rows::Serial)
    }

    pub fn run_from_reader_scheduled<K: BlockKernel>(
        &self,
        arena: &mut [i8],
        mut read: impl FnMut(usize, &mut [i8]) -> Result<(), Error>,
        completed: impl FnMut(),
        backend: &K,
        executor: &impl RowExecutor<K>,
    ) -> Result<(), Error> {
        if !self.streams_input() {
            read(0, self.input_mut(arena)?)?;
        }
        self.run_plan(arena, Some(&mut read), notify(completed), backend, executor)
    }

    /// Diagnostic replay. Borrow the declared destination immediately after
    /// each operator, before its storage can be reused. Zero the arena before
    /// replaying a trace when comparing partially written destinations.
    pub fn run_observed<K: BlockKernel>(
        &self,
        arena: &mut [i8],
        mut read: impl FnMut(usize, &mut [i8]) -> Result<(), Error>,
        mut observe: impl FnMut(&[i8]) -> Result<(), Error>,
        backend: &K,
        executor: &impl RowExecutor<K>,
    ) -> Result<(), Error> {
        if !self.streams_input() {
            read(0, self.input_mut(arena)?)?;
        }
        self.run_plan(
            arena,
            Some(&mut read),
            |op, data| observe(op.destination().read(data)?),
            backend,
            executor,
        )
    }

    /// Complete all spatial bands of an operator before its output can be reused.
    pub fn run_scheduled<K: BlockKernel>(
        &self,
        arena: &mut [i8],
        completed: impl FnMut(),
        backend: &K,
        executor: &impl RowExecutor<K>,
    ) -> Result<(), Error> {
        self.run_plan(arena, None, notify(completed), backend, executor)
    }

    // Share one decoder stack frame between the resident and streamed routes.
    // Inlining the reader's decoder into the FFI wrapper reserves its frame
    // even when that wrapper calls the resident decoder instead.
    #[inline(never)]
    fn run_plan<K: BlockKernel>(
        &self,
        arena: &mut [i8],
        mut read: Option<&mut InputReader<'_>>,
        mut completed: impl FnMut(&Op, &[i8]) -> Result<(), Error>,
        backend: &K,
        executor: &impl RowExecutor<K>,
    ) -> Result<(), Error> {
        let streamed = self.streams_input();
        if streamed && read.is_none() {
            return Err(Error::ReadFailed);
        }
        let arena = arena
            .get_mut(..self.arena_bytes())
            .ok_or(Error::ScratchTooSmall {
                required: self.arena_bytes(),
            })?;
        let mut execute = |op: &Op| {
            if matches!(op, Op::Wide(wide::WideOp::StreamingCache { .. })) && !self.is_stateful() {
                return Err(Error::InvalidModel);
            }
            if let Op::ReadInput { dst, offset } = op {
                if !streamed
                    || offset
                        .checked_add(dst.len)
                        .is_none_or(|end| end > self.input_bytes())
                {
                    return Err(Error::Length);
                }
                let reader = read.as_mut().ok_or(Error::ReadFailed)?;
                reader(
                    *offset as usize,
                    arena.get_mut(dst.range()?).ok_or(Error::Length)?,
                )?;
            } else {
                op.execute_with(self.weights, self.rounding, arena, backend, executor)?;
            }
            completed(op, arena)
        };
        match self.program {
            Program::Pack(bytes) => {
                for op in crate::graph::decode_plan(bytes) {
                    execute(&op?)?;
                }
            }
            Program::Ready(ops) => {
                for op in ops {
                    execute(op)?;
                }
            }
        }
        Ok(())
    }
}
