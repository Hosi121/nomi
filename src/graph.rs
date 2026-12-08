//! A compact FP32 execution plan with offline buffer assignment and borrowed weights.
use crate::{
    Error, Image,
    conv::{
        Conv2d, Fp32, Layer, PlaneExecutor, Schedule, SerialPlanes, channel_pair_scratch,
        channel_pair_with,
    },
    sigmoid,
};
use serde::{Deserialize, Serialize};

#[cfg(feature = "video")]
mod video_window;
#[cfg(feature = "video")]
pub use video_window::VideoWindows;

pub const MAGIC: &[u8; 8] = b"NOMIFP01";

pub(crate) fn decode_plan<T: serde::de::DeserializeOwned>(
    mut bytes: &[u8],
) -> impl Iterator<Item = Result<T, Error>> + '_ {
    core::iter::from_fn(move || {
        if bytes.is_empty() {
            return None;
        }
        match postcard::take_from_bytes(bytes) {
            Ok((op, tail)) => {
                bytes = tail;
                Some(Ok(op))
            }
            Err(_) => {
                bytes = &[];
                Some(Err(Error::InvalidModel))
            }
        }
    })
}

/// Address in elements inside the activation arena or the parameter section.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub start: u32,
    pub len: u32,
}

impl Span {
    pub(crate) fn range(self) -> Result<core::ops::Range<usize>, Error> {
        let start = self.start as usize;
        Ok(start
            ..start
                .checked_add(self.len as usize)
                .ok_or(Error::SizeOverflow)?)
    }
    pub fn read<T>(self, data: &[T]) -> Result<&[T], Error> {
        data.get(self.range()?).ok_or(Error::Length)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ConvParams {
    pub weights: Span,
    pub bias: Span,
    pub kernel: [u32; 2],
    pub stride: [u32; 2],
    pub pad: [u32; 2],
    pub groups: u32,
    pub silu: bool,
}
impl ConvParams {
    fn layer(self, input: Image, bank: &[f32]) -> Result<Layer<'_, Fp32<'_>>, Error> {
        let spec = Conv2d::new(
            input,
            self.bias.len as usize,
            pair(self.kernel),
            pair(self.stride),
            pair(self.pad),
            self.groups as usize,
        )?;
        Layer::fp32(
            spec,
            self.weights.read(bank)?,
            self.bias.read(bank)?,
            self.silu,
        )
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub enum Op {
    Conv {
        src: Span,
        dst: Span,
        weights: Span,
        bias: Span,
        chw: [u32; 3],
        kernel: [u32; 2],
        stride: [u32; 2],
        pad: [u32; 2],
        groups: u32,
        silu: bool,
    },
    Add {
        left: Span,
        right: Span,
        dst: Span,
    },
    Mul {
        left: Span,
        right: Span,
        dst: Span,
    },
    Scale {
        src: Span,
        dst: Span,
        value: f32,
    },
    Sigmoid {
        src: Span,
        dst: Span,
    },
    /// Copy a contiguous segment in each block (concat/split/reshape).
    CopyBlocks {
        src: Span,
        dst: Span,
        from_block: u32,
        to_block: u32,
        from: u32,
        to: u32,
        count: u32,
    },
    Pool {
        src: Span,
        dst: Span,
        chw: [u32; 3],
        kernel: [u32; 2],
        stride: [u32; 2],
        pad: [u32; 2],
    },
    Upsample2x {
        src: Span,
        dst: Span,
        chw: [u32; 3],
    },
    TransposeLast {
        src: Span,
        dst: Span,
        rows: u32,
        cols: u32,
    },
    MatMul {
        left: Span,
        right: Span,
        dst: Span,
        m: u32,
        k: u32,
        n: u32,
    },
    Softmax {
        src: Span,
        dst: Span,
        width: u32,
    },
    /// Accumulate contiguous source channels into a 1x1 convolution. The first
    /// segment initializes bias and the last segment applies the activation.
    PointwisePart {
        src: Span,
        dst: Span,
        weights: Span,
        bias: Span,
        first_channel: u32,
        plane: u32,
        silu: bool,
    },
    /// Destination is immediately followed by one working plane of the intermediate.
    ConvPair {
        sources: [Span; 4],
        dst: Span,
        chw: [u32; 3],
        first: ConvParams,
        next: ConvParams,
    },
    /// Read one channel segment straight from a nearest-neighbor 2x source.
    PointwiseUpsamplePart {
        src: Span,
        dst: Span,
        weights: Span,
        bias: Span,
        first_channel: u32,
        plane: u32,
        silu: bool,
        width: u32,
    },
    ConvPairRows {
        sources: [Span; 4],
        dst: Span,
        chw: [u32; 3],
        first: ConvParams,
        next: ConvParams,
        rows: u32,
    },
    Attention {
        q: Span,
        k: Span,
        v: Span,
        dst: Span,
        // heads, head depth, value channels, query positions, key positions
        shape: [u32; 5],
        scale: f32,
    },
    /// Fetch CHW input bands into a workspace live only for this operation.
    InputConvPairRows {
        scratch: Span,
        dst: Span,
        chw: [u32; 3],
        first: ConvParams,
        next: ConvParams,
        rows: u32,
    },
    /// Reuse a private input after snapshotting a spatial block or depthwise plane.
    InPlaceConv {
        data: Span,
        scratch: Span,
        chw: [u32; 3],
        params: ConvParams,
    },
    Relu {
        src: Span,
        dst: Span,
    },
    #[cfg(feature = "video")]
    VideoConv {
        src: Span,
        dst: Span,
        cthw: [u32; 4],
        weights: Span,
        bias: Span,
        relu: bool,
        pool: bool,
    },
    #[cfg(feature = "video")]
    InputVideoPool {
        scratch: Span,
        dst: Span,
        cthw: [u32; 4],
        weights: Span,
        bias: Span,
    },
    #[cfg(feature = "video")]
    VideoPool {
        src: Span,
        dst: Span,
        cthw: [u32; 4],
    },
    /// Multiframe depthwise 3x3x3, one output plane per channel and time.
    #[cfg(feature = "video")]
    VideoDepthwise {
        src: Span,
        dst: Span,
        cthw: [u32; 4],
        weights: Span,
        bias: Span,
        stride: u32,
        silu: bool,
    },
}

pub(crate) struct Sources<'a, T> {
    before: &'a [T],
    after: &'a [T],
    end: usize,
}
impl<T> Sources<'_, T> {
    pub(crate) fn get(&self, span: Span) -> Result<&[T], Error> {
        let r = span.range()?;
        if r.end <= self.before.len() {
            Ok(&self.before[r])
        } else if r.start >= self.end {
            self.after
                .get(r.start - self.end..r.end - self.end)
                .ok_or(Error::Length)
        } else {
            Err(Error::InvalidModel)
        }
    }
}

pub(crate) fn separate<T>(arena: &mut [T], dst: Span) -> Result<(Sources<'_, T>, &mut [T]), Error> {
    let r = dst.range()?;
    if r.end > arena.len() {
        return Err(Error::Length);
    }
    let (before, rest) = arena.split_at_mut(r.start);
    let (out, after) = rest.split_at_mut(r.len());
    Ok((
        Sources {
            before,
            after,
            end: r.end,
        },
        out,
    ))
}

fn image(chw: [u32; 3]) -> Image {
    Image {
        channels: chw[0] as usize,
        height: chw[1] as usize,
        width: chw[2] as usize,
    }
}

fn pair(x: [u32; 2]) -> [usize; 2] {
    x.map(|v| v as usize)
}

impl Op {
    pub fn execute(&self, weights: &[f32], arena: &mut [f32]) -> Result<(), Error> {
        self.execute_with(
            weights,
            arena,
            &mut Schedule {
                executor: &SerialPlanes,
                checkpoint: &mut || {},
            },
        )
    }

    fn execute_with(
        &self,
        weights: &[f32],
        arena: &mut [f32],
        schedule: &mut Schedule,
    ) -> Result<(), Error> {
        use Op::*;
        match *self {
            #[cfg(feature = "video")]
            InputVideoPool { .. } => return Err(Error::ReadFailed),
            InputConvPairRows { .. } => return Err(Error::ReadFailed),
            Relu { src, dst } if src == dst => {
                for value in arena.get_mut(dst.range()?).ok_or(Error::Length)? {
                    *value = value.max(0.);
                }
            }
            Relu { src, dst } => {
                let (inputs, out) = separate(arena, dst)?;
                let input = inputs.get(src)?;
                if input.len() != out.len() {
                    return Err(Error::Length);
                }
                for (o, &v) in out.iter_mut().zip(input) {
                    *o = v.max(0.);
                }
            }
            #[cfg(feature = "video")]
            VideoConv {
                src,
                dst,
                cthw,
                weights: w,
                bias,
                relu,
                pool,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let stem = crate::conv::video::Stem {
                    cthw: cthw.map(|v| v as usize),
                    weights: w.read(weights)?,
                    bias: bias.read(weights)?,
                    relu,
                };
                stem.run(inputs.get(src)?, out, pool, schedule)?;
            }
            #[cfg(feature = "video")]
            VideoDepthwise {
                src,
                dst,
                cthw,
                weights: filter,
                bias,
                stride,
                silu,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                crate::conv::video::Depthwise {
                    cthw: cthw.map(|n| n as usize),
                    weights: filter.read(weights)?,
                    bias: bias.read(weights)?,
                    stride: stride as usize,
                    silu,
                }
                .run(inputs.get(src)?, out, schedule)?;
            }
            #[cfg(feature = "video")]
            VideoPool { src, dst, cthw } => {
                let (inputs, out) = separate(arena, dst)?;
                crate::conv::video::max_pool(
                    cthw.map(|v| v as usize),
                    inputs.get(src)?,
                    out,
                    schedule,
                )?;
            }
            InPlaceConv {
                data,
                scratch,
                chw,
                params,
            } => {
                let layer = params.layer(image(chw), weights)?;
                let [values, work] = arena
                    .get_disjoint_mut([data.range()?, scratch.range()?])
                    .map_err(|_| Error::InvalidModel)?;
                layer.run_in_place(values, work, schedule)?;
            }
            Conv {
                src,
                dst,
                weights: w,
                bias,
                chw,
                kernel,
                stride,
                pad,
                groups,
                silu,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let s = Conv2d::new(
                    image(chw),
                    bias.len as usize,
                    pair(kernel),
                    pair(stride),
                    pair(pad),
                    groups as usize,
                )?;
                Layer::fp32(s, w.read(weights)?, bias.read(weights)?, silu)?.run_with(
                    inputs.get(src)?,
                    out,
                    schedule,
                )?;
            }
            ConvPairRows {
                sources,
                dst,
                chw,
                first,
                next,
                ..
            }
            | ConvPair {
                sources,
                dst,
                chw,
                first,
                next,
            } => {
                let a = first.layer(image(chw), weights)?;
                let mid = a.shape().output();
                let b = next.layer(mid, weights)?;
                let rows = match *self {
                    ConvPairRows { rows, .. } => rows as usize,
                    _ => b.shape().output().height,
                };
                let plane = channel_pair_scratch(
                    mid,
                    next.kernel[0] as usize,
                    next.stride[0] as usize,
                    rows.min(b.shape().output().height),
                )?;
                let full = Span {
                    start: dst.start,
                    len: dst
                        .len
                        .checked_add(u32::try_from(plane).map_err(|_| Error::SizeOverflow)?)
                        .ok_or(Error::SizeOverflow)?,
                };
                let (inputs, work) = separate(arena, full)?;
                let mut slices: [&[f32]; 4] = [&[]; 4];
                for (s, slot) in sources.into_iter().zip(&mut slices) {
                    if s.len != 0 {
                        *slot = inputs.get(s)?;
                    }
                }
                let (out, scratch) = work.split_at_mut(dst.len as usize);
                channel_pair_with(&a, &b, &slices, out, rows, scratch, schedule)?;
            }
            PointwiseUpsamplePart {
                src,
                dst,
                weights: w,
                bias,
                first_channel,
                plane,
                silu,
                ..
            }
            | PointwisePart {
                src,
                dst,
                weights: w,
                bias,
                first_channel,
                plane,
                silu,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let source = inputs.get(src)?;
                let (weights, bias) = (w.read(weights)?, bias.read(weights)?);
                let plane = plane as usize;
                let width = match *self {
                    PointwiseUpsamplePart { width, .. } => Some(width as usize),
                    _ => None,
                };
                let source_plane = if let Some(w) = width {
                    if w == 0 || !plane.is_multiple_of(4) || !(plane / 4).is_multiple_of(w) {
                        return Err(Error::InvalidShape);
                    }
                    plane / 4
                } else {
                    plane
                };
                let first = first_channel as usize;
                if plane == 0
                    || bias.is_empty()
                    || source.is_empty()
                    || !source.len().is_multiple_of(source_plane)
                    || bias.len().checked_mul(plane) != Some(out.len())
                    || !weights.len().is_multiple_of(bias.len())
                {
                    return Err(Error::InvalidShape);
                }
                let channels = weights.len() / bias.len();
                let end = first
                    .checked_add(source.len() / source_plane)
                    .ok_or(Error::SizeOverflow)?;
                if end > channels {
                    return Err(Error::InvalidShape);
                }
                #[cfg(all(feature = "esp32p4-fp", target_arch = "riscv32"))]
                if width.is_none()
                    && (crate::conv::p4::Projection {
                        weights: &weights[first..],
                        row_stride: channels,
                        bias: (first == 0).then_some(bias),
                        use_silu: end == channels && silu,
                    })
                    .run(&[source], out, plane, schedule)
                {
                    return Ok(());
                }
                let cost = plane.saturating_mul(end - first);
                schedule
                    .executor
                    .for_each(out, plane, cost, schedule.checkpoint, &|ch, o| {
                        let b = bias[ch];
                        let row = &weights[ch * channels..][..channels];
                        if first == 0 {
                            o.fill(b);
                        }
                        if let Some(width) = width {
                            for (&w, values) in row[first..end]
                                .iter()
                                .zip(source.chunks_exact(source_plane))
                            {
                                for (twice, src_row) in o
                                    .chunks_exact_mut(4 * width)
                                    .zip(values.chunks_exact(width))
                                {
                                    for row in twice.chunks_exact_mut(2 * width) {
                                        for (pair, &v) in row.chunks_exact_mut(2).zip(src_row) {
                                            pair[0] = crate::conv::pointwise_mac(pair[0], w, v);
                                            pair[1] = crate::conv::pointwise_mac(pair[1], w, v);
                                        }
                                    }
                                }
                            }
                        } else {
                            crate::conv::add_pointwise(o, &row[first..end], source);
                        }
                        if end == channels && silu {
                            for v in o {
                                *v = crate::silu(*v);
                            }
                        }
                    });
            }
            Add { left, right, dst } | Mul { left, right, dst } => {
                let (inputs, out) = separate(arena, dst)?;
                let a = inputs.get(left)?;
                let b = inputs.get(right)?;
                if a.len() != out.len() || b.len() != out.len() {
                    return Err(Error::Length);
                }
                if matches!(self, Add { .. }) {
                    for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
                        *o = a + b;
                    }
                } else {
                    for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
                        *o = a * b;
                    }
                }
            }
            Scale { src, dst, value } => {
                let (inputs, out) = separate(arena, dst)?;
                let a = inputs.get(src)?;
                if a.len() != out.len() {
                    return Err(Error::Length);
                }
                for (o, &v) in out.iter_mut().zip(a) {
                    *o = v * value;
                }
            }
            Sigmoid { src, dst } => {
                let (inputs, out) = separate(arena, dst)?;
                let a = inputs.get(src)?;
                if a.len() != out.len() {
                    return Err(Error::Length);
                }
                for (o, &v) in out.iter_mut().zip(a) {
                    *o = sigmoid(v);
                }
            }
            CopyBlocks {
                src,
                dst,
                from_block,
                to_block,
                from,
                to,
                count,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let a = inputs.get(src)?;
                let [fb, tb, f, t, c] = [from_block, to_block, from, to, count].map(|x| x as usize);
                if fb == 0
                    || tb == 0
                    || f > fb
                    || t > tb
                    || c > fb - f
                    || c > tb - t
                    || !a.len().is_multiple_of(fb)
                    || !out.len().is_multiple_of(tb)
                    || a.len() / fb != out.len() / tb
                {
                    return Err(Error::InvalidShape);
                }
                for (o, i) in out.chunks_exact_mut(tb).zip(a.chunks_exact(fb)) {
                    o[t..t + c].copy_from_slice(&i[f..f + c]);
                }
            }
            Pool {
                src,
                dst,
                chw,
                kernel,
                stride,
                pad,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let a = inputs.get(src)?;
                let i = image(chw);
                let [kh, kw] = pair(kernel);
                let [sy, sx] = pair(stride);
                let [py, px] = pair(pad);
                let o =
                    Conv2d::new(i, i.channels, [kh, kw], [sy, sx], [py, px], i.channels)?.output();
                if a.len() != i.elements()? || out.len() != o.elements()? {
                    return Err(Error::Length);
                }
                let plane = o.height * o.width;
                schedule.executor.for_each(
                    out,
                    plane,
                    plane.saturating_mul(kh * kw),
                    schedule.checkpoint,
                    &|ch, out_plane| {
                        let in_plane = &a[ch * i.height * i.width..][..i.height * i.width];
                        for (y, row) in out_plane.chunks_exact_mut(o.width).enumerate() {
                            let y0 = (y * sy).saturating_sub(py).min(i.height);
                            let y1 = (y * sy + kh).saturating_sub(py).min(i.height);
                            for (x, v) in row.iter_mut().enumerate() {
                                let x0 = (x * sx).saturating_sub(px).min(i.width);
                                let x1 = (x * sx + kw).saturating_sub(px).min(i.width);
                                let mut max = f32::NEG_INFINITY;
                                for iy in y0..y1 {
                                    for &val in &in_plane[iy * i.width + x0..iy * i.width + x1] {
                                        max = max.max(val);
                                    }
                                }
                                *v = max;
                            }
                        }
                    },
                );
            }
            Upsample2x { src, dst, chw } => {
                let (inputs, out) = separate(arena, dst)?;
                let a = inputs.get(src)?;
                let i = image(chw);
                if a.len() != i.elements()? || a.len().checked_mul(4) != Some(out.len()) {
                    return Err(Error::Length);
                }
                for (line, rows) in a
                    .chunks_exact(i.width)
                    .zip(out.chunks_exact_mut(4 * i.width))
                {
                    let (top, bottom) = rows.split_at_mut(2 * i.width);
                    for (&x, pair) in line.iter().zip(top.chunks_exact_mut(2)) {
                        pair.fill(x);
                    }
                    bottom.copy_from_slice(top);
                }
            }
            TransposeLast {
                src,
                dst,
                rows,
                cols,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let a = inputs.get(src)?;
                let (r, c) = (rows as usize, cols as usize);
                let size = matrix_size(r, c)?;
                if a.len() != out.len() || !a.len().is_multiple_of(size) {
                    return Err(Error::Length);
                }
                for (m, o) in a.chunks_exact(size).zip(out.chunks_exact_mut(size)) {
                    for i in 0..r {
                        for j in 0..c {
                            o[j * r + i] = m[i * c + j];
                        }
                    }
                }
            }
            MatMul {
                left,
                right,
                dst,
                m,
                k,
                n,
            } => {
                let (inputs, out) = separate(arena, dst)?;
                let a = inputs.get(left)?;
                let b = inputs.get(right)?;
                let [m, k, n] = [m, k, n].map(|x| x as usize);
                let (na, nb, no) = (matrix_size(m, k)?, matrix_size(k, n)?, matrix_size(m, n)?);
                if !out.len().is_multiple_of(no)
                    || (out.len() / no).checked_mul(na) != Some(a.len())
                    || (out.len() / no).checked_mul(nb) != Some(b.len())
                {
                    return Err(Error::Length);
                }
                for ((a, b), o) in a
                    .chunks_exact(na)
                    .zip(b.chunks_exact(nb))
                    .zip(out.chunks_exact_mut(no))
                {
                    schedule.executor.for_each(
                        o,
                        n,
                        n.saturating_mul(k),
                        schedule.checkpoint,
                        &|idx, row| {
                            let a = &a[idx * k..][..k];
                            row.fill(0.0);
                            for (&v, br) in a.iter().zip(b.chunks_exact(n)) {
                                for (sum, &w) in row.iter_mut().zip(br) {
                                    *sum += v * w;
                                }
                            }
                        },
                    );
                }
            }
            Attention {
                q,
                k,
                v,
                dst,
                shape,
                scale,
            } => {
                let [heads, depth, channels, queries, keys] = shape.map(|x| x as usize);
                let scratch = shape[4]
                    .checked_mul(crate::attention::QUERY_TILE as u32)
                    .ok_or(Error::SizeOverflow)?;
                let owned = Span {
                    start: dst.start,
                    len: dst.len.checked_add(scratch).ok_or(Error::SizeOverflow)?,
                };
                let (sources, buffer) = separate(arena, owned)?;
                let (out, work) = buffer.split_at_mut(dst.len as usize);
                crate::attention::Shape {
                    heads,
                    depth,
                    channels,
                    queries,
                    keys,
                }
                .run(
                    [sources.get(q)?, sources.get(k)?, sources.get(v)?],
                    out,
                    work,
                    scale,
                    &mut *schedule.checkpoint,
                )?;
            }
            Softmax { src, dst, width } => {
                let (inputs, out) = separate(arena, dst)?;
                let a = inputs.get(src)?;
                let width = width as usize;
                if width == 0 || a.len() != out.len() || !a.len().is_multiple_of(width) {
                    return Err(Error::Length);
                }
                for (input, row) in a.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
                    let max = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.;
                    for (x, &v) in row.iter_mut().zip(input) {
                        *x = libm::expf(v - max);
                        sum += *x;
                    }
                    for x in row {
                        *x /= sum;
                    }
                }
            }
        }
        Ok(())
    }
}

fn matrix_size(a: usize, b: usize) -> Result<usize, Error> {
    if a == 0 || b == 0 {
        return Err(Error::InvalidShape);
    }
    a.checked_mul(b).ok_or(Error::SizeOverflow)
}

/// Layout: magic, arena/input.start/input.len/output_count/plan_bytes/weight_count as
/// little-endian u32, output span pairs, postcard operations, padding to 4, and FP32 weights.
#[derive(Clone, Copy)]
pub struct Model<'a> {
    words: &'a [u32],
    ops: &'a [u8],
    weights: &'a [f32],
}

impl<'a> Model<'a> {
    /// The model must start at a four-byte-aligned address (e.g. a mapped partition).
    pub fn load(bytes: &'a [u8]) -> Result<Self, Error> {
        if !cfg!(target_endian = "little") || bytes.get(..8) != Some(MAGIC) {
            return Err(Error::InvalidModel);
        }
        let header = bytes.get(8..32).ok_or(Error::InvalidModel)?;
        let header: &[u32] = bytemuck::try_cast_slice(header).map_err(|_| Error::InvalidModel)?;
        let n = header[3] as usize;
        let end = 32usize
            .checked_add(n.checked_mul(8).ok_or(Error::SizeOverflow)?)
            .ok_or(Error::SizeOverflow)?;
        let words = bytemuck::try_cast_slice(bytes.get(8..end).ok_or(Error::InvalidModel)?)
            .map_err(|_| Error::InvalidModel)?;
        let op_end = end
            .checked_add(header[4] as usize)
            .ok_or(Error::SizeOverflow)?;
        let ops = bytes.get(end..op_end).ok_or(Error::InvalidModel)?;
        let start = op_end
            .checked_next_multiple_of(4)
            .ok_or(Error::SizeOverflow)?;
        let weights: &[f32] =
            bytemuck::try_cast_slice(bytes.get(start..).ok_or(Error::InvalidModel)?)
                .map_err(|_| Error::InvalidModel)?;
        if weights.len() != header[5] as usize {
            return Err(Error::InvalidModel);
        }
        let model = Self {
            words,
            ops,
            weights,
        };
        if model.input().range()?.end > model.arena_elements() {
            return Err(Error::InvalidModel);
        }
        if model.input().len == 0 {
            model.input_elements()?;
        }
        for i in 0..model.output_count() {
            if model.output(i)?.range()?.end > model.arena_elements() {
                return Err(Error::InvalidModel);
            }
        }
        Ok(model)
    }
    pub fn input(&self) -> Span {
        Span {
            start: self.words[1],
            len: self.words[2],
        }
    }
    /// Logical FP32 input size. A streamed plan has an empty resident input span.
    pub fn input_elements(&self) -> Result<usize, Error> {
        if self.input().len != 0 {
            return Ok(self.input().len as usize);
        }
        match self.operations().next().transpose()? {
            #[cfg(feature = "video")]
            Some(Op::InputVideoPool { cthw, .. }) => {
                crate::conv::video::size(&cthw.map(|v| v as usize))
            }
            Some(Op::InputConvPairRows { chw, .. }) => image(chw).elements(),
            _ => Err(Error::InvalidModel),
        }
    }
    pub fn output_count(&self) -> usize {
        self.words[3] as usize
    }
    pub fn output(&self, index: usize) -> Result<Span, Error> {
        if index >= self.output_count() {
            return Err(Error::Length);
        }
        let i = 6 + 2 * index;
        Ok(Span {
            start: self.words[i],
            len: self.words[i + 1],
        })
    }
    pub fn arena_elements(&self) -> usize {
        self.words[0] as usize
    }
    pub fn input_mut<'b>(&self, arena: &'b mut [f32]) -> Result<&'b mut [f32], Error> {
        if self.input().len == 0 {
            return Err(Error::ReadFailed);
        }
        arena.get_mut(self.input().range()?).ok_or(Error::Length)
    }
    /// Decode plan metadata without executing operators or allocating the arena.
    pub fn operations(&self) -> impl Iterator<Item = Result<Op, Error>> + '_ {
        decode_plan(self.ops)
    }

    pub fn run(&self, arena: &mut [f32]) -> Result<(), Error> {
        self.run_with(arena, || {})
    }

    /// Fetch FP32 values by flat input element offset. Fill the complete
    /// destination or return an error. Image plans request CHW row bands.
    /// Video plans read CTHW planes in time-major, then channel order.
    pub fn run_from_reader(
        &self,
        arena: &mut [f32],
        read: impl FnMut(usize, &mut [f32]) -> Result<(), Error>,
        completed: impl FnMut(),
        checkpoint: impl FnMut(),
    ) -> Result<(), Error> {
        self.run_from_reader_scheduled(arena, read, completed, checkpoint, &SerialPlanes)
    }

    /// Execute a streamed input plan with a shared synchronous plane executor.
    pub fn run_from_reader_scheduled(
        &self,
        arena: &mut [f32],
        mut read: impl FnMut(usize, &mut [f32]) -> Result<(), Error>,
        mut completed: impl FnMut(),
        mut checkpoint: impl FnMut(),
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        let arena = arena
            .get_mut(..self.arena_elements())
            .ok_or(Error::ScratchTooSmall {
                required: self.arena_elements(),
            })?;
        if self.input().len != 0 {
            read(0, self.input_mut(arena)?)?;
            return self.run_scheduled(arena, completed, checkpoint, executor);
        }
        let mut ops = self.operations();
        let mut schedule = Schedule {
            executor,
            checkpoint: &mut checkpoint,
        };
        match ops.next().transpose()? {
            Some(Op::InputConvPairRows {
                dst,
                scratch,
                chw,
                first,
                next,
                rows,
            }) => {
                let first = first.layer(image(chw), self.weights)?;
                let next = next.layer(first.shape().output(), self.weights)?;
                let [output, scratch] = arena
                    .get_disjoint_mut([dst.range()?, scratch.range()?])
                    .map_err(|_| Error::InvalidModel)?;
                crate::conv::channel_pair_from_reader(
                    &first,
                    &next,
                    &mut read,
                    output,
                    rows as usize,
                    scratch,
                    &mut schedule,
                )?;
            }
            #[cfg(feature = "video")]
            Some(Op::InputVideoPool {
                dst,
                scratch,
                cthw,
                weights,
                bias,
            }) => {
                let [out, ring] = arena
                    .get_disjoint_mut([dst.range()?, scratch.range()?])
                    .map_err(|_| Error::InvalidModel)?;
                let stem = crate::conv::video::Stem {
                    cthw: cthw.map(|v| v as usize),
                    weights: weights.read(self.weights)?,
                    bias: bias.read(self.weights)?,
                    relu: true,
                };
                stem.run_from_reader(read, out, ring, &mut schedule)?;
            }
            _ => return Err(Error::InvalidModel),
        }
        completed();
        for op in ops {
            op?.execute_with(self.weights, arena, &mut schedule)?;
            completed();
        }
        Ok(())
    }

    /// Notify the caller after each operation, e.g. to yield to the RTOS.
    pub fn run_with(&self, arena: &mut [f32], completed: impl FnMut()) -> Result<(), Error> {
        self.run_with_callbacks(arena, completed, || {})
    }

    /// The completed hook runs once per operation. The checkpoint hook also runs
    /// within expensive operations, allowing a caller to yield on a time budget.
    pub fn run_with_callbacks(
        &self,
        arena: &mut [f32],
        completed: impl FnMut(),
        checkpoint: impl FnMut(),
    ) -> Result<(), Error> {
        self.run_scheduled(arena, completed, checkpoint, &SerialPlanes)
    }

    /// Execute a resident-input plan using independent output planes.
    pub fn run_scheduled(
        &self,
        arena: &mut [f32],
        mut completed: impl FnMut(),
        mut checkpoint: impl FnMut(),
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        let mut schedule = Schedule {
            executor,
            checkpoint: &mut checkpoint,
        };
        let arena = arena
            .get_mut(..self.arena_elements())
            .ok_or(Error::ScratchTooSmall {
                required: self.arena_elements(),
            })?;
        for op in self.operations() {
            op?.execute_with(self.weights, arena, &mut schedule)?;
            completed();
        }
        Ok(())
    }
}
