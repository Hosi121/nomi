//! Lower mixed-width tensors to byte-addressed plans with prepacked constants.
use super::{Compiler, Node, elems, geometry};
use anyhow::{Context, Result, bail, ensure};
use nomi::qgraph::{
    Op,
    wide::{Binary, Operand, WideOp},
};

impl Compiler<'_> {
    pub(super) fn wide_op(&mut self, n: &Node) -> Result<Option<Op>> {
        let x = &n.ins[0];
        let y = &n.outs[0];
        let a16 = self.g.vals[x].dtype == 5;
        let b16 = self.g.vals[y].dtype == 5;
        if !a16 && !b16 && n.op != "DilatedConv" {
            return Ok(None);
        }
        if matches!(
            n.op.as_str(),
            "Reshape"
                | "Flatten"
                | "Squeeze"
                | "Unsqueeze"
                | "Transpose"
                | "Concat"
                | "Slice"
                | "Split"
                | "SpatialPad"
        ) {
            return Ok(None);
        }
        let src = self.spans[x];
        let dst = self.spans[y];
        let shape = &self.shapes[x];
        let channels = *shape.last().context("empty input")?;
        let hwc = match shape.as_slice() {
            [1, h, w, c] => [*h, *w, *c],
            [1, w, c] => [1, *w, *c],
            _ => [1, elems(shape)? / channels, channels],
        };
        let op = match n.op.as_str() {
            "RequantizeLinear" => WideOp::Requant {
                src,
                dst,
                input16: a16,
                output16: b16,
                shift: (self.exp(y)? - self.exp(x)?).try_into()?,
            },
            "LUT" | "Sqrt" => {
                let table = self
                    .g
                    .constants
                    .get(n.text("lut")?)
                    .context("undefined 16-bit lookup table")?;
                ensure!(a16 && b16 && table.dtype == 5 && table.raw.len() >= 4);
                let intervals = table.raw.len() / 2 - 1;
                ensure!(intervals.is_power_of_two() && intervals <= 65536);
                WideOp::Lookup {
                    src,
                    dst,
                    table: self.store(table.raw, 2)?,
                }
            }
            "ReduceMean" | "AveragePool" => {
                ensure!(a16 && b16);
                let (k, s) = if n.op == "ReduceMean" {
                    ([hwc[0], hwc[1]], [1, 1])
                } else {
                    let (k, s, p) = geometry(n)?;
                    ensure!(p == [0, 0]);
                    (k, s)
                };
                let factor = (1. / elems(&k)? as f32) * 2f32.powi(self.exp(x)? - self.exp(y)?);
                WideOp::Average {
                    src,
                    dst,
                    hwc: hwc.map(|v| v as u32),
                    kernel: k.map(|v| v as u32),
                    stride: s.map(|v| v as u32),
                    factor,
                }
            }
            "Add" | "Sub" | "Mul" | "Div" => {
                let b = &n.ins[1];
                let e0 = self.exp(x)?;
                let e1 = self.exp(b)?;
                let ey = self.exp(y)?;
                ensure!(a16 && b16);
                let (kind, exp) = match n.op.as_str() {
                    "Add" => (Binary::Add, 0),
                    "Sub" => (Binary::Sub, 0),
                    "Mul" => (Binary::Mul, e0 + e1 - ey),
                    _ => (Binary::Div, e0 - e1 - ey),
                };
                let right = if let Some(t) = self.g.constants.get(b) {
                    ensure!(t.dtype == 5);
                    Operand::Constant(self.store(t.raw, 2)?)
                } else {
                    ensure!(self.g.vals[b].dtype == 5);
                    Operand::Tensor(self.spans[b])
                };
                WideOp::Binary {
                    left: src,
                    right,
                    dst,
                    kind,
                    factor: 2f32.powi(exp),
                }
            }
            "Conv" | "Gemm" | "DilatedConv" => {
                ensure!(a16 == b16 && matches!(n.ins.len(), 2 | 3));
                let gemm = n.op == "Gemm";
                let (k, s, p) = if gemm {
                    ([1, 1], [1, 1], [0, 0])
                } else {
                    geometry(n)?
                };
                let dilation = if n.op == "DilatedConv" {
                    usize::try_from(n.ints("dilations")?[1])?
                } else {
                    1
                };
                let groups = if gemm { 1 } else { n.int("group")?.try_into()? };
                let oc = *self.shapes[y].last().context("filter count")?;
                ensure!(groups == 1 || (groups == channels && oc == channels));
                let t = &self.g.constants[&n.ins[1]];
                let w8 = t.dtype == 3;
                ensure!(w8 || (t.dtype == 5 && a16));
                let ww = if w8 { 1 } else { 2 };
                let taps = elems(&[k[0], k[1], channels / groups])?;
                ensure!(
                    t.dims
                        == if groups == 1 {
                            vec![k[0], k[1], channels, oc]
                        } else {
                            vec![k[0], k[1], oc, 1]
                        }
                );
                ensure!(t.exp.len() == 1 || t.exp.len() == oc);
                let lane = if a16 { 8 } else { 16 };
                let mut filter = vec![0; t.raw.len()];
                // Complete output blocks are tap-major. The dense tail stores
                // each output filter contiguously in the exported model.
                for ch in 0..oc {
                    let base = ch / lane * lane;
                    let local = ch - base;
                    let lanes = (oc - base).min(lane);
                    for tap in 0..taps {
                        let pos = base * taps
                            + if groups == 1 && lanes < lane {
                                local * taps + tap
                            } else {
                                tap * lanes + local
                            };
                        filter[(ch * taps + tap) * ww..][..ww]
                            .copy_from_slice(&t.raw[pos * ww..][..ww]);
                    }
                }
                let bias = n
                    .ins
                    .get(2)
                    .map(|k| self.g.constants.get(k).context("constant bias"))
                    .transpose()?;
                if let Some(b) = bias {
                    ensure!(
                        b.dims == [oc]
                            && (b.exp.len() == 1 || b.exp.len() == oc)
                            && b.dtype == if a16 { 7 } else { 6 }
                    );
                }
                let mut shifts = Vec::with_capacity(oc);
                let mut biases = Vec::with_capacity(8 * oc);
                for ch in 0..oc {
                    let e = self.exp(x)? + t.exp[ch % t.exp.len()];
                    shifts.push(i8::try_from(self.exp(y)? - e)? as u8);
                    let v = if let Some(b) = bias {
                        ensure!(b.exp[ch % b.exp.len()] == e);
                        if a16 {
                            i64::from_le_bytes(b.raw[8 * ch..][..8].try_into()?)
                        } else {
                            i64::from(i32::from_le_bytes(b.raw[4 * ch..][..4].try_into()?))
                        }
                    } else {
                        0
                    };
                    biases.extend(v.to_le_bytes());
                }
                WideOp::Conv {
                    src,
                    dst,
                    filter: self.store(&filter, 16)?,
                    bias: self.store(&biases, 8)?,
                    shifts: self.store(&shifts, 1)?,
                    hwc: hwc.map(|n| n as u32),
                    kernel: k.map(|v| v as u32),
                    stride: s.map(|v| v as u32),
                    pad: p.map(|v| v as u32),
                    groups: groups.try_into()?,
                    relu: match n.text("activation")? {
                        "Linear" => false,
                        "Relu" => true,
                        v => bail!("unsupported activation {v}"),
                    },
                    weight8: w8,
                    activation8: !a16,
                    dilation: dilation.try_into()?,
                }
            }
            op => bail!("unsupported mixed-width {op}"),
        };
        Ok(Some(Op::Wide(op)))
    }
}
