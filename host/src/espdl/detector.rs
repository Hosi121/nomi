use super::{Compiler, Node, reader::Attr};
use anyhow::{Context, Result, ensure};
use nomi::qgraph::{Op, detector::DetectorOp, wide::Operand};

impl Compiler<'_> {
    pub(super) fn detector_op(&mut self, n: &Node) -> Result<Option<Op>> {
        let x = &n.ins[0];
        let y = &n.outs[0];
        let op = match n.op.as_str() {
            "ProposalIndices" => DetectorOp::ProposalIndices {
                logits: self.spans[x],
                dst: self.spans[y],
                classes: self.shapes[x][2] as u32,
            },
            "ProposalGather" => {
                let b = &n.ins[1];
                let output = self.g.vals[y].dtype;
                ensure!(matches!(output, 3 | 5));
                let (source, dtype) = if let Some(t) = self.g.constants.get(b) {
                    let (raw, dtype) = (t.raw, t.dtype);
                    (Operand::Constant(self.store(raw, 2)?), dtype)
                } else {
                    (Operand::Tensor(self.spans[b]), self.g.vals[b].dtype)
                };
                ensure!(matches!(dtype, 3 | 5));
                DetectorOp::Gather {
                    indices: self.spans[x],
                    source,
                    dst: self.spans[y],
                    cols: self.shapes[y][2] as u32,
                    wide: dtype == 5,
                    out16: output == 5,
                    anchor: n.int("anchor")? != 0,
                    shift: (self.exp(y)? - self.exp(b)?).try_into()?,
                }
            }
            "TopKValues" => {
                ensure!(
                    self.g.vals[x].dtype == 5
                        && self.g.vals[y].dtype == 5
                        && self.exp(x)? == self.exp(y)?
                );
                DetectorOp::TopValues {
                    src: self.spans[x],
                    dst: self.spans[y],
                    cols: *self.shapes[x].last().context("top-k width")? as u32,
                    k: *self.shapes[y].last().context("top-k output width")? as u32,
                }
            }
            "DFineBoxDecode" => {
                let b = &n.ins[1];
                ensure!([x, b, y].iter().all(|v| self.g.vals[*v].dtype == 5));
                let rs = self.g.constants[&n.ins[2]].floats()?[0].abs();
                ensure!(rs > 0. && rs.is_finite());
                DetectorOp::Boxes {
                    points: self.spans[x],
                    distance: self.spans[b],
                    dst: self.spans[y],
                    scales: [
                        2f32.powi(self.exp(x)?),
                        2f32.powi(self.exp(b)?),
                        2f32.powi(-self.exp(y)?),
                    ],
                    reg_scale: rs,
                }
            }
            "MSDeformableAttention" => {
                let l = &n.ins[1];
                let p = &n.ins[2];
                let shape = &self.shapes[x];
                ensure!(
                    self.g.vals[x].dtype == 3
                        && self.g.vals[l].dtype == 5
                        && self.g.vals[p].dtype == 1
                        && self.g.vals[y].dtype == 5
                        && shape[3] <= 64
                );
                let sizes = n.ints("spatial_shapes")?;
                let ps = n.ints("num_points_list")?;
                let levels =
                    std::array::from_fn(|i| [sizes[2 * i] as u32, sizes[2 * i + 1] as u32]);
                DetectorOp::Deformable {
                    values: self.spans[x],
                    locations: self.spans[l],
                    probs: self.spans[p],
                    dst: self.spans[y],
                    levels,
                    points: std::array::from_fn(|i| ps[i] as u32),
                    heads: shape[2] as u32,
                    width: shape[3] as u32,
                    scales: [
                        2f32.powi(self.exp(x)?),
                        2f32.powi(self.exp(l)?),
                        2f32.powi(-self.exp(y)?),
                    ],
                }
            }
            "GatedLayerNorm" => {
                let a = &n.ins[1];
                let b = &n.ins[2];
                ensure!(
                    [x, a, b, y].iter().all(|v| self.g.vals[*v].dtype == 5)
                        && self.shapes[y].last().is_some_and(|&c| c <= 256)
                );
                let Some(Attr::Float(epsilon)) = n.attrs.get("epsilon") else {
                    anyhow::bail!("missing gate normalization epsilon")
                };
                ensure!(epsilon.is_finite() && *epsilon > 0.);
                let gamma = self.g.constants[&n.ins[3]].raw;
                let beta = self.g.constants[&n.ins[4]].raw;
                let scales = [
                    2f32.powi(self.exp(a)?),
                    2f32.powi(self.exp(b)?),
                    2f32.powi(self.exp(&n.ins[3])?),
                    2f32.powi(self.exp(&n.ins[4])?),
                    2f32.powi(-self.exp(y)?),
                ];
                let exp = self.exp(x)?;
                let gate_scale = 2f32.powi(exp);
                let limit = ((18. / gate_scale + 1.) as usize).min(32768);
                let mut shift = 0;
                while (limit >> shift) > 8192 {
                    shift += 1
                }
                let sigmoid = if let Some(&s) = self.sigmoid_tables.get(&exp) {
                    s
                } else {
                    let table: Vec<f32> = (0..(limit >> shift) + 2)
                        .map(|i| {
                            1. / (1. + super::exp::p4_exp_neg(-((i << shift) as f32) * gate_scale))
                        })
                        .collect();
                    let s = self.store(bytemuck::cast_slice(&table), 4)?;
                    self.sigmoid_tables.insert(exp, s);
                    s
                };
                DetectorOp::GatedNorm {
                    gate: self.spans[x],
                    a: self.spans[a],
                    b: self.spans[b],
                    dst: self.spans[y],
                    gamma: self.store(gamma, 2)?,
                    beta: self.store(beta, 2)?,
                    sigmoid,
                    shift,
                    scales,
                    epsilon: *epsilon,
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(Op::Detector(op)))
    }
}
