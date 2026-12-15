use super::{Compiler, Node, axis, elems, reader::Attr, strides};
use anyhow::{Context, Result, ensure};
use nomi::qgraph::{
    Op,
    tensor::TensorOp,
    wide::{Binary, Operand},
};

impl Compiler<'_> {
    pub(super) fn tensor_op(&mut self, n: &Node) -> Result<Option<Op>> {
        let x = &n.ins[0];
        let y = &n.outs[0];
        let wide = self.g.vals[x].dtype == 5;
        let shape = &self.shapes[x];
        // Fused and aliased steps may not have materialized spans for x or y.
        let op = match n.op.as_str() {
            "Resize" if n.text("mode")? == "linear" => {
                ensure!(!wide && self.g.vals[y].dtype == 3 && self.exp(x)? == self.exp(y)?);
                let to = &self.shapes[y];
                TensorOp::Bilinear {
                    src: self.spans[x],
                    dst: self.spans[y],
                    hwc: [shape[1] as u32, shape[2] as u32, shape[3] as u32],
                    output: [to[1] as u32, to[2] as u32],
                }
            }
            "ReduceMean" => {
                let axes = self.g.constants[&n.ins[1]].ints()?;
                if axes == [1, 2] || (shape.len() == 3 && axes == [1]) {
                    return Ok(None);
                }
                ensure!(axes.len() == 1 && self.g.vals[x].dtype == self.g.vals[y].dtype);
                let a = axis(axes[0], shape.len())?;
                TensorOp::Reduce {
                    src: self.spans[x],
                    dst: self.spans[y],
                    axis_len: shape[a] as u32,
                    inner: elems(&shape[a + 1..])?.try_into()?,
                    wide,
                    factor: 2f32.powi(self.exp(x)? - self.exp(y)?) / shape[a] as f32,
                }
            }
            "Add" | "Mul" | "Sub" | "Div" => {
                let b = &n.ins[1];
                let constant = self.g.constants.get(b);
                let bd = if let Some(t) = constant {
                    &t.dims
                } else {
                    &self.shapes[b]
                };
                let trailing = &bd[bd.iter().take_while(|&&v| v == 1).count()..];
                let compact = shape == &self.shapes[y] && shape.ends_with(trailing);
                let fallback = match n.op.as_str() {
                    "Add" => !compact || (!wide && constant.is_none() && bd != shape),
                    "Mul" => !compact || (!wide && constant.is_some() && !trailing.is_empty()),
                    _ => !compact || !wide,
                };
                if !fallback {
                    return Ok(None);
                }
                ensure!(
                    self.g.vals[y].dtype == self.g.vals[x].dtype
                        && constant
                            .map(|t| t.dtype)
                            .unwrap_or_else(|| self.g.vals[b].dtype)
                            == self.g.vals[x].dtype
                );
                let aexp = self.exp(x)?;
                let bexp = self.exp(b)?;
                let out_exp = self.exp(y)?;
                let (kind, exp) = match n.op.as_str() {
                    "Add" => {
                        ensure!(aexp == bexp);
                        (Binary::Add, 0)
                    }
                    "Sub" => {
                        ensure!(aexp == bexp);
                        (Binary::Sub, 0)
                    }
                    "Mul" => (Binary::Mul, aexp + bexp - out_exp),
                    _ => (Binary::Div, aexp - bexp - out_exp),
                };
                let make_strides = |d: &[usize]| -> Result<[u32; 5]> {
                    let mut result = [0; 5];
                    for ((o, &len), s) in result[5 - d.len()..].iter_mut().zip(d).zip(strides(d)?) {
                        if len != 1 {
                            *o = s.try_into()?
                        }
                    }
                    Ok(result)
                };
                let lhs = make_strides(shape)?;
                let rhs = make_strides(bd)?;
                let output = &self.shapes[y];
                let mut dims = [1; 5];
                for (o, &v) in dims[5 - output.len()..].iter_mut().zip(output) {
                    *o = v.try_into()?
                }
                let right = if let Some(t) = constant {
                    Operand::Constant(self.store(t.raw, 2)?)
                } else {
                    Operand::Tensor(self.spans[b])
                };
                TensorOp::Broadcast {
                    left: self.spans[x],
                    right,
                    dst: self.spans[y],
                    shape: dims,
                    lhs,
                    rhs,
                    kind,
                    wide,
                    scale: 2f32.powi(exp),
                }
            }
            // Byte ReLU can rescale using the same lookup path as requantization.
            "Relu" if !wide && self.g.vals[y].dtype == 3 => return Ok(None),
            "Clip" | "Relu" => {
                ensure!(wide && self.g.vals[y].dtype == 5 && self.exp(x)? == self.exp(y)?);
                let (low, high) = if n.op == "Relu" {
                    (0, i16::MAX)
                } else {
                    let bound = |i: usize| -> Result<i16> {
                        let t = self
                            .g
                            .constants
                            .get(n.ins.get(i).context("clip bound")?)
                            .context("clip constant")?;
                        ensure!(t.dtype == 5 && t.exp == [self.exp(x)?]);
                        Ok(i16::from_le_bytes(t.raw.try_into()?))
                    };
                    (bound(1)?, bound(2)?)
                };
                TensorOp::Clip {
                    src: self.spans[x],
                    dst: self.spans[y],
                    low,
                    high,
                }
            }
            "InverseSigmoid" => {
                ensure!(wide && self.g.vals[y].dtype == 5);
                let Some(Attr::Float(epsilon)) = n.attrs.get("eps") else {
                    anyhow::bail!("missing logit epsilon")
                };
                ensure!(*epsilon > 0. && *epsilon < 1.);
                TensorOp::Logit {
                    src: self.spans[x],
                    dst: self.spans[y],
                    input_scale: 2f32.powi(self.exp(x)?),
                    output_scale: 2f32.powi(-self.exp(y)?),
                    epsilon: *epsilon,
                }
            }
            "Softmax" if wide => {
                ensure!(
                    self.g.vals[y].dtype == 1
                        && axis(n.int("axis")?, shape.len())? + 1 == shape.len()
                );
                let width = *shape.last().context("softmax width")? as u32;
                let unit = 2f32.powi(self.exp(x)?);
                ensure!(unit.is_normal() && self.rounding == nomi::quant::Rounding::HalfEven);
                let high_len = ((88. / (256. * unit)) as usize).min(256) + 2;
                let table: Vec<f32> = (0..512)
                    .map(|i| {
                        if i < 256 {
                            super::exp::p4_exp_neg(-(i as f32) * unit)
                        } else if i - 256 < high_len {
                            super::exp::p4_exp_neg(-((i - 256) as f32) * (256. * unit))
                        } else {
                            0.
                        }
                    })
                    .collect();
                TensorOp::Softmax16 {
                    src: self.spans[x],
                    dst: self.spans[y],
                    width,
                    tables: self.store(bytemuck::cast_slice(&table), 4)?,
                }
            }
            "QuantizeLinear" if self.g.vals[x].dtype == 1 && self.g.vals[y].dtype == 5 => {
                TensorOp::Quantize16 {
                    src: self.spans[x],
                    dst: self.spans[y],
                    scale: 2f32.powi(-self.exp(y)?),
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(Op::Tensor(op)))
    }
}
