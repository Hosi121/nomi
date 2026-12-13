use super::{Compiler, Node, reader::Attr};
use anyhow::{Context, Result, ensure};
use nomi::qgraph::{Op, transformer::TransformerOp};

impl Compiler<'_> {
    pub(super) fn private_attention_operand(&self, value: &str, input: usize) -> bool {
        if self.g.outputs.iter().any(|o| o == value) {
            return false;
        }
        let mut consumers = self
            .g
            .nodes
            .iter()
            .filter(|n| n.ins.iter().any(|s| s == value));
        let Some(user) = consumers.next() else {
            return false;
        };
        user.op == "Attention"
            && user.ins.len() == 3
            && user.ins[input] == value
            && user.ins.iter().filter(|&s| s == value).count() == 1
            && (input != 1 || self.blocked_values.contains(&user.ins[2]))
            && consumers.next().is_none()
    }

    pub(super) fn transformer_op(&mut self, n: &Node) -> Result<Option<Op>> {
        if n.op == "Attention" {
            let x = &n.ins[0];
            let y = &n.outs[0];
            let shape = &self.shapes[x];
            let heads = shape[1] as u32;
            let width = shape[3] as u32;
            let wide = self.g.vals[x].dtype == 5;
            ensure!(
                self.rounding == nomi::quant::Rounding::HalfEven
                    && n.ins.len() == 3
                    && n.ins
                        .iter()
                        .all(|v| self.g.vals[v].dtype == self.g.vals[y].dtype)
                    && width <= 64,
                "expected P4 symmetric unmasked attention"
            );
            for attr in n.attrs.keys() {
                ensure!(
                    matches!(attr.as_str(), "quant_type" | "scale"),
                    "unsupported attention attribute {attr}"
                );
            }
            let scale = match n.attrs.get("scale") {
                Some(Attr::Float(s)) if s.is_finite() && *s > 0. => *s,
                None => 1. / (width as f32).sqrt(),
                _ => anyhow::bail!("invalid Attention scale"),
            };
            let logit = scale * 2f32.powi(self.exp(x)? + self.exp(&n.ins[1])?);
            let table = if let Some(s) = self.attention_exp {
                s
            } else {
                let mut floats: Vec<f32> = (0..=1024)
                    .map(|i| (-f64::from(i) / 64.).exp() as f32)
                    .collect();
                for i in 1025..2048 {
                    floats.push(floats[i - 1024] * floats[1024]);
                }
                let s = self.store(bytemuck::cast_slice(&floats), 4)?;
                self.attention_exp = Some(s);
                s
            };
            let mut shift = 0u8;
            while shift < 21 && (1u32 << (shift + 1)) as f32 <= (16. / 255.) / logit {
                shift += 1;
            }
            let scores: Vec<u8> = if wide {
                vec![]
            } else {
                (0..512)
                    .map(|i| {
                        let d = (i * (1 << shift)) as f32 * logit;
                        let pos = (d * 64.).min(1024.);
                        let j = pos as usize;
                        let t = |j: usize| (-(j as f64) / 64.).exp() as f32;
                        let v = if j == 1024 {
                            t(j)
                        } else {
                            t(j) + (t(j + 1) - t(j)) * (pos - j as f32)
                        };
                        (v * 127. + 0.5) as u8
                    })
                    .collect()
            };
            let attention = nomi::qgraph::attention::Attention {
                qkv: [self.spans[x], self.spans[&n.ins[1]], self.spans[&n.ins[2]]],
                dst: self.spans[y],
                heads,
                width,
                wide,
                exp_table: table,
                score_table: self.store(&scores, 1)?,
                index_shift: shift,
                logit_scale: logit,
                value_scale: 2f32.powi(self.exp(&n.ins[2])?),
                output_scale: 2f32.powi(-self.exp(y)?),
            };
            return Ok(Some(if self.blocked_values.contains(&n.ins[2]) {
                ensure!(self.shapes[&n.ins[2]] == self.shapes[x]);
                if self.blocked_keys.contains(&n.ins[1]) {
                    ensure!(!wide);
                    Op::BlockedKeyValueAttention(attention)
                } else {
                    Op::BlockedAttention(attention)
                }
            } else {
                Op::Attention(attention)
            }));
        }
        if !matches!(n.op.as_str(), "LayerNormalization" | "RotaryEmbedding") {
            return Ok(None);
        }
        let x = &n.ins[0];
        let y = &n.outs[0];
        let src = self.spans[x];
        let dst = self.spans[y];
        let a = &self.g.constants[&n.ins[1]];
        let b = &self.g.constants[&n.ins[2]];
        let e = self.exp(x)?;
        let ey = self.exp(y)?;
        let (ea, eb) = (a.exp[0], b.exp[0]);
        let wide = self.g.vals[x].dtype == 5;
        ensure!(self.g.vals[x].dtype == self.g.vals[y].dtype);
        let (a, b) = (a.raw, b.raw);
        let a = self.store(a, 2)?;
        let b = self.store(b, 2)?;
        let op = if n.op == "RotaryEmbedding" {
            ensure!(!wide && ea == eb);
            for key in ["interleaved", "num_heads", "rotary_embedding_dim"] {
                if n.attrs.contains_key(key) {
                    ensure!(n.int(key)? == 0);
                }
            }
            let width = self.shapes[x][3].try_into()?;
            let shift = (ey - e - ea).try_into()?;
            if width == 64
                && a.len as usize == self.shapes[x][2] * 64
                && self.private_attention_operand(y, 1)
            {
                self.blocked_keys.insert(y.clone());
                TransformerOp::RotaryKeys {
                    src,
                    dst,
                    cos: a,
                    sin: b,
                    width,
                    shift,
                }
            } else {
                TransformerOp::Rotary {
                    src,
                    dst,
                    cos: a,
                    sin: b,
                    width,
                    shift,
                }
            }
        } else {
            let Some(Attr::Float(epsilon)) = n.attrs.get("epsilon") else {
                anyhow::bail!("expected LayerNormalization epsilon")
            };
            ensure!(
                *epsilon >= 0.
                    && epsilon.is_finite()
                    && self.shapes[x].last().context("empty input")? <= &65535
            );
            TransformerOp::LayerNorm {
                src,
                dst,
                gain: a,
                bias: b,
                wide,
                input_scale: 2f32.powi(e),
                gain_scale: 2f32.powi(ea - ey),
                bias_scale: 2f32.powi(eb - ey),
                epsilon: *epsilon,
            }
        };
        Ok(Some(Op::Transformer(op)))
    }
}
