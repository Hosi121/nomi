//! Read the EDL2 plaintext wrapper and the subset of espdl.fbs used in S8 models.
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Table<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> Table<'a> {
    fn bytes(self, p: usize, n: usize) -> Result<&'a [u8]> {
        self.data
            .get(p..)
            .and_then(|v| v.get(..n))
            .context("truncated FlatBuffer")
    }
    fn u32(self, p: usize) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(p, 4)?.try_into()?))
    }
    fn field(self, index: usize) -> Result<Option<usize>> {
        let offset = i32::from_le_bytes(self.bytes(self.pos, 4)?.try_into()?);
        let v = self
            .pos
            .checked_add_signed(-(i64::from(offset)) as isize)
            .context("bad vtable offset")?;
        let n = u16::from_le_bytes(self.bytes(v, 2)?.try_into()?) as usize;
        let slot = 4 + index * 2;
        if slot + 2 > n {
            return Ok(None);
        }
        let d = u16::from_le_bytes(self.bytes(v + slot, 2)?.try_into()?) as usize;
        Ok(if d == 0 {
            None
        } else {
            Some(self.pos.checked_add(d).context("field overflow")?)
        })
    }
    fn reference(self, pos: usize) -> Result<usize> {
        pos.checked_add(self.u32(pos)? as usize)
            .context("offset overflow")
    }
    fn target(self, index: usize) -> Result<Option<usize>> {
        self.field(index)?.map(|p| self.reference(p)).transpose()
    }
    fn table(self, index: usize) -> Result<Self> {
        Ok(Self {
            pos: self.target(index)?.context("missing table")?,
            ..self
        })
    }
    fn value_i32(self, i: usize) -> Result<i32> {
        self.field(i)?
            .map(|p| self.u32(p).map(|n| n as i32))
            .transpose()
            .map(|n| n.unwrap_or(0))
    }
    fn value_i64(self, i: usize) -> Result<i64> {
        Ok(if let Some(p) = self.field(i)? {
            i64::from_le_bytes(self.bytes(p, 8)?.try_into()?)
        } else {
            0
        })
    }
    fn vector(self, i: usize, width: usize) -> Result<&'a [u8]> {
        let Some(pos) = self.target(i)? else {
            return Ok(&[]);
        };
        self.bytes(
            pos + 4,
            (self.u32(pos)? as usize)
                .checked_mul(width)
                .context("vector size")?,
        )
    }
    fn refs(self, i: usize) -> Result<Vec<Self>> {
        let Some(pos) = self.target(i)? else {
            return Ok(vec![]);
        };
        self.vector(i, 4)?
            .chunks_exact(4)
            .enumerate()
            .map(|(j, _)| {
                Ok(Self {
                    pos: self.reference(pos + 4 + j * 4)?,
                    ..self
                })
            })
            .collect()
    }
    fn text_at(self, pos: usize) -> Result<String> {
        Ok(std::str::from_utf8(self.bytes(pos + 4, self.u32(pos)? as usize)?)?.to_string())
    }
    fn text(self, i: usize) -> Result<String> {
        self.target(i)?
            .map(|p| self.text_at(p))
            .transpose()
            .map(Option::unwrap_or_default)
    }
    fn strings(self, i: usize) -> Result<Vec<String>> {
        self.refs(i)?
            .into_iter()
            .map(|t| t.text_at(t.pos))
            .collect()
    }
    fn ints(self, i: usize) -> Result<Vec<i64>> {
        Ok(self
            .vector(i, 8)?
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }
}

#[derive(Clone)]
pub struct Tensor<'a> {
    pub dims: Vec<usize>,
    pub dtype: i32,
    pub exp: Vec<i32>,
    pub raw: &'a [u8],
}
impl Tensor<'_> {
    pub fn ints(&self) -> Result<Vec<i64>> {
        ensure!(self.dtype == 7);
        Ok(self
            .raw
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }
    pub fn floats(&self) -> Result<Vec<f32>> {
        ensure!(self.dtype == 1);
        Ok(self
            .raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }
}
#[derive(Clone, Debug)]
pub struct Value {
    pub dims: Vec<usize>,
    pub dtype: i32,
    pub exp: i32,
}
#[derive(Clone, Debug)]
pub enum Attr {
    Int(i64),
    Ints(Vec<i64>),
    Text(String),
    Float(f32),
}
#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub op: String,
    pub ins: Vec<String>,
    pub outs: Vec<String>,
    pub attrs: HashMap<String, Attr>,
}
impl Node {
    pub fn int_or(&self, k: &str, default: i64) -> Result<i64> {
        if self.attrs.contains_key(k) {
            self.int(k)
        } else {
            Ok(default)
        }
    }

    pub fn int(&self, k: &str) -> Result<i64> {
        match self.attrs.get(k) {
            Some(Attr::Int(v)) => Ok(*v),
            _ => bail!("missing integer {k}"),
        }
    }
    pub fn ints(&self, k: &str) -> Result<&[i64]> {
        match self.attrs.get(k) {
            Some(Attr::Ints(v)) => Ok(v),
            _ => bail!("missing vector {k}"),
        }
    }
    pub fn text(&self, k: &str) -> Result<&str> {
        match self.attrs.get(k) {
            Some(Attr::Text(v)) => Ok(v),
            _ => bail!("missing string {k}"),
        }
    }
}
#[derive(Clone)]
pub struct Graph<'a> {
    pub nodes: Vec<Node>,
    pub constants: HashMap<String, Tensor<'a>>,
    pub vals: HashMap<String, Value>,
    pub input: String,
    pub outputs: Vec<String>,
}

pub fn parse(data: &[u8]) -> Result<Graph<'_>> {
    ensure!(
        data.get(..8) == Some(b"EDL2\0\0\0\0"),
        "expected a plaintext EDL2 model"
    );
    let payload = data.get(16..).context("EDL2 header")?;
    ensure!(
        u32::from_le_bytes(data[8..12].try_into()?) as usize == payload.len(),
        "invalid EDL2 length"
    );
    let reader = Table {
        data: payload,
        pos: 0,
    };
    let root = Table {
        pos: reader.u32(0)? as usize,
        ..reader
    };
    let graph = root.table(7)?;
    let mut nodes = vec![];
    for t in graph.refs(0)? {
        let mut attrs = HashMap::new();
        for a in t.refs(5)? {
            let value = match a.value_i32(3)? {
                1 => Attr::Float(f32::from_bits(a.value_i32(4)? as u32)),
                2 => Attr::Int(a.value_i64(5)?),
                3 => Attr::Text(std::str::from_utf8(a.vector(6, 1)?)?.to_string()),
                7 => Attr::Ints(a.ints(11)?),
                v => bail!("unsupported attribute type {v}"),
            };
            ensure!(
                attrs.insert(a.text(0)?, value).is_none(),
                "duplicate attribute"
            );
        }
        ensure!(t.text(4)?.is_empty(), "unsupported domain");
        nodes.push(Node {
            name: t.text(2)?,
            op: t.text(3)?,
            ins: t.strings(0)?,
            outs: t.strings(1)?,
            attrs,
        });
    }
    let mut constants = HashMap::new();
    for t in graph.refs(2)? {
        let name = t.text(6)?;
        let dims = t
            .ints(0)?
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let dtype = t.value_i32(1)?;
        let width = match dtype {
            1 | 6 => 4,
            3 => 1,
            5 => 2,
            7 => 8,
            x => bail!("unsupported constant type {x}"),
        };
        let n = dims
            .iter()
            .try_fold(width, |n: usize, &d| n.checked_mul(d))
            .context("constant size")?;
        let raw = t
            .vector(8, 16)?
            .get(..n)
            .with_context(|| format!("missing raw data for {name}"))?;
        let exp = t
            .ints(13)?
            .into_iter()
            .map(i32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(
            constants
                .insert(
                    name,
                    Tensor {
                        dims,
                        dtype,
                        exp,
                        raw
                    }
                )
                .is_none(),
            "duplicate constant"
        );
    }
    let inputs = graph.refs(4)?;
    ensure!(inputs.len() == 1, "single input required");
    let input = inputs[0].text(0)?;
    let outputs = graph
        .refs(5)?
        .iter()
        .map(|t| t.text(0))
        .collect::<Result<Vec<_>>>()?;
    let mut vals = HashMap::new();
    for t in graph
        .refs(6)?
        .into_iter()
        .chain(inputs)
        .chain(graph.refs(5)?)
    {
        let name = t.text(0)?;
        if name.is_empty() {
            continue;
        }
        let ty = t.table(1)?.table(1)?;
        let dims = ty
            .table(1)?
            .refs(0)?
            .iter()
            .map(|t| Ok(usize::try_from(t.table(0)?.value_i64(1)?)?))
            .collect::<Result<Vec<_>>>()?;
        let exps = t.ints(3)?;
        ensure!(
            exps.len() == 1 && (-126..=126).contains(&exps[0]),
            "unsupported activation scale for {name}"
        );
        vals.insert(
            name,
            Value {
                dims,
                dtype: ty.value_i32(0)?,
                exp: i32::try_from(exps[0])?,
            },
        );
    }
    Ok(Graph {
        nodes,
        constants,
        vals,
        input,
        outputs,
    })
}
