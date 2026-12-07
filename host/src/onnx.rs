//! The ONNX protobuf fields consumed by the fixed-shape compiler (opset 13).
use prost::Message;
#[derive(Message, Clone)]
pub struct Model {
    #[prost(message, optional, tag = "7")]
    pub graph: Option<Graph>,
    #[prost(message, repeated, tag = "8")]
    pub opset: Vec<Opset>,
}
#[derive(Message, Clone)]
pub struct Opset {
    #[prost(string, tag = "1")]
    pub domain: String,
    #[prost(int64, tag = "2")]
    pub version: i64,
}
#[derive(Message, Clone)]
pub struct Graph {
    #[prost(message, repeated, tag = "1")]
    pub nodes: Vec<Node>,
    #[prost(message, repeated, tag = "5")]
    pub initializers: Vec<Tensor>,
    #[prost(message, repeated, tag = "11")]
    pub inputs: Vec<Value>,
    #[prost(message, repeated, tag = "12")]
    pub outputs: Vec<Value>,
    #[prost(message, repeated, tag = "13")]
    pub values: Vec<Value>,
}
#[derive(Message, Clone)]
pub struct Value {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(message, optional, tag = "2")]
    pub ty: Option<Type>,
}
#[derive(Message, Clone)]
pub struct Type {
    #[prost(message, optional, tag = "1")]
    pub tensor: Option<TensorType>,
}
#[derive(Message, Clone)]
pub struct TensorType {
    #[prost(int32, tag = "1")]
    pub elem: i32,
    #[prost(message, optional, tag = "2")]
    pub shape: Option<Shape>,
}
#[derive(Message, Clone)]
pub struct Shape {
    #[prost(message, repeated, tag = "1")]
    pub dims: Vec<Dim>,
}
#[derive(Message, Clone)]
pub struct Dim {
    #[prost(int64, optional, tag = "1")]
    pub size: Option<i64>,
}
#[derive(Message, Clone)]
pub struct Tensor {
    #[prost(int64, repeated, tag = "1")]
    pub dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    pub dtype: i32,
    #[prost(float, repeated, tag = "4")]
    pub floats: Vec<f32>,
    #[prost(int64, repeated, tag = "7")]
    pub ints: Vec<i64>,
    #[prost(string, tag = "8")]
    pub name: String,
    #[prost(bytes = "vec", tag = "9")]
    pub raw: Vec<u8>,
}
#[derive(Message, Clone)]
pub struct Node {
    #[prost(string, repeated, tag = "1")]
    pub input: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    pub output: Vec<String>,
    #[prost(string, tag = "3")]
    pub name: String,
    #[prost(string, tag = "4")]
    pub kind: String,
    #[prost(message, repeated, tag = "5")]
    pub attrs: Vec<Attr>,
    #[prost(string, tag = "7")]
    pub domain: String,
}
#[derive(Message, Clone)]
pub struct Attr {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(int64, tag = "3")]
    pub int: i64,
    #[prost(bytes = "vec", tag = "4")]
    pub string: Vec<u8>,
    #[prost(message, optional, boxed, tag = "5")]
    pub tensor: Option<Box<Tensor>>,
    #[prost(int64, repeated, tag = "8")]
    pub ints: Vec<i64>,
}

impl Value {
    pub fn fp32_shape(&self) -> anyhow::Result<Vec<u32>> {
        use anyhow::{Context, ensure};
        let tensor = self
            .ty
            .as_ref()
            .and_then(|v| v.tensor.as_ref())
            .context("missing tensor type")?;
        ensure!(tensor.elem == 1, "{} is not FP32", self.name);
        tensor
            .shape
            .as_ref()
            .context("missing shape")?
            .dims
            .iter()
            .map(|dim| {
                u32::try_from(dim.size.context("static shape required")?)
                    .context("invalid dimension")
            })
            .collect()
    }
}

impl Tensor {
    pub fn f32s(&self) -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(self.dtype == 1, "{} is not FP32", self.name);
        let values = if self.raw.is_empty() {
            self.floats.clone()
        } else {
            anyhow::ensure!(self.raw.len().is_multiple_of(4));
            self.raw
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect()
        };
        anyhow::ensure!(
            Some(values.len()) == self.elements(),
            "weight length for {}",
            self.name
        );
        Ok(values)
    }
    pub fn i64s(&self) -> anyhow::Result<Vec<i64>> {
        anyhow::ensure!(self.dtype == 7);
        let values = if self.raw.is_empty() {
            self.ints.clone()
        } else {
            anyhow::ensure!(self.raw.len().is_multiple_of(8));
            self.raw
                .chunks_exact(8)
                .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
                .collect()
        };
        anyhow::ensure!(Some(values.len()) == self.elements());
        Ok(values)
    }
    fn elements(&self) -> Option<usize> {
        self.dims
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
    }
}
