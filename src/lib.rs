//! Allocation-free, portable inference kernels. Images use planar CHW order.
#![no_std]
#![forbid(unsafe_code)]

pub mod attention;
pub mod conv;
pub mod detect;
mod erf;
pub use erf::erf;
pub mod qgraph;
pub mod quant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidShape,
    InvalidModel,
    ContextFull,
    ReadFailed,
    SizeOverflow,
    Length,
    InvalidQuantization,
    ScratchTooSmall { required: usize },
}

/// Dense image in channel, height, width order, without a batch dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub channels: usize,
    pub height: usize,
    pub width: usize,
}

impl Image {
    pub fn elements(self) -> Result<usize, Error> {
        if self.channels == 0 || self.height == 0 || self.width == 0 {
            return Err(Error::InvalidShape);
        }
        self.channels
            .checked_mul(self.height)
            .and_then(|v| v.checked_mul(self.width))
            .ok_or(Error::SizeOverflow)
    }
}

/// Numerically stable for finite inputs including large negative activations.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + libm::expf(-x))
    } else {
        let e = libm::expf(x);
        e / (1.0 + e)
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub mod graph;
pub mod llm;
pub mod stream;
pub mod tokenizer;
