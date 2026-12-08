//! Store scratch FP32 feature maps as scanlines of channel rows (Y, C, X).
//! A full-width spatial band then needs one contiguous file transfer.
use super::{Error, ModelIo};
use core::ops::Range;
use nomi::Image;

#[derive(Clone, Copy)]
pub struct RowFile {
    pub file: u32,
    pub base: u64,
    pub image: Image,
}

impl RowFile {
    fn span(self, rows: &Range<usize>, len: usize, staging: usize) -> Result<(usize, u64), Error> {
        let image = self.image;
        image.elements().map_err(|_| Error::Shape)?;
        if rows.is_empty() || rows.end > image.height {
            return Err(Error::Shape);
        }
        let plane = rows.len() * image.width;
        if len != plane * image.channels || staging < len {
            return Err(Error::Shape);
        }
        let start = (rows.start * image.width * image.channels) as u64;
        let offset = start
            .checked_mul(4)
            .and_then(|n| self.base.checked_add(n))
            .ok_or(Error::Shape)?;
        Ok((plane, offset))
    }

    pub fn read(
        self,
        io: &mut impl ModelIo,
        rows: Range<usize>,
        out: &mut [f32],
        staging: &mut [f32],
    ) -> Result<(), Error> {
        let (plane, at) = self.span(&rows, out.len(), staging.len())?;
        let staging = &mut staging[..out.len()];
        io.read(self.file, at, bytemuck::cast_slice_mut(staging))?;
        let width = self.image.width;
        let pitch = self.image.channels * width;
        for (c, channel) in out.chunks_exact_mut(plane).enumerate() {
            for (dst, row) in channel
                .chunks_exact_mut(width)
                .zip(staging.chunks_exact(pitch))
            {
                dst.copy_from_slice(&row[c * width..][..width]);
            }
        }
        Ok(())
    }

    pub fn write(
        self,
        io: &mut impl ModelIo,
        rows: Range<usize>,
        input: &[f32],
        staging: &mut [f32],
    ) -> Result<(), Error> {
        let (plane, at) = self.span(&rows, input.len(), staging.len())?;
        let staging = &mut staging[..input.len()];
        let width = self.image.width;
        let pitch = self.image.channels * width;
        for (r, row) in staging.chunks_exact_mut(pitch).enumerate() {
            for (dst, channel) in row.chunks_exact_mut(width).zip(input.chunks_exact(plane)) {
                dst.copy_from_slice(&channel[r * width..][..width]);
            }
        }
        io.write(self.file, at, bytemuck::cast_slice(staging))
    }
}
