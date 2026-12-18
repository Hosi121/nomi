//! Store each encoder tap at the narrowest point before fusion. Only the
//! two finer scales still need expansion when the encoder finishes.
use super::{EMBED, Error, Image, Map, Model, ModelIo, Result};
use core::ops::Range;

const CHANNELS: [usize; 4] = [48, 96, 192, 384];
pub(super) const LAYERS: usize = 12;

enum Tap {
    Memory(Map),
    Disk { image: Image, offset: u64 },
}

pub(super) struct Pyramid {
    blocks: [Range<u64>; 4],
    taps: [Option<Tap>; 4],
    written: u64,
    pub(super) encoder_end: u64,
    pub(super) fusion: u64,
}

impl Pyramid {
    pub(super) fn plan(model: &mut Model<impl ModelIo>) -> Result<Self> {
        // Per layer, four attention matrices, two 4x MLP matrices,
        // nine bias vectors, two layer scales and two affine norms.
        let layer = EMBED * (12 * EMBED + 15);
        let mut layout = Model {
            io: model.io,
            pos: model.pos,
            end: model.end,
        };
        layout.take(LAYERS * layer)?;
        Self::read_layout(&mut layout)
    }

    pub(super) fn read_layout(model: &mut Model<impl ModelIo>) -> Result<Self> {
        let mut offsets = [0; 5];
        for (i, c) in CHANNELS.into_iter().enumerate() {
            let resize = match i {
                0 | 1 => (c + 1) * c * [16, 4][i],
                2 => 0,
                _ => (c * 9 + 1) * c,
            };
            offsets[i] = model.take((EMBED + 1) * c + resize + c * 9 * 64)?;
        }
        offsets[4] = model.pos;
        Ok(Self {
            blocks: core::array::from_fn(|i| offsets[i]..offsets[i + 1]),
            encoder_end: offsets[0],
            fusion: model.pos,
            taps: [const { None }; 4],
            written: 0,
        })
    }

    /// Pack the three persistent skips below the first layer's workspace.
    /// If any allocation fails or splits the remaining span, drop the whole
    /// reservation. Capture will then use the SD path for these taps.
    pub(super) fn reserve_taps(
        &mut self,
        io: &impl ModelIo,
        h: usize,
        w: usize,
        workspace: usize,
    ) -> Result<()> {
        let maps = [
            Map::new(CHANNELS[0], h, w)?,
            Map::new(CHANNELS[1], h, w)?,
            Map::new(64, h, w)?,
        ];
        if io.largest_external_block() >= workspace {
            for (slot, map) in self.taps.iter_mut().zip(maps) {
                *slot = Some(Tap::Memory(map));
            }
        }
        Ok(())
    }

    /// Run the 384-channel projection exactly once. At the two coarse
    /// scales the complete 64-channel skip is smaller still.
    pub(super) fn capture(
        &mut self,
        model: &mut Model<impl ModelIo>,
        i: usize,
        x: Map,
        [height, width]: [usize; 2],
        spill: bool,
    ) -> Result<()> {
        let block = &mut self.blocks[i];
        let mut reader = Model {
            io: model.io,
            pos: block.start,
            end: block.end,
        };
        // Reuse the padded encoder stride for the projection. Compact
        // only its output, excluding the class token and trailing lanes.
        let pitch = x.image.width;
        let n = height * width;
        if n >= pitch || x.image.height != 1 {
            return Err(Error::Shape);
        }
        let mut projected = reader.point(&x, CHANNELS[i])?;
        drop(x);
        for c in 0..projected.image.channels {
            let first = c * pitch + 1;
            projected.data.copy_within(first..first + n, c * n);
        }
        projected.data.truncate(n * projected.image.channels);
        projected.image.height = height;
        projected.image.width = width;
        let value = if i < 2 {
            projected
        } else {
            reader.reassemble_projected(&projected, i)?
        };
        block.start = reader.pos;
        if let Some(Tap::Memory(reserved)) = &mut self.taps[i] {
            if reserved.image != value.image {
                return Err(Error::Shape);
            }
            reserved.data.copy_from_slice(&value.data);
            return Ok(());
        }
        self.taps[i] = Some(if spill && i < 3 {
            let offset = self.written;
            let bytes = bytemuck::cast_slice(&value.data);
            reader.io.write(3, offset, bytes)?;
            self.written += bytes.len() as u64;
            Tap::Disk {
                image: value.image,
                offset,
            }
        } else {
            Tap::Memory(value)
        });
        Ok(())
    }

    /// Keep the original available until the row pipeline has succeeded.
    /// On an allocation failure the disk path can replay the same four taps.
    pub(super) fn block<'a, 'b, I: ModelIo>(
        &'b self,
        io: &'a mut I,
        i: usize,
        local: &'b mut Option<Map>,
    ) -> Result<(Model<'a, I>, &'b Map)> {
        let weights = &self.blocks[i];
        let value = match self.taps[i].as_ref().ok_or(Error::Shape)? {
            Tap::Memory(map) => map,
            Tap::Disk { image, offset } => {
                let mut out = Map::new(image.channels, image.height, image.width)?;
                io.read(3, *offset, bytemuck::cast_slice_mut(&mut out.data))?;
                local.insert(out)
            }
        };
        Ok((
            Model {
                io,
                pos: weights.start,
                end: weights.end,
            },
            value,
        ))
    }
}
