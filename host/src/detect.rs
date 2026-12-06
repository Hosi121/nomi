use anyhow::{Result, anyhow, ensure};
use nomi::{
    detect::{Detection, Head, Letterbox, QuantHead, detect, detect_i8},
    graph::Model,
    qgraph,
};
use std::fs;

const STRIDES: [usize; 3] = [8, 16, 32];

fn error(e: nomi::Error) -> anyhow::Error {
    anyhow!("{e:?}")
}

fn input_side(len: u32, outputs: usize) -> Result<usize> {
    let side = ((len as usize) / 3).isqrt();
    ensure!(
        outputs == 6
            && side > 0
            && side.is_multiple_of(32)
            && (len as u64) == 3 * (side as u64).pow(2),
        "expected square RGB input and six YOLO raw detection heads"
    );
    Ok(side)
}

fn fp32(
    bytes: &[u8],
    rgb: &[u8],
    width: usize,
    height: usize,
    result: &mut [Detection],
) -> Result<usize> {
    let model = Model::load(bytes).map_err(error)?;
    let input_side = input_side(
        model.input_elements().map_err(error)?.try_into()?,
        model.output_count(),
    )?;
    let transform = Letterbox::new(width, height, input_side).map_err(error)?;
    let mut arena = vec![0.; model.arena_elements()];
    model
        .run_from_reader(
            &mut arena,
            |offset, dest| {
                if model.input().len != 0 {
                    transform.prepare(rgb, dest)
                } else {
                    transform.prepare_rows(
                        rgb,
                        offset / (input_side * input_side),
                        offset / input_side % input_side,
                        dest,
                    )
                }
            },
            || {},
            || {},
        )
        .map_err(error)?;
    let out = |i| model.output(i).and_then(|s| s.read(&arena)).map_err(error);
    let mut heads = vec![];
    for (i, stride) in STRIDES.into_iter().enumerate() {
        let side = input_side / stride;
        let boxes = out(i * 2)?;
        let scores = out(i * 2 + 1)?;
        ensure!(scores.len() == side * side * 80, "expected 80 classes");
        heads.push(Head {
            boxes,
            scores,
            width: side,
            height: side,
            stride,
        });
    }
    detect(&heads, transform, 0.25, 0.7, result).map_err(error)
}

fn int8(
    bytes: &[u8],
    rgb: &[u8],
    width: usize,
    height: usize,
    result: &mut [Detection],
) -> Result<usize> {
    let model = qgraph::Model::load(bytes).map_err(error)?;
    ensure!(
        model.input_element_bytes() == 1
            && (0..model.output_count()).all(|i| model.output_element_bytes(i) == Ok(1)),
        "detect expects INT8 YOLO11 heads"
    );
    let (_, exponent) = model.input();
    let input_side = input_side(model.input_bytes(), model.output_count())?;
    let transform = Letterbox::new(width, height, input_side).map_err(error)?;
    let mut arena = vec![0; model.arena_bytes()];
    let pitch = input_side * 3;
    model
        .run_from_reader(&mut arena, |offset, dst| {
            if !offset.is_multiple_of(pitch) {
                return Err(nomi::Error::InvalidShape);
            }
            transform.prepare_i8_rows(rgb, offset / pitch, dst, exponent, model.rounding())
        })
        .map_err(error)?;
    let out = |i| -> Result<_> {
        let (s, e) = model.output(i).map_err(error)?;
        Ok((s.read(&arena).map_err(error)?, 2f32.powi(e)))
    };
    let mut heads = vec![];
    for (i, stride) in STRIDES.into_iter().enumerate() {
        let side = input_side / stride;
        let (boxes, box_scale) = out(i * 2)?;
        let (scores, score_scale) = out(i * 2 + 1)?;
        ensure!(scores.len() == side * side * 80, "expected 80 classes");
        heads.push(QuantHead {
            boxes,
            scores,
            box_scale,
            score_scale,
            width: side,
            height: side,
            stride,
        });
    }
    detect_i8(&heads, transform, 0.25, 0.7, result).map_err(error)
}

/// Read headerless RGB888 pixels and print COCO class, confidence and xyxy bounds.
pub fn run(model_path: &str, width: usize, height: usize, rgb_path: &str) -> Result<()> {
    let bytes = fs::read(model_path)?;
    let rgb = fs::read(rgb_path)?;
    let mut boxes = [Detection::default(); 10];
    let n = if bytes.starts_with(qgraph::MAGIC) {
        int8(&bytes, &rgb, width, height, &mut boxes)?
    } else {
        fp32(&bytes, &rgb, width, height, &mut boxes)?
    };
    for d in &boxes[..n] {
        println!(
            "{} {:.6} {} {} {} {}",
            d.class, d.score, d.xyxy[0], d.xyxy[1], d.xyxy[2], d.xyxy[3]
        );
    }
    Ok(())
}
