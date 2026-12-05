use anyhow::{Result, anyhow, ensure};
use nomi::{
    detect::{Detection, Head, Letterbox, QuantHead, detect, detect_i8},
    graph::Model,
    qgraph,
};
use std::fs;

const SIDE: usize = 320;
const STRIDES: [usize; 3] = [8, 16, 32];

fn error(e: nomi::Error) -> anyhow::Error {
    anyhow!("{e:?}")
}

fn fp32(bytes: &[u8], rgb: &[u8], transform: Letterbox, result: &mut [Detection]) -> Result<usize> {
    let model = Model::load(bytes).map_err(error)?;
    ensure!(
        model.input().len == (3 * SIDE * SIDE) as u32 && model.output_count() == 6,
        "expected YOLO11n 320 raw detection heads"
    );
    let mut arena = vec![0.; model.arena_elements()];
    transform
        .prepare(rgb, model.input_mut(&mut arena).map_err(error)?)
        .map_err(error)?;
    model.run(&mut arena).map_err(error)?;
    let out = |i| model.output(i).and_then(|s| s.read(&arena)).map_err(error);
    let mut heads = vec![];
    for (i, stride) in STRIDES.into_iter().enumerate() {
        let side = SIDE / stride;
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

fn int8(bytes: &[u8], rgb: &[u8], transform: Letterbox, result: &mut [Detection]) -> Result<usize> {
    let model = qgraph::Model::load(bytes).map_err(error)?;
    let (input, exponent) = model.input();
    ensure!(
        input.len == (3 * SIDE * SIDE) as u32 && model.output_count() == 6,
        "expected YOLO11n 320 raw detection heads"
    );
    let mut arena = vec![0; model.arena_bytes()];
    transform
        .prepare_i8(
            rgb,
            model.input_mut(&mut arena).map_err(error)?,
            exponent,
            model.rounding(),
        )
        .map_err(error)?;
    model.run(&mut arena).map_err(error)?;
    let out = |i| -> Result<_> {
        let (s, e) = model.output(i).map_err(error)?;
        Ok((s.read(&arena).map_err(error)?, 2f32.powi(e)))
    };
    let mut heads = vec![];
    for (i, stride) in STRIDES.into_iter().enumerate() {
        let side = SIDE / stride;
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
    let transform = Letterbox::new(width, height, SIDE).map_err(error)?;
    let mut boxes = [Detection::default(); 10];
    let n = if bytes.starts_with(qgraph::MAGIC) {
        int8(&bytes, &rgb, transform, &mut boxes)?
    } else {
        fp32(&bytes, &rgb, transform, &mut boxes)?
    };
    for d in &boxes[..n] {
        println!(
            "{} {:.6} {} {} {} {}",
            d.class, d.score, d.xyxy[0], d.xyxy[1], d.xyxy[2], d.xyxy[3]
        );
    }
    Ok(())
}
