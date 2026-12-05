use anyhow::{Result, anyhow, ensure};
use nomi::{
    detect::{Detection, Head, Letterbox, detect},
    graph::Model,
};
use std::fs;

/// RGB888 file contains no header. Dimensions are supplied by the caller.
pub fn run(model_path: &str, width: usize, height: usize, rgb_path: &str) -> Result<()> {
    let bytes = fs::read(model_path)?;
    let model = Model::load(&bytes).map_err(|e| anyhow!("{e:?}"))?;
    ensure!(
        model.input().len == 3 * 320 * 320 && model.output_count() == 6,
        "expected YOLO11n 320 raw detection heads"
    );
    let transform = Letterbox::new(width, height, 320).map_err(|e| anyhow!("{e:?}"))?;
    let mut arena = vec![0.; model.arena_elements()];
    let rgb = fs::read(rgb_path)?;
    transform
        .prepare(
            &rgb,
            model.input_mut(&mut arena).map_err(|e| anyhow!("{e:?}"))?,
        )
        .map_err(|e| anyhow!("{e:?}"))?;
    model.run(&mut arena).map_err(|e| anyhow!("{e:?}"))?;
    let out = |i| {
        model
            .output(i)
            .and_then(|s| s.read(&arena))
            .map_err(|e| anyhow!("{e:?}"))
    };
    let mut heads = vec![];
    for (i, stride) in [8, 16, 32].into_iter().enumerate() {
        let side = 320 / stride;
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
    let mut boxes = [Detection::default(); 10];
    let n = detect(&heads, transform, 0.25, 0.7, &mut boxes).map_err(|e| anyhow!("{e:?}"))?;
    for d in &boxes[..n] {
        println!(
            "{} {:.6} {} {} {} {}",
            d.class, d.score, d.xyxy[0], d.xyxy[1], d.xyxy[2], d.xyxy[3]
        );
    }
    Ok(())
}
