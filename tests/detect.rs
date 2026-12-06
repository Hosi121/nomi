use nomi::detect::{Detection, Head, Letterbox, detect};

#[test]
fn padding_and_rgb_planes_are_written_directly() {
    let t = Letterbox::new(2, 1, 2).unwrap();
    let mut data = [-1.; 12];
    t.prepare(&[255, 0, 4, 0, 255, 7], &mut data).unwrap();
    assert_eq!(
        data,
        [
            1.,
            0.,
            114. / 255.,
            114. / 255.,
            0.,
            1.,
            114. / 255.,
            114. / 255.,
            4. / 255.,
            7. / 255.,
            114. / 255.,
            114. / 255.
        ]
    );
}

#[test]
fn greedy_nms_suppresses_same_box_across_classes_and_clips_to_source() {
    let t = Letterbox::new(20, 10, 32).unwrap();
    let b = [0.; 64];
    let scores = [0., 1., 3.];
    let h = Head {
        boxes: &b,
        scores: &scores,
        width: 1,
        height: 1,
        stride: 32,
    };
    let mut result = [Detection::default(); 3];
    assert_eq!(detect(&[h], t, 0.25, 0.7, &mut result).unwrap(), 1);
    assert_eq!(result[0].class, 2);
    assert_eq!(result[0].xyxy, [0, 0, 19, 9]);
    assert!((result[0].score - 0.95257413).abs() < 1e-6);
}

#[test]
fn quantized_nhwc_uses_tensor_scale_and_dfl_bins_in_cell_order() {
    use nomi::detect::{QuantHead, detect_i8};
    use nomi::quant::Rounding;
    let t = Letterbox::new(2, 1, 2).unwrap();
    let mut input = [0; 12];
    t.prepare_i8(&[255, 0, 4, 0, 255, 7], &mut input, -6, Rounding::HalfEven)
        .unwrap();
    assert_eq!(input, [64, 0, 1, 0, 64, 2, 29, 29, 29, 29, 29, 29]);
    let t = Letterbox::new(32, 32, 32).unwrap();
    let mut b = vec![-64i8; 4 * 64];
    for pixel in b.chunks_exact_mut(64) {
        for side in pixel.chunks_exact_mut(16) {
            side[1] = 64;
        }
    }
    let scores = [-50, -50, -50, -50, -50, 8, -50, -50];
    let h = QuantHead {
        boxes: &b,
        scores: &scores,
        box_scale: 0.25,
        score_scale: 0.5,
        width: 2,
        height: 2,
        stride: 16,
    };
    let mut result = [Detection::default(); 2];
    assert_eq!(detect_i8(&[h], t, 0.25, 0.7, &mut result).unwrap(), 1);
    assert_eq!((result[0].class, result[0].xyxy), (1, [0, 8, 24, 31]));
    assert!((result[0].score - 0.9820138).abs() < 1e-6);
}

#[test]
fn partial_letterbox_rows_match_full_chw_for_portrait_and_landscape() {
    for (w, h, side) in [(7, 2, 9), (2, 7, 9), (5, 3, 4), (1, 1, 2)] {
        let transform = Letterbox::new(w, h, side).unwrap();
        let rgb = (0..w * h * 3)
            .map(|i| (i * 137 + 31) as u8)
            .collect::<Vec<_>>();
        let mut full = vec![0.; 3 * side * side];
        transform.prepare(&rgb, &mut full).unwrap();
        for channel in 0..3 {
            for y in 0..side {
                for count in 1..=side - y {
                    let mut rows = vec![-1.; count * side];
                    transform.prepare_rows(&rgb, channel, y, &mut rows).unwrap();
                    let offset = (channel * side + y) * side;
                    assert_eq!(rows, full[offset..offset + rows.len()]);
                }
            }
        }
    }
}
