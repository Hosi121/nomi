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
