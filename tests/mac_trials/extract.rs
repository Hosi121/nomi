// Extract the live input and blocked weights immediately before an operator runs.
use nomi::qgraph::{Model, Op};
use std::{env, fs, path::Path};

fn main() {
    let args: Vec<_> = env::args().collect();
    let out = Path::new(&args[3]);
    let selected: Vec<usize> = args[4..].iter().map(|s| s.parse().unwrap()).collect();
    let bytes = fs::read(&args[1]).unwrap();
    let input = fs::read(&args[2]).unwrap();
    let model = Model::load(&bytes).unwrap();
    let size = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
    let weights = &bytes[bytes.len() - size..];
    let mut arena = vec![0; model.arena_bytes()];
    assert_eq!(model.input_bytes() as usize, input.len());
    for (x, b) in model.input_mut(&mut arena).unwrap().iter_mut().zip(input) {
        *x = b as i8;
    }
    for (index, op) in model.operations().map(Result::unwrap).enumerate() {
        if selected.contains(&index) {
            let Op::Conv {
                src,
                weights: w,
                hwc,
                shifts,
                kernel,
                groups: 1,
                stride: [1, 1],
                ..
            } = &op
            else {
                panic!("unexpected op {index}")
            };
            assert_eq!(w.len, kernel[0] * kernel[1] * hwc[2] * shifts.len);
            fs::write(
                out.join(format!("{index}.x")),
                src.read(&arena)
                    .unwrap()
                    .iter()
                    .map(|&x| x as u8)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            fs::write(
                out.join(format!("{index}.w")),
                &weights[w.start as usize..][..w.len as usize],
            )
            .unwrap();
            println!(
                "{index} {} {} {} {} {}",
                hwc[0], hwc[1], hwc[2], shifts.len, kernel[0]
            );
        }
        op.execute(weights, model.rounding(), &mut arena).unwrap();
    }
    let mut output = Vec::new();
    for i in 0..model.output_count() {
        output.extend(
            model
                .output(i)
                .unwrap()
                .0
                .read(&arena)
                .unwrap()
                .iter()
                .map(|&x| x as u8),
        );
    }
    fs::write(out.join("output.i8"), output).unwrap();
}
