# EfficientSAM-Ti and EfficientSAM-S

Each point or box query returns three masks and three FP32 quality scores. Up to six entries per query carry source-image coordinates and labels for foreground (1), position only (0), or top-left and bottom-right box corners (2 and 3). RGB888 images may contain up to 1,048,576 pixels. Encoder sides range from 64 to 1024 in steps of 16. The encoder side affects predictions. Key saved embeddings by input and pack SHA-256. `cache.py encode/decode` prepares later clicks. `Predictor::predict_many` shares decoder reads.

Run the Ti example from the repository root with Git, PyTorch, NumPy and OpenCV. The packer checks the official checkpoint digest. The default two-dogs fixture uses side 256.

```sh
src=target/efficient-sam-upstream
d=target/promptsam-run
git clone --filter=blob:none --no-checkout https://github.com/yformer/EfficientSAM.git "$src"
git -C "$src" sparse-checkout set --no-cone '/efficient_sam/' '/weights/efficient_sam_vitt.pt' '/figs/examples/dogs.jpg'
git -C "$src" checkout d525f622e6f640acf5a0fc37c7ca1f243da5bde0
python3 models/promptsam/prepare.py "$src" "$src/weights/efficient_sam_vitt.pt" "$src/figs/examples/dogs.jpg" "$d"
cargo run --release --manifest-path models/runner/Cargo.toml --features promptsam -- promptsam "$d"
python3 models/promptsam/verify.py "$d/input.bin" "$d/reference.bin" "$d/output.bin"
```

Three cached Ti queries at side 256 took 6.729 s on S3 and 4.068 s on P4 with two emulated cores, down from 10.914 and 7.202 s. Each used 2.65 MB peak Rust heap and matched all 129,600 PyTorch mask decisions. Small 512 ran three cached queries on S3 in 18.374 s with 7.51 MB peak heap. P4 also decoded three queries from a host-encoded Ti 1024 image. On a separate coffee photo, old and new Rust outputs matched byte-for-byte. Both differed from PyTorch at two of 2,160,000 mask decisions. [Ti and cache](../../verification/promptsam.json) · [Small](../../verification/promptsam_small.json) · [Decoder comparisons](../../verification/promptsam_decoder.json)
