# FastSAM-s

FastSAM-s computes object proposals and mask prototypes once per RGB image. Each independent foreground click returns the highest-confidence accepted mask containing that pixel, or an empty mask. Supply square RGB888 inputs from 32 to 640 pixels per side, in steps of 32. Click coordinates refer to the resized image. Output is one row-major byte per pixel per click, in input order.

From the repository root, use Python with PyTorch, torchvision, NumPy, OpenCV and `ultralytics==8.3.175`.

```sh
src=target/sam-src
d=target/sam-run
mkdir -p "$src"
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-s.pt -o "$src/FastSAM-s.pt"
curl -fL https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.175/ultralytics/assets/bus.jpg -o "$src/bus.jpg"
python3 models/sam/prepare.py "$src/FastSAM-s.pt" "$src/bus.jpg" "$d" --side 640 --point 120 340 --point 320 220
cargo run --release --manifest-path models/runner/Cargo.toml --features sam -- sam "$d"
cmp "$d/reference.bin" "$d/output.bin"
```

The default 23.63 MB pack reconstructs each fused FP32 filter exactly. Both two-core emulators read it once for the 640×640 bus example and matched all 819,200 mask bytes from Ultralytics. S3 took 313.48 guest seconds with 7.11 MB peak Rust heap and 17.20 MB of SD scratch. P4 took 98.97 seconds with 19.73 MB peak heap and resident activations. [Run from SD](../../examples/model-sd/README.md) · [Measured inputs and outputs](../../verification/sd_spatial_models.json) · [Kernel results](../../verification/fp32_register_tiles.json)
