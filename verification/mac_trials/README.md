# S3・P4 の INT8 畳み込み

ESP-IDF 5.5.2、ESP-EMU 1.4.0、S3 160 MHz・8 MiB、P4 rev3 400 MHz で測定した。写真から各層12組の入力を選び、1コアでウォームアップ後に順番を入れ替えて5回実行し、全出力の積和を照合した。[入力生成](fixtures.py) · [生データ](results.json)

- MobileNetV2 の96→576層で2画素が共有するゼロを省くと、写真では S3 が3,927→6,244 µs、P4 が758→1,602 µs。共通ゼロを72/96に増やした入力では両機で短縮した。
- YOLO11n の40×40、64→64層は直接法と8レーン整数 Winograd で S3 が2,826→4,429 µs、P4 が583→1,315 µs。入力変換と逆変換を含み、重み変換は事前に行った。[実装](bench.rs)
- 採用した16入力 ReLU カーネルでは、猫写真の MobileNetV2 全体が2コアで S3 138.010→135.519 ms、P4 48.466→47.526 ms（通常3回の中央値）。全1,000出力が ESP-DL と一致した。[モデル全体の条件](../README.md#mobilenetv2-benchmark)

## 層の比較を再現する

ルートで実行する。`up` は上記の ESP-DL 固定版、Python は NumPy と Pillow を使う。以下は P4 用。S3 は `chip=s3`、`t=xtensa-esp32s3-none-elf` とし、ターゲット用のビルドに `cargo +esp build -Zbuild-std=core` を使う。

```sh
chip=p4
up=/tmp/nomi-esp-dl
d=$(mktemp -d)
app=$PWD/verification/mac_trials
t=riscv32imafc-unknown-none-elf
cargo build --release --locked -p nomi -p nomi-host
rustc --edition=2024 -C panic=abort -O "$app/extract.rs" --extern nomi=target/release/libnomi.rlib \
  -L dependency=target/release/deps -o "$d/extract"
curl -fL https://raw.githubusercontent.com/ultralytics/assets/f87be446817321d32d1b6c0d4fec6d0ae1792f71/im/bus.jpg -o "$d/bus.jpg"
python3 tools/prepare_mobilenet_bench.py "$chip" "$up" "$d/mobile"
python3 tools/verify_int8.py "$chip" "$up/models/coco_detect/models/$chip/coco_detect_yolo11n_320_s8_v1.espdl" "$d/yolo" --bench-photo "$d/bus.jpg"
python3 "$app/fixtures.py" "$chip" "$d/extract" "$d/mobile" "$d/yolo" "$d/trials.bank"
cargo build --release --locked --target "$t" --manifest-path "$app/Cargo.toml" --target-dir "$d/rust"
idf.py -C "$app" -B "$d/idf" -D IDF_TARGET="esp32$chip" -D SDKCONFIG="$d/sdkconfig" \
  -D TRIAL_BANK="$d/trials.bank" -D TRIAL_ARCHIVE="$d/rust/$t/release/libnomi_mac_trials.a" build merge-bin
python3 tools/check_qemu.py "$d/idf" --esp-emu esp-emu --chip "esp32$chip" --marker 'nomi: MAC trials PASS'
```

`fixtures.py --sweep` は共有ゼロ数を変え、`--blocked` は Winograd の8レーン配置を選ぶ。バンクを再生成してビルドから繰り返す。
