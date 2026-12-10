# S3・P4 の INT8 畳み込みを層ごとに測る

ルートで実行する。`up` はESP-DL の固定版 `1fedcc4a` のチェックアウト、Python は NumPy と Pillow を使う。以下は P4 用。S3 は `chip=s3`、`t=xtensa-esp32s3-none-elf` とし、ターゲット用のビルドに `cargo +esp build -Zbuild-std=core` を使う。

```sh
chip=p4
up=/tmp/nomi-esp-dl
d=$(mktemp -d)
app=$PWD/tests/mac_trials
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
