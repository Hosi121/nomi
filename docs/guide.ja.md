# ESP32-S3・P4 で Nomi を使う

PC で変換したモデルを Flash に置き、ESP の Rust ランタイムで実行する。PSRAM を超える重みは SD から逐次読む。[機種別ベンチマーク](../README.md#benchmark) · [SD モデルの準備](../models/README.md) · [SD ファームのビルド](../examples/model-sd/README.md)

## PC で検出器の出力を照合する

リポジトリ直下で固定形状の YOLO11n 320 を取得する。固定乱数の入力で全 6 ヘッドを ONNX Runtime と照合する。

```sh
cargo build --release -p nomi-host
python3 -m pip install numpy onnxruntime
mkdir -p target/fixtures
url=https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798/models/coco_detect/models
curl -fL "$url/yolo11n_320.onnx" -o target/fixtures/yolo11n_320.onnx
python3 tools/verify_yolo.py target/fixtures/yolo11n_320.onnx
```

アプリに組み込む場合は `nomi-host compile MODEL.onnx MODEL.nomi` で変換する。ESP-IDF に `esp-idf/` を追加し、4 バイト境界のモデルをマップする。`nomi_model_info` の示す arena に入力を書き、`nomi_run`、`nomi_output_span` の順に呼ぶ。大きい画像には帯ごとに読む計画もある。INT8 YOLO11n 320 は 475 KiB の arena で各入力バイトを一度読み、5 入力の全ヘッドが ESP-DL と一致した。[入力方式ごとの時間とメモリ](../README.md#yolo11n-memory-versus-latency)

配置を検査するには、コンパイル時の `--arena-report target/placement.json` で割り当て表を保存し、`python3 tools/verify_arena.py target/placement.json` を実行する。[配置検査](../tools/verify_arena.py) は Python 標準ライブラリだけで寿命、予約範囲、共有領域を照合し、同時使用量のピークに寄与するバッファを表示する。

現在のビルドで推論時間を測る手順は [ESP-EMU で出力を検証して遅い演算を探す](verify-profile.ja.md) を参照。以下は README に掲載した旧ベンチマークの手順。

## MobileNetV2 と ESP-DL を比較する

ESP-IDF 5.5.2、対象チップの Rust ツールチェーン、ESP-EMU 1.4.0、Pillow 12.1.1 を使う。`espdl` に ESP-DL のチェックアウトを指定する。同じ写真と重みで両ランタイムを実行し、ログの `elapsed_us` をコア数ごとに比較する。

```sh
chip=s3                            # P4 は chip=p4
espdl=/absolute/path/to/esp-dl
test "$(git -C "$espdl" rev-parse HEAD)" = 1fedcc4a67ce1dcedb7132526df2e089d2d6f798 || exit 1
out="$PWD/target/mobilenet-$chip"
mkdir -p "$out"
cargo build --release --locked -p nomi-host
python3 tools/prepare_mobilenet_bench.py "$chip" "$espdl" "$out"
cp examples/esp-idf/sdkconfig.yolo32 "$out/nomi.defaults"
cat >> "$out/nomi.defaults" <<'CONFIG'
CONFIG_ESP_MAIN_TASK_STACK_SIZE=8192
CONFIG_NOMI_DUAL_CORE=y
CONFIG_NOMI_PROFILE_OPS=y
CONFIG_NOMI_INT8_TEST_PATTERN=4
CONFIG_NOMI_BENCHMARK_FRAMES=3
CONFIG
sed -e 's/0x380000/6M/' -e 's/0x270000/2M/' tests/espdl/partitions.csv > "$out/benchmark.csv"
sed -e 's/8MB/32MB/' -e "s@partitions.csv@$out/benchmark.csv@" tests/espdl/sdkconfig.defaults > "$out/official.defaults"
psram=8
if [ "$chip" = p4 ]; then psram=32; fi
for cfg in "$out/nomi.defaults" "$out/official.defaults"; do
    echo 'CONFIG_COMPILER_OPTIMIZATION_PERF=y' >> "$cfg"
    if [ "$chip" = p4 ]; then echo 'CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n' >> "$cfg"; fi
done
idf.py -C examples/esp-idf -B "$out/nomi" -D IDF_TARGET="esp32$chip" \
  -D SDKCONFIG="$out/nomi/sdkconfig" -D SDKCONFIG_DEFAULTS="$out/nomi.defaults" \
  -D NOMI_YOLO_PACK="$out/model.q8" -D NOMI_YOLO_REFERENCE="$out/photo.bin" build merge-bin
idf.py -C tests/espdl -B "$out/official" -D IDF_TARGET="esp32$chip" \
  -D SDKCONFIG="$out/official/sdkconfig" -D SDKCONFIG_DEFAULTS="$out/official.defaults" \
  -D EXTRA_COMPONENT_DIRS="$espdl/esp-dl" -D NOMI_COMPARE_CORES=ON \
  -D MODEL_PACK="$espdl/models/imagenet_cls/models/$chip/imagenet_cls_mobilenetv2_s8_v1.espdl" \
  -D REF_PACK="$out/official.bin" build merge-bin
python3 tools/check_qemu.py "$out/nomi" --esp-emu esp-emu --chip "esp32$chip" \
  --psram-mib "$psram" --marker 'nomi: YOLO PASS' > "$out/nomi.log"
python3 tools/check_qemu.py "$out/official" --esp-emu esp-emu --chip "esp32$chip" \
  --psram-mib "$psram" --marker 'nomi: official PASS' > "$out/official.log"
python3 tools/profile_int8.py "$out/model.q8" "$out/nomi.log" "$out/profile.json" --cores 2
```
