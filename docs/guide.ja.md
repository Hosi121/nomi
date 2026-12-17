# ESP32-S3・P4 で Nomi を使う

まず PC で YOLO11n の出力を確認する。実機も ESP-IDF も不要。推論時間を測る場合は [ESP-EMU での検証手順](verify-profile.ja.md) に進む。以下のコマンドはリポジトリ直下から Bash で実行する。

## PC で検出器の出力を照合する

Rust と Cargo、Python 3.10 以降、curl を使う。S3 または P4 用の INT8 モデルを取得し、画像を行単位で読む実行計画に変換する。Python の追加パッケージは不要。

```sh
cargo build --release --locked -p nomi-host
chip=s3   # P4 は p4
url=https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798
curl -fL "$url/models/coco_detect/models/$chip/coco_detect_yolo11n_320_s8_v1.espdl" -o "target/$chip.espdl"
python3 tools/verify_int8.py "$chip" "target/$chip.espdl" target/int8 --stream
```

`matched 302400 output bytes` が出れば、固定入力 1 件に対する全出力の長さと SHA-256 が [ESP-DL で記録した値](../tools/verify_int8.py) と一致した。S3 の実行計画は `target/int8/s3-stream.q8` に残る。

### 作業メモリの内訳を見る

上の `chip` とモデルを使って、実行計画と一緒にバッファの配置表を書き出す。

```sh
target/release/nomi-host compile-espdl-stream "$chip" "target/$chip.espdl" \
  "target/int8/$chip-stream.q8" --arena-report target/int8/placement.json
python3 tools/verify_arena.py target/int8/placement.json --top 5
```

`arena bytes` はアプリ側で用意する作業領域の大きさ。`bytes required simultaneously` は、同時に必要なバッファの合計が最大になる時点の値。スタックや重みは別に見積もる。[メモリ上限から計画を選ぶ](profile-memory.ja.md) · [入力方式ごとの時間とメモリ](benchmarks.ja.md#メモリ上限と実行方法の選択)

### FP32 の出力を ONNX Runtime と照合する

元の浮動小数点の重みを使う場合は、固定形状の YOLO11n 320 を検証する。[最初の手順](#pc-で検出器の出力を照合する) でビルドした `nomi-host` と Python の仮想環境を使う。

```sh
python3 -m venv target/onnx-env
target/onnx-env/bin/python -m pip install numpy onnxruntime
mkdir -p target/fixtures
url=https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798/models/coco_detect/models
curl -fL "$url/yolo11n_320.onnx" -o target/fixtures/yolo11n_320.onnx
target/onnx-env/bin/python tools/verify_yolo.py target/fixtures/yolo11n_320.onnx
```

[検証スクリプト](../tools/verify_yolo.py) は乱数シードを 42 に固定し、6 つの検出ヘッドごとに最大絶対誤差と平均絶対誤差を表示する。全要素で絶対誤差が `1e-4 + 1e-5 × abs(参照値)` 以下なら成功。

## ESP-EMU で検証する

ESP-EMU 1.5.0 で現在のビルドを測る。時間はエミュレータ内のゲスト時間。実機での遅延や消費電力は未測定。[測定結果と比較条件](benchmarks.ja.md) で、各モデルの計測範囲を確認できる。

| 目的 | 手順 |
| --- | --- |
| 量子化モデルの出力と時間を比較する | [共通ファームを作って 1 件実行する](verify-profile.ja.md)。全体の時間と演算別の内訳を分けて確認する |
| 話者照合を再現する | [公式 WAV から入力を作る](profile-audio.ja.md#話者照合を公式-wav-から再現する) |
| 複数のモデルで変更の影響を調べる | [一括実行と比較](profile-matrix.ja.md) · [カタログ外の 10 モデルでの評価条件](espdl-holdout.ja.md) |
| Depth Anything などの処理時間を調べる | [モデルと期待出力を準備する](../models/README.md) → [SD ファームを作る](../examples/model-sd/README.md) → [工程別に計測する](profile-sd.ja.md) |
| 言語モデルの生成を測る | [初回応答と後続トークンの計測](llm-profile.ja.md) |

## ESP-IDF アプリから呼ぶ

[`esp-idf/`](../esp-idf) をコンポーネントに追加し、モデルを 4 バイト境界にマップする。[検出器の実装例](../examples/esp-idf/main/yolo.c) と [C API](../esp-idf/include/nomi.h) に合わせて、モデルとは別に初期化済みの作業領域を用意する。

- **INT8 の行読み出し**では、上の `.q8` に対して `nomi_i8_info` で `arena_bytes` を、`nomi_i8_input_bytes` で入力全体の長さを確認する。`nomi_i8_run_from_reader` に NHWC 順の入力を渡すコールバックを指定し、`nomi_i8_output` で出力の位置と長さを得る。
- **FP32 の常駐入力**では、`target/release/nomi-host compile MODEL.onnx MODEL.nomi` で変換する。`nomi_model_info` の `arena_floats` と `input_offset` は float の要素数で表す。入力を書き込んで `nomi_run` を呼び、`nomi_output_span` で出力を読む。

## MobileNetV2 と ESP-DL を比較する

[README の旧ベンチマーク](https://github.com/Hosi121/nomi/blob/2b99ddb110b4f272bf15a9ed0bf44b88f49151cd/README.md#nomi-and-esp-dl-on-two-int8-models) に合わせる場合は Nomi `23b0bd2` を使う。現行版でも同じ写真と重みを使って測り直せる。ESP-IDF 5.5.2 の環境を有効にし、対象チップの Rust ツールチェーン、ESP-EMU 1.4.0、Pillow 12.1.1 を用意する。`espdl` は ESP-DL 3.3.16 のチェックアウトの絶対パスに置き換える。

```sh
(
set -e
chip=s3                            # P4 は chip=p4
espdl=/absolute/path/to/esp-dl
test "$(git -C "$espdl" rev-parse HEAD)" = 1fedcc4a67ce1dcedb7132526df2e089d2d6f798
ref_project=tests/espdl
if [ ! -f "$ref_project/main/parity.cpp" ]; then ref_project=verification/espdl; fi
cargo build --release --locked -p nomi-host
out=$(mktemp -d "$PWD/target/mobilenet-$chip.XXXXXXXX")
echo "$out"
python3 tools/prepare_mobilenet_bench.py "$chip" "$espdl" "$out"
cp examples/esp-idf/sdkconfig.yolo32 "$out/nomi.defaults"
cat >> "$out/nomi.defaults" <<'CONFIG'
CONFIG_ESP_MAIN_TASK_STACK_SIZE=8192
CONFIG_NOMI_DUAL_CORE=y
CONFIG_NOMI_PROFILE_OPS=y
CONFIG_NOMI_INT8_TEST_PATTERN=4
CONFIG_NOMI_BENCHMARK_FRAMES=3
CONFIG
sed -e 's/0x380000/6M/' -e 's/0x270000/2M/' "$ref_project/partitions.csv" > "$out/benchmark.csv"
sed -e 's/8MB/32MB/' -e "s@partitions.csv@$out/benchmark.csv@" "$ref_project/sdkconfig.defaults" > "$out/official.defaults"
psram=8
if [ "$chip" = p4 ]; then psram=32; fi
for cfg in "$out/nomi.defaults" "$out/official.defaults"; do
    echo 'CONFIG_COMPILER_OPTIMIZATION_PERF=y' >> "$cfg"
    if [ "$chip" = p4 ]; then echo 'CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n' >> "$cfg"; fi
done
idf.py -C examples/esp-idf -B "$out/nomi" -D IDF_TARGET="esp32$chip" \
  -D SDKCONFIG="$out/nomi/sdkconfig" -D SDKCONFIG_DEFAULTS="$out/nomi.defaults" \
  -D NOMI_YOLO_PACK="$out/model.q8" -D NOMI_YOLO_REFERENCE="$out/photo.bin" build merge-bin
idf.py -C "$ref_project" -B "$out/official" -D IDF_TARGET="esp32$chip" \
  -D SDKCONFIG="$out/official/sdkconfig" -D SDKCONFIG_DEFAULTS="$out/official.defaults" \
  -D EXTRA_COMPONENT_DIRS="$espdl/esp-dl" -D NOMI_COMPARE_CORES=ON \
  -D MODEL_PACK="$espdl/models/imagenet_cls/models/$chip/imagenet_cls_mobilenetv2_s8_v1.espdl" \
  -D REF_PACK="$out/official.bin" build merge-bin
python3 tools/check_qemu.py "$out/nomi" --esp-emu esp-emu --chip "esp32$chip" \
  --psram-mib "$psram" --marker 'nomi: YOLO PASS' > "$out/nomi.log"
python3 tools/check_qemu.py "$out/official" --esp-emu esp-emu --chip "esp32$chip" \
  --psram-mib "$psram" --marker 'nomi: official PASS' > "$out/official.log"
for cores in 1 2; do
  python3 tools/profile_int8.py "$out/model.q8" "$out/nomi.log" "$out/profile-$cores.json" --cores "$cores"
done
grep 'official pattern=4 ' "$out/official.log"
)
```

両ログの `YOLO PASS` と `official PASS` を確認する。Nomi は `control (us)`、ESP-DL は写真を使った `official pattern=4` の `elapsed_us` を読む。各コア数で 3 回の中央値を取り、1,000 で割ると表と同じミリ秒になる。`profile (us)` は演算別の記録を有効にした回なので、速度比較から外す。
