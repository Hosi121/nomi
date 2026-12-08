# ESP32-S3・P4 で Nomi を使う

Nomi は PC で変換したモデルを ESP の Rust ランタイムで実行する。小さい検出器は Flash に置き、PSRAM を超える重みは SD から読む。対応範囲と機種別の速度は [README](../README.md)、測定条件は [検証ガイド](../verification/README.md) を参照。

| 用途 | モデルの選び方 |
| --- | --- |
| 物体検出・画像分類 | YOLO11n は検出枠、MobileNetV2 は分類スコアを返す。ESP-DL の整数出力との照合には INT8、元の ONNX との比較には FP32 を使う。 |
| マスク・距離 | [FastSAM](../models/sam/README.md) は画像からマスク候補を作る。[EfficientSAM](../models/promptsam/README.md) は同じ画像への追加の点指定に埋め込みを再利用できる。[Depth Anything](../models/depth/README.md) は相対深度または学習済みの屋内・屋外尺度を選べる。 |
| 音声・画像への質問 | [Whisper](../models/whisper/README.md) は英語・多言語の音声を転記する。[ViLT](../models/vilt/README.md) は学習済みの回答候補から選ぶ。[SmolVLM](../models/smolvlm/README.md) は画像と質問からテキストを生成する。 |
| 文章生成 | TinyStories、SmolLM2、Qwen2.5 は文脈長に応じた KV キャッシュを必要とする。SD 読取量と生成速度は[言語モデルの実行記録](../verification/README.md#llm-sd-profile)にある。 |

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

アプリに組み込む場合は `nomi-host compile MODEL.onnx MODEL.nomi` で変換する。ESP-IDF に `esp-idf/` を追加し、4 バイト境界のモデルをマップする。`nomi_model_info` の示す arena に入力を書き、`nomi_run`、`nomi_output_span` の順に呼ぶ。大きい画像には帯ごとに読む計画もある。INT8 YOLO11n 320 は 475 KiB の arena で各入力バイトを一度読み、5 入力の全ヘッドが ESP-DL と一致した。[測定と再現](../verification/README.md#int8-stream)

## SD モデルを動かす

各モデルの手順で重み・入力・ホスト出力を用意する。ESP-IDF 5.5.2、S3 用の Espressif Rust ツールチェーン `esp` と `rust-src`、P4 用の `riscv32imafc-unknown-none-elf` を使う。例は Whisper を S3 の 8 MiB PSRAM で照合する。

```sh
b="$PWD/target/whisper-s3"
idf.py -C examples/model-sd -B "$b" -D IDF_TARGET=esp32s3 \
  -D SDKCONFIG="$b/sdkconfig" -D NOMI_MODELS=whisper build merge-bin
python3 tools/bench_model_sd.py whisper target/whisper-ja esp32s3 "$b" --rounds 1
```

P4 は別のビルド先と `esp32p4` を指定する。ESP-EMU のゲスト時間を計測する。実機の SD 帯域や消費電力は未測定。[SD のビルド・カードの配置・計測](../examples/model-sd/README.md)
