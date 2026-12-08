# 推論プランの検証

モデルの全出力を独立した参照と照合し、同じ入力・重み・コア数で時間とメモリを比較する。掲載時間は ESP-EMU のゲスト時間。実機でのレイテンシーと消費電力は未計測。コマンドはルートで実行する。

## メモリ配置と演算の境界

Quint 0.35.0、Java 21 を使用する。部分ビューの境界と読み取りを208状態で検査する。`--step brokenStep --invariant correctRead` で早期上書きの反例が出る。実モデルの証明書では同時に生存する予約の非重複を調べる。[ビューの仕様](arena_views.qnt) · [配置の仕様](arena_certificate.qnt) · [S3 の20ビット途中和](qacc.qnt)

```sh
quint verify verification/arena_views.qnt --backend tlc --invariants bounded correctRead
quint test verification/qacc.qnt --backend typescript
cargo test --workspace
nomi-host compile-small model.onnx model.nomi --arena-report placement.json
python3 tools/verify_arena.py placement.json --quint quint
```

<a id="espdl-model-catalog"></a>
<a id="mobilenetv2-benchmark"></a>
<a id="dual-core-benchmark"></a>

## ESP-DL の画像モデルを照合する

ESP-DL 3.3.16 の配布モデルは S3 用 22 件、P4 用 30 件。固定入力の全出力がホスト・両ファームで ESP-DL とバイト一致した。下記はホスト照合。ファーム指定は `--help` を参照。[モデル別のハッシュとメモリ](espdl_catalog.json) · [照合スクリプト](../tools/verify_espdl_catalog.py)

```sh
git clone https://github.com/espressif/esp-dl /tmp/nomi-esp-dl
git -C /tmp/nomi-esp-dl checkout 1fedcc4a67ce1dcedb7132526df2e089d2d6f798
cargo build --locked --release -p nomi-host
python3 tools/verify_espdl_catalog.py /tmp/nomi-esp-dl
python3 tools/prepare_mobilenet_bench.py s3 /tmp/nomi-esp-dl target/mobile-s3
```

INT8 の全モデル比較は ESP-IDF 5.5.2、ESP-EMU 1.4.0、S3 160 MHz・8 MiB、P4 rev3 400 MHz・32 MiB。写真の前処理と後処理を除き、分類器は1,000バイト、検出器は302,400バイトを毎回照合した。2コアは重みと arena を共有する。ワーカーの内部ヒープは4,748 B。[コア数別の試行](multicore_results.json) · [公式実装との比較](mobilenetv2_kernel_results.json) · [層単体の再現](mac_trials/README.md)

| 調べたいこと | 記録と実装 |
| --- | --- |
| <a id="int8-stream"></a><a id="int8-column-benchmark"></a>YOLO11n の行入力と2コアの分割 | [475 KiB の arena と読取量](int8_stream_results.json) · [幅方向の分担](conv_width_results.json) |
| <a id="yolo-operator-profile"></a><a id="conv-filter-reuse"></a><a id="conv-three-rows"></a><a id="conv-rgb-cursor"></a><a id="dense-filter-certificate"></a>INT8 の演算別コスト | [計測ツール](../tools/esp-profile/README.md) · [フィルター再利用](conv_filter_results.json) · [3行の畳み込み](conv_three_rows.json) · [RGB 層](conv_rgb_cursor.json) · [累積器の上限](dense_certificate_results.json) |
| <a id="yolo11n-seg"></a><a id="fp32-budget-test"></a><a id="fp32-yolo-projections"></a><a id="fp32-register-tiles"></a>YOLO のマスク、FP32 の容量・速度 | [マスクと生の10出力](yolo11n_seg_results.json) · [704×704 の7,953,088 Bプラン](multicore_results.json) · [FP32 全モデル](yolo_fp32_projection_results.json) · [投影カーネル](fp32_register_tiles.json) |
| <a id="yowo-video-stem"></a><a id="yowo-shuffle"></a><a id="yowo-stage"></a><a id="yowo-backbone"></a><a id="yowo-windows"></a><a id="fp32-pointwise-fma"></a>YOWOv2-Nano の16フレーム推論 | [3Dバックボーン](yowo_backbone_results.json) · [連続窓](yowo_windows_results.json) · [FMAの精度と速度](fp32_pointwise_results.json) |

<a id="sd-models"></a>
<a id="llm-sd-profile"></a>
<a id="qwen-qa"></a>
<a id="llm-prompt-lookup"></a>

## SD 上の重みを使う推論

6種類の画像・音声・言語モデルの測定には ESP-EMU 1.5.0 と ESP-IDF 5.5.2 を使用する。タイマーは推論開始から書き込み完了まで。ファイルのクローズとアンマウントはその後に行う。各フェーズのI/O時間を別計上する。ピーク Rust ヒープはワーカースタックを除く。[ビルドと実行](../examples/model-sd/README.md) · [入力と最終出力](sd_models.json) · [同一ファームの1・2コア比較](sd_model_performance.json) · [SD のファイル別計測](sd_io.json)

言語モデルは初回・逐次生成・EOSまでを個別に測る。P4 の16 MiB 重みキャッシュで逐次生成の中央値が16.29秒から14.85秒になった試行は、1コア・FP32 KV・8 KiB の読取バッファで、全ロジットがホストと一致した。[設定とステップ別のSD計測](llm_sd_profile.json) · [Qwen の日本語質問](qwen_qa.json) · [投機的デコード](qwen_lookup.json) · [LLM 用 SD サンプル](../examples/llm-sd)
