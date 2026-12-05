# nomi

ESP32-S3 / ESP32-P4 向けの Rust 推論ランタイム。デバイス側は `no_std` で、呼出し元が用意する連続領域で推論する。プロトコルバッファの解析とメモリ割当計画は PC 側で行う。

## YOLO11n を PC 上で検証する

以下は Espressif の固定形状 FP32 YOLO11n 320 で、6 個の検出ヘッドを ONNX Runtime と比較する手順。Python は参照値との比較に使用する。重みの取得、変換、ビルドで生成するバイナリは Git の管理対象外。

```sh
cargo test --workspace
cargo build -p nomi-host --release
mkdir -p target/fixtures
curl -fL https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798/models/coco_detect/models/yolo11n_320.onnx -o target/fixtures/yolo11n_320.onnx
echo '32373f60890c1be333e78eed4e707296dbc44b13c7291fae8f595a7cff68d1b5  target/fixtures/yolo11n_320.onnx' | sha256sum -c
python3 tools/verify_yolo.py target/fixtures/yolo11n_320.onnx
```

`nomi-host compile MODEL.onnx MODEL.nomi` は、opset 13、固定形状、単一入力を持つ浮動小数点グラフのうち、公開 YOLO11n で使われる演算と属性を扱う。すべての中間テンソルに静的形状が必要。ファイルには配置済み演算列と元の FP32 重みが入る。`nomi-host run MODEL.nomi INPUT.f32 OUTPUT.f32` は CHW 順の little-endian FP32 を読み、全出力を ONNX の宣言順に連結して保存する。

## アプリへの組み込み

4 バイト境界のモデル領域を `nomi::graph::Model::load` に渡し、`arena_elements()` 個の FP32 を一度確保する。`input_mut` に入力を書き、`run` の後で `output(i)?.read(&arena)` から出力を借りる。次の推論で同じ領域を再利用できる。モデル領域は読取専用。モデルの取得元、メモリ配置、起動とクロックの設定はアプリ側で決める。

`nomi::conv` は FP32 と INT8 の単層・タイル実行も提供する。INT8 のバイアスは累積値と同じ単位で渡し、シフトと丸めを出力チャネルごとに設定する。タイル作業領域のサイズは `tile_elements` で取得する。

RGB888 画像の検出は `nomi-host detect MODEL.nomi WIDTH HEIGHT IMAGE.rgb` で実行できる。ヘッダなし RGB888 を letterbox で 320×320 に変換し、DFL による距離復元とクラス横断 NMS を行う。出力は 1 枠につき `COCOクラスID スコア 左 上 右 下`。デバイス側でも同じ前後処理を利用でき、NMS は返す枠数に応じた領域を使う。
