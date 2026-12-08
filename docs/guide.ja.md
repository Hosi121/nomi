# nomi の使い方とモデル別の検証手順

コマンドはリポジトリのルートから実行する。各モデルの初回測定、データセット、検証用パーティションも掲載している。現行版の速度と実行条件は [README](../README.md) と [INT8 測定記録](../verification/int8_stream_results.json) を参照。

## 何が動くか

INT8 の YOLO11n 320 は、バス写真1枚の推論が2コアで S3 308.6 ms、P4 rev3 98.4 ms。公式 ESP-DL 3.3.16 は 375.3 ms、121.4 ms。いずれも ESP-EMU 1.4.0 のゲスト時間を各3回測定した中央値で、前処理・NMS・出力照合は区間外。475 KiB の行入力プランは、Flash からの入力コピー込みで 318.3 ms、100.8 ms だった。画像を先頭から順に1回読み、5入力すべてで6ヘッドの出力が公式とバイト単位で一致した。実機の速度・消費電力は未測定。[比較条件と再現手順](../verification/README.md#int8-stream) · [畳み込みの変更前後](../verification/README.md#conv-filter-reuse)

量子化なしの YOLO11n 704 は、8 MiB PSRAM の S3 エミュレーターで動作した。ホスト側の `compile-stream-budget` に 8,200,000 B を指定すると、畳み込みが最後に読む入力を再利用し、7,953,088 B の連続領域で実行できる。ストレージから重みを読む TinyStories 15M は、W4・W8 のどちらも外部 RAM なしで検証している。[704 の実行手順](../verification/README.md#fp32-budget-test)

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

640×640 の量子化なしの省メモリ構成は `nomi-host compile-stream MODEL.onnx MODEL.nomi --arena-report placement.json` で作る。Rust の `Model::run_from_reader` と C の `nomi_run_from_reader` が CHW の要素オフセットと長さをコールバックに渡す。隣接する帯で同じ画像の境界行を再読できる入力を用意する。ホストの `run` と `detect` はこのプランを自動判定する。

## アプリへの組み込み

4 バイト境界のモデル領域を `nomi::graph::Model::load` に渡し、`arena_elements()` 個の FP32 を一度確保する。`input_mut` に入力を書き、`run` の後で `output(i)?.read(&arena)` から出力を借りる。次の推論で同じ領域を再利用できる。モデル領域は読取専用。モデルの取得元、メモリ配置、起動とクロックの設定はアプリ側で決める。

`nomi::conv` は FP32 と INT8 の単層・タイル実行も提供する。INT8 のバイアスは累積値と同じ単位で渡し、シフトと丸めを出力チャネルごとに設定する。タイル作業領域のサイズは `tile_elements` で取得する。

RGB888 画像の検出は `nomi-host detect MODEL.nomi WIDTH HEIGHT IMAGE.rgb` で実行できる。ヘッダなし RGB888 を letterbox で 320×320 に変換し、DFL による距離復元とクラス横断 NMS を行う。出力は 1 枠につき `COCOクラスID スコア 左 上 右 下`。デバイス側でも同じ前後処理を利用でき、NMS は返す枠数に応じた領域を使う。

## ESP-IDF の C/C++ アプリから使う

`esp-idf/` をアプリの `EXTRA_COMPONENT_DIRS` に追加する。アプリは `nomi.h` を include し、4 バイト境界にあるモデルから `nomi_model_info` で必要な領域を取得する。`arena_floats` 個の初期化済み float を確保し、入力を書き、`nomi_run`、`nomi_output_span` の順に呼ぶ。重みをアプリ本体にリンクする必要はなく、マップした読取専用データパーティションを渡せる。

ESP-IDF の環境を有効化し、P4 用に `rustup target add riscv32imafc-unknown-none-elf`、S3 用に Espressif の Rust ツールチェーン（rustup 名 `esp`、rust-src を含む）を用意する。付属の小型動作確認アプリは 48 バイトのモデルを内蔵する。

```sh
idf.py -C examples/esp-idf -B "$PWD/target/idf-s3" -D SDKCONFIG="$PWD/target/idf-s3/sdkconfig" -D IDF_TARGET=esp32s3 build
idf.py -C examples/esp-idf -B "$PWD/target/idf-p4" -D SDKCONFIG="$PWD/target/idf-p4/sdkconfig" -D IDF_TARGET=esp32p4 build
```

Espressif QEMU の S3 マシンでは同じビルドディレクトリに対して `idf.py -C examples/esp-idf -B "$PWD/target/idf-s3" qemu` を実行すると、3 要素の推論と期待値の照合が通った時点で `nomi: PASS` が出る。

## 検証値

公式 FP32 YOLO11n 320 の全 6 ヘッド（302,400 値）を固定乱数入力で照合。ONNX Runtime に対する最大絶対誤差は 0.000058 以下。重み 10,464,928 バイト。Concat を実体化する初版の演算列は 4,695 バイト、推論用 arena は 3,584,000 バイト。スタックとアプリの他のメモリは別途必要。

同じ FP32 実行計画を同一 x86-64 ホスト・release ビルドで交互に実行し、各 1 回のウォームアップ後の 5 回の中央値を比較した。画素単位の参照畳み込みが 713.46 ms、連続する列をまとめて積和した版が 128.31 ms で、出力ファイルはバイト単位で一致した。ESP での所要時間は実機で測定する。

### YOLO11n 全体を ESP の命令セットで照合する

この検証用パーティション表は Flash 16 MiB を使う。FP32 重みは読取専用の `model` パーティション、参照出力は `reference` パーティションに置き、推論 arena は PSRAM に確保する。検証済みの S3 QEMU 条件は PSRAM 8 MiB。PSRAM を大きく設定すると Flash のメモリマップに使える仮想アドレスが減るため、QEMU の容量も明示する。

```sh
target/release/nomi-host compile target/fixtures/yolo11n_320.onnx target/fixtures/yolo11n_320.nomi
python3 tools/yolo_reference.py target/fixtures/yolo11n_320.onnx target/fixtures/board-reference.f32
idf.py -C examples/esp-idf -B "$PWD/target/yolo-esp32s3" \
  -D SDKCONFIG="$PWD/target/yolo-esp32s3/sdkconfig" \
  -D SDKCONFIG_DEFAULTS="$PWD/examples/esp-idf/sdkconfig.yolo" -D IDF_TARGET=esp32s3 \
  -D NOMI_YOLO_PACK="$PWD/target/fixtures/yolo11n_320.nomi" \
  -D NOMI_YOLO_REFERENCE="$PWD/target/fixtures/board-reference.f32" build
python3 tools/check_qemu.py target/yolo-esp32s3 --psram-mib 8 --marker 'nomi: YOLO PASS'
```

ESP-IDF v5.5.2 と S3 QEMU で、固定入力の 302,400 値が個別に `abs(error) <= 1e-4 + 1e-5 * abs(reference)` を満たした。最大絶対誤差は 0.0001297。モデルファイルは 10,469,704 バイト、検証用 S3 アプリ本体は 187,776 バイト。数値は別々のパーティションを指す。実機の速度・消費電力は未測定。

ESP32-P4 rev 1.3 も、ESP-EMU v1.4.0・rev0 ROM・32 MiB PSRAM の構成で同じ 302,400 値が許容誤差内に収まった。検証用 P4 アプリ本体は 201,056 バイト。P4 のビルドで PSRAM を使うときは、ESP-IDF の整数補助ルーチンも同じ ilp32f ABI の libgcc とリンクする。

## LLM の FP32 生成

`nomi::llm::Llama::load_v0` は llama2.c v0 形式の重みを読取専用で借りる。文脈長を選んで KV キャッシュと作業領域を一度確保する。プロンプトの最後のトークンだけ語彙への射影を実行し、decode では過去の K/V を再利用する。文脈の超過はセッションを変更する前にエラーとして返す。

```sh
base=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K
curl -fL "$base/stories260K.bin" -o target/fixtures/stories260K.bin
curl -fL "$base/tok512.bin" -o target/fixtures/tok512.bin
target/release/nomi-host generate target/fixtures/stories260K.bin target/fixtures/tok512.bin 'Once upon a time' 32
curl -fL https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c -o target/fixtures/run.c
python3 tools/verify_llm.py target/fixtures/stories260K.bin target/fixtures/run.c
```

ホストで stories260K の 7 トークン・全 3,584 logits を llama2.c と比較し、最大絶対誤差 0.0000153、全位置の argmax が一致した。`Once upon a time` に続く 32 トークンの greedy 生成では、重み 1,056,540 バイト、文脈容量 36、arena 50,704 バイト（うち KV 46,080 バイト）。

### COCO val2017 で検出枠まで比較する

公開 YOLO11n 320 に対し、COCO val2017 全 5,000 枚で RGB888 入力からの検出を評価した。スコア下限 0.25、IoU 0.7 のクラス横断 NMS、画像ごとに最大 10 件。入力画像と後処理の条件を揃え、ONNX 側の前後処理を別途 NumPy で実装した。

| ホスト実装 | 検出件数 | AP (IoU 0.50–0.95) | AP50 |
|---|---:|---:|---:|
| nomi FP32 | 17,536 | 0.23707256 | 0.32192418 |
| ONNX Runtime FP32 | 17,536 | 0.23707233 | 0.32192418 |

検出順・クラス・整数座標まで一致した画像は 4,995 枚。AP は上記の出力上限とスコア下限での値。Python に numpy、Pillow、onnxruntime、pycocotools を用意して次を実行する。画像は ZIP のまま読み込める。

```sh
python3 tools/evaluate_coco.py target/fixtures/yolo11n_320.onnx target/fixtures/yolo11n_320.nomi \
    /data/instances_val2017.json /data/val2017.zip target/coco-fp32
```

## YOLO11n の INT8 モード

公式の対称 INT8 モデルを PC 上で変換し、ブロック化した畳み込み、Swish のルックアップテーブル、ターゲット別の丸めを実行する。RGB888 は INT8 の NHWC 入力に直接変換し、検出時は必要な候補の分布だけを FP32 に戻す。

```sh
base=https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798/models/coco_detect/models
for chip in s3 p4; do
    curl -fL "$base/$chip/coco_detect_yolo11n_320_s8_v1.espdl" -o "target/fixtures/$chip.espdl"
    python3 tools/verify_int8.py "$chip" "target/fixtures/$chip.espdl" target/int8
done
target/release/nomi-host detect target/int8/s3.q8 810 1080 target/fixtures/bus.rgb
```

画像をまとめて渡し、INT8 の arena を 500 KiB に抑えるときは `nomi-host compile-espdl-small s3 MODEL.espdl MODEL.q8 --arena-report placement.json` を選ぶ。P4 は `s3` を `p4` に変える。同じ重みと丸めを使い、各層を同じ arena に収まる幅の帯で処理する。このモデルでは最初の畳み込みペアが 32 出力行ずつ、結合を含むペアが 8 出力行ずつになる。入力は従来どおり NHWC を一度書き込む。読み終えた画像領域を検出器自身が再利用するので、次の画像は推論ごとに書き込む。ESP-IDF の `CONFIG_NOMI_SIZE_OPT=y` では Rust ライブラリをフラッシュ容量優先でビルドできる。

カメラやファイルから量子化済みの NHWC データを順に渡せる場合は、`nomi-host compile-espdl-stream` で 475 KiB のプランを作る。`nomi_i8_info` の `input_bytes` はゼロになり、画像全体のバイト数は `nomi_i8_input_bytes` で取得できる。`nomi_i8_run_from_reader` または `nomi_i8_run_dual_from_reader` のコールバックで、要求された分を渡されたバッファに直接書き込む。YOLO11n 320 ではフレームごとに先頭から5回で読み終える。[照合と再現手順](../verification/README.md#int8-stream)

各機種向けの固定入力に対する 6 ヘッドを、同じモデルを実行した公式 ESP-DL v3.3.16 の出力と照合した。S3 と P4 の各 302,400 バイトが一致した。比較順は box0, score0, box1, score1, box2, score2。P4 の参照ファームは ESP-IDF v5.5.2 の `CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n` と ESP-EMU v1.4.0 の内蔵 rev3 ROM、S3 の参照ファームは S3 エミュレータで実行した。

| YOLO11n 320 の初回ビルド | モデルファイル | 推論 arena | S3 検証アプリ | P4 検証アプリ |
|---|---:|---:|---:|---:|
| FP32 | 10,469,704 B | 3,584,000 B | 187,776 B | 201,056 B |
| INT8 | 2,681,468 B | 896,000 B | 188,352 B | 201,696 B |

INT8 の S3・P4 両ファームも、エミュレータ上で全出力バイトが参照値と一致した。先の ESP-IDF ビルド例で `NOMI_YOLO_PACK` に機種別の `.q8`、`NOMI_YOLO_REFERENCE` に同じ機種の `*-verified.i8` を指定する。アプリの大きさには IDF の起動処理や検証処理を含む。静的モデルは別パーティションに置く。

COCO val2017 の同じ 5,000 枚・同じ後処理設定で公開 INT8 モデルも評価した。S3 用は 15,977 枠、AP 0.22055795、AP50 0.29844923。P4 用は 17,010 枠、AP 0.22606327、AP50 0.30943166。比較する FP32 の AP は 0.23707256。両機種用モデルは重みと出力の量子化スケールも異なる。

## PSRAM より大きい LLM を読み出す

`nomi::stream::StreamWeights` は重みを `ReadAt` から分割読み出しし、積和を FP32 で行う。SD カードやファイルを接続できる。BF16・FP32 は元の各重みのビット列を保存する。入力埋め込みと出力の重みを共有するモデルでは、同じ領域を再利用する。

```sh
hf download HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --local-dir target/smollm
target/release/nomi-host pack-llm target/smollm target/smollm.lm
target/release/nomi-host stream-generate target/smollm.lm 504,3575,282,4649,314 5
python3 tools/verify_stream_llm.py target/smollm target/smollm.lm
```

SmolLM2-135M-Instruct の元の BF16 重みを使い、ホストで「The capital of France is」から「 Paris. Paris is the」の 5 トークンを生成した。PyTorch/Transformers の FP32 推論と比較し、プロンプト 5 位置の全 245,760 logits の最大絶対誤差は 0.000147、各位置の argmax と生成 5 トークンはすべて一致した。モデルは 269,030,080 バイト、9 トークン分の arena は 633,124 バイト（KV 414,720 バイト）、別途 I/O バッファ 8,192 バイト。ホスト比較スクリプトは参照モデルを PC のメモリに展開する。

この生成で Rust がストレージから取得した総量は 2,194,783,552 バイト。RAM に収まることと、会話に適した速度が出ることは別々に評価する必要がある。実機でのトークン毎秒は未測定。

### LLM の重みを小さくする

`pack-llm HF_DIR MODEL.lm w8` または `w4` で行ごとに 32 個ずつの重みを対称量子化する。スケールは BF16、正規化ベクトルと KV キャッシュは FP32。各レイヤーの積和時にブロックを読み出す。元の BF16 を保持する形式と同じ API で実行できる。

| SmolLM2-135M の保存形式 | モデル | 上記プロンプトで 5 トークン生成する際の読出し総量 |
|---|---:|---:|
| 元の BF16 | 269,030,080 B | 2,194,783,552 B |
| W8 | 143,025,472 B | 1,166,900,932 B |
| W4 | 75,785,536 B | 618,362,020 B |

同じ量子化を独立に実装した PyTorch と 245,760 logits を照合し、最大絶対誤差は W8 で 0.0000444、W4 で 0.000116。5 トークンの生成も各形式の参照実装と一致した。このプロンプトでは W8 の続きは元の BF16 と同じで、W4 の続きは「 the City of Light.」に変わった。`tools/verify_stream_llm.py` に `--quant w8` または `--quant w4` を指定して再現できる。


### FP32 のチャネル結合を省く

Concat の出力が直後の 1×1 畳み込みだけに渡るとき、コンパイラは各入力のチャネルを元の領域から順番に積和する。YOLO11n の最大の結合コピーが消え、演算列 4,451 バイト、モデル 10,469,460 バイト、arena は 3,584,000 から 2,867,200 バイトになった。モデルと固定入力を揃えたホスト実行では全 302,400 個の FP32 データが結合コピーのある版とビット単位で一致した。

`nomi-host compile-small MODEL.onnx MODEL.nomi` は、隣接する畳み込み間のテンソルを 1 チャネルずつ受け渡す配置も探索する。各候補の生存期間を再計算し、arena の削減に寄与するペアを残す。YOLO11n では 2 ペアが選ばれ、arena はさらに **2,355,200 バイト**、モデルは 10,469,416 バイトになった。S3 と P4 の検証ファームはそれぞれ 192,400 バイトと 206,496 バイト。両エミュレータで 302,400 値すべてが FP32 参照の許容誤差内に入り、ホストでは従来の出力とビット単位で一致した。

### SD カードから ESP-IDF ファームで SmolLM2 を生成する

`examples/llm-sd` は SDMMC の FAT ボリュームから `MODEL.LM` を読み、固定の英文プロンプトで greedy 生成する。カードに `LOGITS.F32` があれば、各生成ステップで全 49,152 logits も比較する。モデルをファームウェアに含める必要はない。サンプルは ESP-IDF の標準 SDMMC ピン設定を使う。実機に載せる際はボードの SD 配線と電源を確認する。

```sh
# mtools、dosfstools を使って新しいエミュレータ用 FAT イメージを準備する
python3 tools/verify_stream_llm.py target/smollm target/smollm.lm --emit-reference target/LOGITS.F32
truncate -s 384M target/smollm-sd.img
mkfs.fat -F 16 -s 16 target/smollm-sd.img
mcopy -i target/smollm-sd.img target/smollm.lm ::/MODEL.LM
mcopy -i target/smollm-sd.img target/LOGITS.F32 ::/LOGITS.F32
idf.py -C examples/llm-sd -B "$PWD/target/llm-sd-s3" -D SDKCONFIG="$PWD/target/llm-sd-s3/sdkconfig" -D IDF_TARGET=esp32s3 build merge-bin
python3 tools/check_qemu.py target/llm-sd-s3 --esp-emu esp-emu --chip esp32s3 --psram-mib 8 --sd target/smollm-sd.img --marker 'nomi: LLM PASS' --timeout 4200
```

P4 はビルドターゲットを `esp32p4` に設定する。ESP-IDF v5.5.2 の rev 0.x/1.x 用ファームを使う場合、ESP-EMU に rev0 ROM と同じ世代の eFuse を指定する。C API の `nomi_lm_info` は文脈長から必要な領域を返し、`nomi_lm_generate` は呼出し元の読み出し関数から重みを取得する。`emit` でトークンと logits を受け取り、EOS 等の条件で生成を終了できる。

### プロンプトをまとめて読み込む

生成トークン数に続く数値で prefill のタイル幅を指定できる。例として `stream-generate target/smollm.lm 504,3575,282,4649,314 5 5` は、5 個のプロンプトトークンで層の重みを共有する。SmolLM2 の BF16 で 108,800 バイトの追加作業領域を使い、同じ 5 生成トークンまでの重み読出しを 2,194,783,552 から 1,345,436,992 バイトに削減した。W4 は 618,362,020 から 379,483,300 バイト、W8 は 1,166,900,932 から 715,685,572 バイト。3 形式とも生成トークンは逐次 prefill と一致した。Rust API は `Decoder::prefill_batched`。ESP-IDF 例の `CONFIG_NOMI_PREFILL_BATCH` を 1 にすると、追加領域を使わず逐次処理する。

### 生成中に入力の一部を再利用する

`nomi-host stream-text` と `stream-generate` では、`--prompt-lookup 3` を付けると、入力と生成済みの履歴から最大3個の次トークンを提案する。末尾と同じ並びを最長3トークンまで探し、同じ長さなら直近の出現を使う。モデルは候補を1タイルで評価し、greedy 選択と一致した部分の KV 行を確定する。最初に外れた位置ではモデル自身の選択を出力する。候補の生成にはトークン ID の履歴だけを使う。

```sh
target/release/nomi-host stream-text target/smollm.lm target/smollm.tok "The capital of France is" 16 8 --prompt-lookup 3
```

`stream-text` は辞書の EOS または生成上限で止まる。入力 ID を渡す `stream-generate` は、末尾に `--eos-id ID` を指定すると、その ID を出力して終了する。デコード時は prefill の作業領域を再利用し、候補タイル・履歴・候補 ID が収まる大きさを起動時に確保する。生成上限や prefill のタイル幅によって必要量が変わる。[標準の greedy 生成との比較](../verification/README.md#llm-prompt-lookup)

### UTF-8 のプロンプトで生成する

`pack-tokenizer` は SmolLM2 の ByteLevel BPE 辞書・マージ順位・文字種を 927,211 バイトのファイルに格納する。エンコードとデコードは組み込み向け Rust で動く。Hugging Face tokenizers と、WikiText-2 のテスト全行、日本語、絵文字、制御文字、特殊トークンを含む 5,369 入力を比較し、延べ 366,765 個のトークン ID がすべて一致した。

```sh
target/release/nomi-host pack-tokenizer target/smollm target/smollm.tok
target/release/nomi-host stream-text target/smollm.lm target/smollm.tok "The capital of France is" 5 5
python3 tools/verify_tokenizer.py target/smollm target/smollm.tok --parquet /data/wikitext-test.parquet
mcopy -i target/smollm-sd.img target/smollm.tok ::/TOKEN.TOK
```

SD サンプルは `TOKEN.TOK` があると英文をデバイス側でトークン化し、生成した文字列を UART に出す。エンコード用の辞書を解放してからモデルの arena を確保し、生成中はカードから該当トークンのバイト列だけを読む。独自の入力にはカードに UTF-8 の `PROMPT.TXT`（1～512 バイト）を置く。`LOGITS.F32` を併用する場合は同じモデル・同じプロンプトの参照値を使う。サンプルは入力末尾の改行もそのまま読む。

### INT8 の検出器を 4 MiB フラッシュ構成に収める

初期の結合版コンパイラは、結合してから 1×1 畳み込みに入る NHWC 入力を直接読み、直前の 2 倍 nearest 拡大も必要な位置で行う。元と同じ積和の末尾で一度だけ機種別の丸め・活性化を適用する。S3、P4 とも YOLO11n の arena は 896,000 から **716,800 バイト**、モデルは 2,680,388 バイト、うち演算列は 6,404 バイトになった。ホストで両機種の全 302,400 出力バイトが公式 ESP-DL の検証値と一致した。ESP-IDF の新規ビルドで `SDKCONFIG_DEFAULTS` に `examples/esp-idf/sdkconfig.yolo-i8` の絶対パスを渡すと、検証用の参照データも含めて 4 MiB 用のパーティションを使える。

### 長い入力向けの実験用 BF16 KV キャッシュ

重みの形式とは独立に、`nomi-host --kv bf16 stream-text ...` または `Decoder::with_kv(..., KvPrecision::Bf16)` を選べる。RoPE 適用後のキーと値を最近接偶数丸めの BF16 で保持する。SmolLM2 の KV は 1 トークン当たり 46,080 から 23,040 バイトになる。積和と softmax は FP32。精度重視の既定値は FP32 キャッシュ。

このモードの 5 入力位置・245,760 logits は、同様に BF16 の KV を使う PyTorch eager と最大 0.02845 異なり、既定モードの照合基準（絶対 0.001、相対 0.00005）を超えた。FP32 の和を 1 要素ずつ取る NumPy 参照との最大差は 0.00924。5 個の生成 ID は NumPy 参照と一致した。`tools/verify_stream_llm.py --kv bf16` と `tools/reference_ordered.py` は元の閾値で差を検出する。組み込み側では `CONFIG_NOMI_KV_BF16=y` で選択する。カードの `TOKENS.U32` があれば、独立に求めた生成 5 トークン（リトルエンディアン u32）とも照合できる。

### S3 / P4 の 128-bit PIE カーネル

ESP-IDF ビルドでは、入力と重みが 16 バイト境界に揃い、入出力が 16 チャネルずつ揃うブロックに PIE の積和命令を使う。残りのチャネルは Rust で処理する。S3 は入力と重みの範囲に応じて複数の 16 積ブロックを 20 ビットの積算器に連結し、オーバーフローする前に 32 ビットの途中和へ足し戻す。P4 は rev3 以降用ファームで 32 ビットの積算器を使う。コンパイラは重みバンクの開始位置も 16 バイトにそろえ、通常版の YOLO11n モデルは S3 が 2,656,608 バイト、P4 が 2,661,776 バイト。既存の `.q8` も読み込める。

初期の PIE 実装では、ESP-EMU v1.4.0 上で同じ入力・モデル・メモリ配置の YOLO11n 推論を比較した。ESP-IDF v5.5.2、Rust release、単一タスク。演算の間に入る FreeRTOS の待機を除いたゲストのサイクルカウンタを積算した。S3 は 8 MiB、P4 rev3 は 32 MiB の PSRAM 設定。

| ターゲット | スカラのゲストサイクル | PIE のゲストサイクル | スカラ / PIE | 検証アプリのサイズ（スカラ → PIE） |
|---|---:|---:|---:|---:|
| S3 | 9,642,109,394 | 1,526,701,284 | 6.32 倍 | 193,200 → 193,520 B |
| P4 rev3 | 8,326,093,622 | 932,623,706 | 8.93 倍 | 207,984 → 208,240 B |

全構成で 302,400 出力バイトが公式 ESP-DL の参照と一致した。実機で同じサイクル数や倍率が出るかは未測定。再現には上記の INT8 ファームを `CONFIG_NOMI_PIE=y` / `n` の別ビルドで作り、`YOLO PASS` の `active_cycles` を比較する。P4 rev3 は両ビルドに `CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n` を指定する。S3 の内側のカーネルは 16 回のベクトル重みロードと 16 回のベクトル積和で 256 個の符号付き積和を処理する。

### TinyStories の 15M モデルをパックする

`nomi-host pack-v0 INPUT.bin MODEL.lm [f32|w4|w8]` で llama2.c の v0 FP32 チェックポイントを変換する。元データを保持する FP32 と、32 重みごとの W4/W8 が使える。`nomi::stream::MappedWeights::mapped` と C API の `nomi_lm_generate_mapped` はフラッシュなどにマップした重みをその場で読み、I/O バッファを必要としない。

15M の `stories15M.bin`（元 60,816,028 バイト）を変換すると、FP32 は 60,766,912 バイト、W8 は 16,152,256 バイト、W4 は **8,558,272 バイト**。16 トークン続けて greedy 生成し、各形式の重みを独立に復元した llama2.c の出力と、プロンプトを含む 20 位置の全 640,000 logits を比較した。最大絶対誤差は FP32 0.0000287、W8 0.0000334、W4 0.0000315。各形式で参照と 16 個の生成 ID が一致し、W4 は FP32 と 16 個目の ID が異なった。元のモデルは [karpathy/tinyllamas の固定版](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add)。照合には `python3 tools/verify_v0_pack.py INPUT.bin run.c MODEL.lm --mode w4` を使う。

### 任意の Llama トークン列を SD から与える

`PROMPT.U32` にモデル用のトークン ID をリトルエンディアン u32 で置くと、既定の英文プロンプトを差し替えられる。`PROMPT.TXT` を使う場合は `PROMPT.U32` をカードから外す。`CONFIG_NOMI_GENERATE_TOKENS` は検証する生成ステップ数。検証アプリは EOS の後も指定数まで比較する。対話用のホスト `stream-text` は EOS で終了する。`tools/verify_stream_llm.py --emit-prompt PROMPT.U32 --emit-reference LOGITS.F32 --emit-tokens TOKENS.U32` で、同じプロンプトと参照値を用意できる。

### SD と PSRAM を使わずに 15M を動かす

16 MiB フラッシュから W4 の TinyStories 15M と Llama の SentencePiece BPE 辞書をマップした。S3、P4 とも ESP-IDF の `CONFIG_SPIRAM` を無効にしたエミュレータで「Once upon a time」から「, there was a」の 4 トークンを生成した。内部 RAM の推論 arena は **249,568 バイト**、検証アプリは S3 203,056 バイト、P4 207,648 バイト。両機種の全 128,000 logits が llama2.c 参照の許容誤差内で、最大絶対誤差は 0.0000229。SD カードや外部 RAM がない構成でも、この長さの推論を実行できる。

```sh
hf download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --revision fe8a4ea1ffedaf415f4da2f062534de366a451e6 \
  --include tokenizer.json config.json --local-dir target/llama-vocab
target/release/nomi-host pack-tokenizer target/llama-vocab target/llama.tok
target/release/nomi-host pack-v0 target/fixtures/stories15M.bin target/stories-w4.lm w4
python3 tools/verify_v0_pack.py target/fixtures/stories15M.bin target/fixtures/run.c target/stories-w4.lm \
  --mode w4 --new-tokens 4 --emit-reference target/stories-gold.f32
idf.py -C examples/esp-idf -B "$PWD/target/flash15m-s3" -D IDF_TARGET=esp32s3 \
  -D SDKCONFIG="$PWD/target/flash15m-s3/sdkconfig" -D SDKCONFIG_DEFAULTS="$PWD/examples/esp-idf/sdkconfig.llm-flash" \
  -D NOMI_LLM_PACK="$PWD/target/stories-w4.lm" -D NOMI_LLM_TOKENIZER="$PWD/target/llama.tok" \
  -D NOMI_LLM_REFERENCE="$PWD/target/stories-gold.f32" build merge-bin
```

W8 で 15M モデルを使う場合は `pack-v0` と参照生成の形式を `w8` にし、32 MiB フラッシュ用の `examples/esp-idf/sdkconfig.llm-flash32` を指定する。デバイスで 16 トークンを照合する場合は `--new-tokens 16` で参照を作る。参照ファイルは検証用パーティションに置く。

Llama の辞書は 812,161 バイト。日本語・制御文字・追加トークンを含む 5,369 件で Hugging Face と全 415,582 トークン ID が一致し、全 32,000 語彙のデコードも照合した。SmolLM2 の ByteLevel でも全 49,152 語彙のデコードが一致した。

フラッシュ推論の既定は語彙を 256 行ずつ射影する。32,000 語彙の全 logits を同じ順序で計算し、タイルごとに結果を渡す。語彙出力に使う RAM は 128,000 バイトから 1,024 バイトになった。コンテキスト 20 の TinyStories 15M W4 では推論 arena が **288,528 バイト**で収まり、S3 と P4 の内部 RAM だけで 16 トークンを生成した。両機種で全 512,000 logits を独立の llama2.c 参照と照合し、最大絶対誤差は 0.0000315。 `CONFIG_NOMI_LOGIT_ROWS=0` で全語彙の一括取得もできる。

### FP32 YOLO11n を 640×640 で動かす

固定版 320 モデルの学習済み重みをそのまま使い、入力、出力、注意層の空間形状を変換する。PC 側で融合する演算を選び、最近傍拡大は次の 1×1 畳み込みから元の画素を直接読む。連続する畳み込みは、次段の出力 16 行に必要な中間行を 1 チャネルずつ計算する。640 の FP32 arena は 9,420,800 から **8,234,240 バイト**になった。モデルファイルは 10,469,584 バイト。16 MiB Flash・8 MiB PSRAM の S3 QEMU で、6 ヘッドの全 1,209,600 値を ONNX Runtime と照合し、全要素が 320 と同じ許容誤差内に収まった（最大絶対誤差 0.0001335）。

```sh
python3 tools/resize_yolo.py target/fixtures/yolo11n_320.onnx 640 target/yolo640.onnx
target/release/nomi-host compile-small target/yolo640.onnx target/yolo640.nomi
python3 tools/verify_yolo.py target/yolo640.onnx --compact
python3 tools/yolo_reference.py target/yolo640.onnx target/yolo640-reference.f32
```

デバイス用のビルドは上の FP32 用コマンドで `NOMI_YOLO_PACK` と `NOMI_YOLO_REFERENCE` をこの 2 ファイルに置き換える。大きい演算の途中でタスクを譲るサンプルは、`nomi_run_with_callbacks` に渡したフックで経過時間を確認する。COCO val2017 の 320 全 5,000 枚では、以前の compact FP32 と結合入力の INT8（S3 / P4）の各候補が、対応する融合前の実装と全検出枠・スコアまで一致した。

`nomi-host inspect MODEL` は重みファイルと推論 arena のバイト数を表示する。グラフには `--ops` を付けると、各演算の番号・形状・入出力範囲を確認できる。INT8 検証アプリで `CONFIG_NOMI_PROFILE_OPS=y` にすると同じ番号にゲストサイクル数が出る。LLM は `nomi-host inspect MODEL.lm 128` のように文脈長を指定すると、ヘッダーだけを読んで FP32 / BF16 KV と語彙タイルの必要量を計算する。

公式 INT8 エンジンが報告する可変テンソル用の PSRAM は 1,024,000 B。Nomi の行分割版は同じ入出力に 512,000 B、行入力版は 486,400 B を使う。公式との比較には同じ量子化済みモデルを用い、S3 の HalfUp と P4 の HalfEven をそれぞれ維持する。[比較アプリと測定手順](../verification/README.md)

### Qwen2.5 の日本語プロンプト

`nomi-host pack-llm HF_DIR MODEL.lm [w4|w8]` は全層が通常の因果注意を使う Qwen2 にも対応する。Q/K/V のバイアスは重みの量子化設定にかかわらず元の値を保つ。Qwen2.5-0.5B-Instruct は原版 BF16 で 988,120,896 バイト、W4 で 278,139,456 バイト。日本語の質問を公式チャットテンプレートで構成し、ホストで 42 位置の全 6,381,312 logits を独立の PyTorch 推論と比較した。最大絶対誤差は BF16 0.0004194、W4 0.0005627。各形式で全 12 ステップの greedy ID が対応する参照と一致し、終了トークンまでの出力はそれぞれ「日本の首都は東京です。」「日本の首都は、東京です。」だった。[検証した Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

入力 3 チャネルや出力 8 チャネルの小さい畳み込みでは、受容野を 16 バイト境界の一時領域でまとめる。追加の重みは 1,360 バイト、局所バッファは 144 バイト。全検出器の arena は同じ 716,800 バイトで、同一出力のゲストサイクルは S3 941,530,682、P4 rev3 492,971,266 になった。FP32 の 640×640 は P4 rev3 の 8 MiB PSRAM 設定でも全 1,209,600 値が許容誤差内で、最大絶対誤差は S3 と同じ 0.0001335。

Qwen 用の辞書は `pack-tokenizer` で作れる。15万語彙を扱う BPE と NFC 正規化をデバイス側で実行する。辞書は 3,451,743 バイト、Unicode の表は辞書に格納する。Hugging Face tokenizers 0.22.2 と、Unicode 17 の正規化テストに含まれる文字列・WikiText・日本語・制御文字を合わせて 105,539 件、全 612,301 トークン ID および全 151,665 語彙のデコードが一致した。ホストの `stream-text` は EOS で止まり、SD サンプルは `PROMPT.TXT` から直接入力できる。

P4 rev3 エミュレータでは、この辞書と W4 モデルを SD に置き、日本語の質問を UTF-8 から35トークンに変換して生成した。終了記号までの返答は「日本の首都は、東京です。」。検証用ファームはその後も指定した12ステップまで進め、全1,823,232 logits を量子化した PyTorch モデルと照合する。[カードの準備と計測値](../verification/README.md#llm-sd-profile)

UART で回答を読みながら生成するには、`examples/llm-sd` で `CONFIG_NOMI_STREAM_RESPONSE=y` を指定する。カードには `MODEL.LM`、`TOKEN.TOK` と、チャットテンプレート適用済みの `PROMPT.TXT` または入力 ID の `PROMPT.U32` を置く。`Generated: ` に続いて回答のバイトが届き、辞書の EOS または `CONFIG_NOMI_GENERATE_TOKENS` の上限で終了する。UART の受信側は、トークン境界をまたぐ UTF-8 を連続したバイト列として読む。

このモードは語彙を最大256行ずつ評価し、各トークンで最上位の ID を選ぶ。エミュレータでも `tools/check_qemu.py` に `--live-uart` を付けると、改行を待たず回答が表示される。終了時の `first_byte_us` はマウント後から最初の回答バイトを UART に flush するまで、`end_us` は最終改行を flush するまでの時間。先頭が EOS なら `first_byte_us=0` になる。`TOKENS.U32` または `LOGITS.F32` をカードに置くと、同じファームで固定ステップの照合とステップ別ログを使える。

SD 推論の UART ログでは、`step=0` がプロンプトを処理して最初のトークンを返すまで、`step=1` 以降が各トークンの生成時間。`read_us` はモデルファイルの読み取り、`yield_us` は読み取りの合間にタスクを休ませた時間、`other_us` は残りの処理で、3つの合計が `elapsed_us` になる。`setup_us` は SD マウント後の辞書・プロンプト処理と推論バッファの準備にかかった時間。参照 logits の照合と生成済みテキストの出力は各ステップの外で行う。

`CONFIG_NOMI_PREFILL_BATCH` は 1～128 で、実際のプロンプト長までの入力をまとめて処理する。`CONFIG_NOMI_SD_WEIGHT_CACHE_MIB` はモデル重みを常駐させる PSRAM の上限（MiB）で、既定は 0。正の値を設定すると、arena と prefill の作業領域を確保した後、チェックポイントの末尾を一度読み込む。その初期読み込みも `step=0` に含む。連続領域を確保できなければ `resident weight bytes=0` と表示して SD から生成を続ける。キャッシュは元の重みのバイト列を保持し、各ステップの `model_bytes` と `reads` はモデルファイルに実際に要求した量と回数を示す。[計測結果と再現手順](../verification/README.md#llm-sd-profile)

### FAT のファイルサイズを超えるモデル

`nomi-host pack-llm-parts HF_DIR NEW_DIR 1024` は、元の BF16 / FP32 の重みを最大 1 GiB ずつ `MODEL.000`、`MODEL.001` の順に直接書き出す。末尾に `w4` または `w8` を付けると量子化できる。Hugging Face の分割 safetensors はインデックスから読み、単一ファイルへの結合は不要。ホストの `inspect` と `stream-text` には出力ディレクトリを指定できる。SD には連番ファイルを直下に置く。サンプルは `MODEL.LM` があればそちらを優先する。

Qwen2.5-3B-Instruct の分割チェックポイントの変換で原版 BF16 が 6,172,061,760 バイト、W4 が 1,736,671,296 バイトになった。BF16 のホスト生成では「日本の首都は」に続く 3 ID は PyTorch と一致した。入力 3 位置の 455,808 logits のうち 31,348 値が既定の許容誤差を超えた（最大絶対誤差 0.004752）。このモデルの数値一致と ESP での生成完了は未確認。

### ボードの空きメモリに合わせる

`compile-budget` には使用できる連続 arena のバイト数を渡す。通常の畳み込みが収まればそれを選び、必要なときだけ連続層を融合する。残りの容量で出力のストリップを広げ、同じ境界行を再計算する回数を減らす。予算に入る候補がなければ診断を出して終了する。検証アプリのメモリ不足ログには最大の連続 PSRAM ブロックも表示される。

```sh
nomi-host compile-budget yolo640.onnx yolo640.nomi 8257520 --arena-report placement.json
python3 tools/verify_arena.py placement.json
```

P4 rev3 エミュレーターの 8 MiB 構成では、モデルをマップした後の最大連続 PSRAM が 8,257,536 B だった。8,275,200 B のプランでは確保に失敗した。上の例ではアラインメント用に 16 B を引いた値を予算とし、23 行・8,252,160 B を選択できた。全 1,209,600 値が許容誤差内で、ゲストサイクルは既定の 16 行の 35,836,291,626 から 35,820,763,229 になった。カメラなどにも PSRAM を使うアプリは、そのバッファを確保した後の値を使う。

S3 と P4 の 640×640 省メモリ版では、同じ入力・既存プランと全 1,209,600 値がホストでバイト単位まで一致した。両方のエミュレーターで同じ入力を独立の ONNX Runtime 参照とも照合している。P4 rev3 の全推論は従来の 35,953,818,684 から 35,836,291,626 ゲストサイクルになった。コピー量の削減に比べて全体の速度差は約 0.33% だった。

### 重みの精度と 1 トークンの読み取り量

`nomi-host inspect MODEL.lm 128` の `decode_weight_bytes_per_token` は、全語彙を射影する通常のデコード 1 ステップでモデルから読むバイト数。ヘッダー、辞書、KV は別に扱う。SmolLM2-135M の原版 BF16 は 269,031,168 B、W8 は 143,026,020 B、W4 は 75,785,796 B。ストレージの持続読込速度で割ると、重みの読み込みだけに必要な時間の下限が分かる。

SmolLM2-135M の WikiText-2 raw test で全方式の記録が揃った 327 窓、41,529 個の予測を比較した。128 トークンごとに文脈をリセットした条件で、perplexity は PyTorch 原版 40.783560、nomi 原版 BF16 40.783560、W8 40.934039、W4 62.208102。W4 の読み取り削減にはこの標本で明確な精度低下があった。窓の範囲と top-1 正解率を [検証データ](../verification/results.json) に収録した。

640 の COCO val2017 全 5,000 枚も評価した。スコア下限 0.25・IoU 0.7・最大 10 枠で、新しい共有・注意カーネルの検出行は旧プランと全画像で一致した。独立に前後処理した ONNX Runtime とも検出数はともに 22,904 枠で、AP は nomi 0.31632962、ONNX Runtime 0.31632950。4,996 枚でクラス・整数座標・順序がそろった。
