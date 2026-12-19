# ESP の演算を単独で検証する

[モデル全体の計測](verify-profile.ja.md) で候補を絞ったら、対象の演算に合わせて次の検査を選ぶ。
ESP-EMU の出力をホストや独立した整数計算と照合する。検査用の入力で測った時間は実モデルの速度集計に含めない。

| 確認したいこと | 使う検査 |
| --- | --- |
| 境界の処理、丸め、書き込み範囲 | [ガード領域付きの量子化グラフ](#esp-のカーネルを単独で検査する) |
| P4 の INT16 Attention の積和と左シフト | [PIE の単体検査](#p4-の-pie-を直接検査する) |
| 量子化演算で取り得る全入力値 | [`sweep`](#単一の演算にすべての入力値を通す) |
| Attention、射影、正規化、3×3 畳み込み | [FP32 のビット列の照合](#モデルなしで-esp-の-fp32-演算を検証する) |

## ESP のカーネルを単独で検査する

[検査用グラフ](../host/examples/kernel_fixture.rs) は ESP-DL のモデルを用意せずに実行できる。両チップに共通する検査対象は次のとおり。

- 2〜7 タップの時系列畳み込みの向き、非整列入力、積和の上限
- 行列積の端数、行の先頭が揃わない畳み込み、Softmax の丸め、複数入力の連結、チャンネルの並べ替え
- 平均プーリング、INT8・INT16 の深さ方向の畳み込み、画像端の窓、7×7 と RGB の畳み込み、1×1 の出力端数、INT16 入力と INT8 または INT16 の重み
- 1 画素の全結合層の 2 コア分割、S3 の 20 ビット累積値を退避する間隔、最後の短い区間
- 双線形補間の境界、INT8・INT16 の LayerNorm の定数行、丸めの中間値、二乗和の 40 ビット境界

P4 では Attention の係数がゼロになる位置を変えた INT8 の検査と、入力の配置や最後のタイルの長さを変えた INT16 の検査を加える。各出力の前後にガード領域を設け、入力やガード領域を含む作業領域全体を最終出力として照合する。

[共通ファームの手順](verify-profile.ja.md#共通ファームを作る) で `nomi-host` と Nomi ファームをビルドし、同じシェルで実行する。ここでは参照用の ESP-DL ファームを省ける。

```sh
cargo run --release --locked -p nomi-host --example kernel_fixture -- "$chip" "$b/cases"
target/release/nomi-host inspect "$b/cases/model.q8"
python3 "$v" run "$chip" "$b/cases/model.q8" "$nomi" "$b/guard" \
  --packed --input "$b/cases/input.i8" --check-ops --rounds 1 --cores both
```

検査件数は `inspect` の `operations` で確認する。例として 2026 年 12 月 17 日の `0e0e2d7` では S3 が 570 演算、P4 が 601 演算（INT8 Attention 21 件と INT16 Attention 10 件を追加）だった。

追加の検査には出力先を変え、`--input "$b/cases/input.i8"` を `--pattern edges` または `--pattern random` に置き換える。失敗した演算は同じ入力に `--op 番号` を付けて切り出せる。比較先はホストのポータブル実装。対象は出力の一致と範囲外の書き込みで、実モデルの性能評価からは除外する。

## P4 の PIE を直接検査する

P4 の INT16 Attention で桁上がりや符号を調べるときは、[PIE 単体検査](../tests/pie/main/attention.c)を使う。FP32 への変換前に、値ベクトルと係数の積和を 64 ビット整数で直接照合する。8〜64 行の 15 通り、行間隔 8 通り、境界値を含む 3 種類のデータについて、8 レーンずつ計 2,880 個を比較する。INT16 の再量子化では、1〜14 ビットの左シフトと飽和処理を各 65,536 入力で調べる。

```sh
out="$PWD/target/pie-esp32p4"
mkdir -p "$out"
idf.py -C tests/pie -B "$out/build" -D IDF_TARGET=esp32p4 -D SDKCONFIG="$out/sdkconfig" build merge-bin
python3 tools/check_qemu.py "$out/build" --esp-emu esp-emu --chip esp32p4 \
  --marker 'nomi: PIE attention PASS' --fail-on-reset
```

## 単一の演算にすべての入力値を通す

[共通ファーム](verify-profile.ja.md#共通ファームを作る) と同じ版の `nomi-host` を使う。
以下の番号は 2026 年 12 月 17 日時点の `full` パックの例。番号はコンパイル後の 0 始まりで、変換器やプランで変わる。演算名と番号は `operators.csv`、入力の大きさは `report.json` の `graph.ops` で確認する。
例えば P4 の文字認識モデルでは、次の `Wide.Lookup` の入力が 92,160 要素あるので、符号付き INT16 の 65,536 値をすべて通せる。

```sh
ocr="$espdl/models/pp_ocr_v6/models/p4/pp_ocr_v6_rec_s16.espdl"
python3 "$v" sweep p4 "$ocr" "$nomi" "$b/ocr-lookup" --op 1 --cores both
```

`sweep` は `Lut`、`Tensor.Clip`、`Wide.Requant`、`Wide.Lookup`、両入力が同じテンソルを指す `Wide.Binary` の二乗に対応する。対象の入力領域に INT8 なら 256 要素、INT16 なら 65,536 要素以上が必要。最小値から順に並べ、残りには同じ列を繰り返す。入力範囲と出力範囲が重なる場合は拒否する。二乗はスケールが正の 2 のべき乗の場合に対応する。

二乗は途中で FP32 に変換すると値が変わる場合がある。例えば `8194 × 8194 / 65536` は最後に一度だけ丸めれば 1025 だが、積を先に FP32 にすると 1024 に丸められる。[話者照合](profile-audio.ja.md#話者照合を公式-wav-から再現する) では二乗を `Wide.FrameMean` に融合しているので、`--require-match 8 13` で ESP-DL の二乗平均と照合する。

INT8 の `Lut` では、ReLU、符号付き入力順に並べた 256 バイトの表、4 列をまとめて格納した表のいずれも、−128 から 127 の順に期待値を復元する。たとえば S3 用のファームをビルドした状態で次を実行すると、YOLO11n 320 の変換表を 1 コアと 2 コアで検査できる。

```sh
yolo="$espdl/models/coco_detect/models/s3/coco_detect_yolo11n_320_s8_v1.espdl"
python3 "$v" sweep s3 "$yolo" "$nomi" "$b/lut-all" --op 12 --cores both
```

`PRelu` は 256 画素以上あれば、各チャンネルに −128 から 127 までの全値を渡せる。隣り合うチャンネルでは入力値を 1 ずつずらし、モデル内の傾き、正負で異なるシフト、丸め、飽和を検査する。たとえば `human_face_feat_mfn_s8_v1.espdl` の `--op 5` は 128 チャンネル、`--op 34` は 256 チャンネルを検査する。

`Transformer.Rotary` と `Transformer.RotaryKeys` では実部と虚部を組にして、符号付き 8 ビットの全 65,536 組を渡す。実際の位置ごとの係数とシフトを使い、それぞれの結果を飽和まで検査する。全係数それぞれについて全組を走査する検査ではない。P4 の LT-DETRv2 512 では `--op 23` と `--op 225` で 14 ビットと 15 ビットの右シフトを検査できる。`--op 24` と `--op 226` はキーを 16 行ずつ転置した配置にも対応し、端数の行を含めて比較する。差があれば転置前の行とチャンネル、入力の組が分かる。

独立した Python の整数計算とホストのバイト列を比較し、さらに各コア設定の Nomi ファームを検査する。ホストでずれた場合は入力値と期待値、実際の値を表示する。結果は `sweep.json` と `nomi.log` に残る。差し替えた中間値に対する検査なので、ESP-DL とのモデル全体の照合や速度集計からは分離している。

## モデルなしで ESP の FP32 演算を検証する

[`tests/fp32`](../tests/fp32) は SD カードもモデルも使わず、最初に値がずれた演算名、ケース番号、要素番号、期待値と実際の FP32 ビット列を表示する。ESP-IDF 5.5.2 の環境で実行する。S3 は Rust の `+esp`、P4 は `riscv32imafc-unknown-none-elf` が必要になる。

```sh
cargo test --locked --manifest-path tests/fp32/Cargo.toml
for target in esp32s3 esp32p4
do
  out="$PWD/target/fp32-$target"
  idf.py -C tests/fp32 -B "$out" -D IDF_TARGET="$target" -D SDKCONFIG="$out/sdkconfig" build merge-bin || exit 1
  python3 tools/check_qemu.py "$out" --esp-emu esp-emu --chip "$target" --marker 'nomi: FP32 checks PASS' || exit 1
done
```

両チップで、キー数、物理ストライド、スケールを変えた 350 通りの Attention を通常の実装と照合する。さらに 192 通りで、読み終えた Query だけに出力を書き戻せることを確認する。射影はチャンネル数 1〜35、重みの開始位置 4 通り、処理単位 1〜4 個で結果と書き込み範囲を検査する。S3 は積と加算を個別に丸める経路と融合する経路の両方で計 1,120 件、P4 は個別に丸める経路で 560 件を実行する。

S3 では行の正規化 65,885 要素と指数関数の内部で使う除算 262,144 件も通常の除算と比較する。ケースは固定シードで再現できる。ホスト上の `cargo test` は Attention の入力と参照計算を確認する。ターゲット固有の命令は上のループで検査する。

S3 の Softmax は、最大値との差が −54 以上の間、指数関数と加算を一つのループで実行する。範囲を外れた先頭要素から通常の計算に戻る。102 通りの境界検査では、途中の和と未処理の末尾も照合する。全要素が範囲内のときは、行ごとに求めた逆数と積の残差で除算の丸めを補正する。この経路も通常の FP32 除算 264,194 件と照合する。[Markstein の補正法の前提](https://www.cl.cam.ac.uk/~jrh13/slides/sri-13jan00/slides.pdf#page=11) を参照。

通常の検査は指数関数の 153,538 入力を抜き取る。次の手順では、専用の引数縮小と多項式を通る全 156,762,112 通り（ビット列 `0xb9000001`〜`0xc2580000`）を S3 上の `libm::expf` と比較する。上の S3 ビルドを利用する。

```sh
out="$PWD/target/fp32-esp32s3"
NOMI_CHECK_ALL_EXP=1 idf.py -C tests/fp32 -B "$out" -D SDKCONFIG="$out/sdkconfig" build merge-bin
python3 tools/check_qemu.py "$out" --esp-emu esp-emu --chip esp32s3 --timeout 21600 --marker 'nomi: FP32 checks PASS'
```

ログの `exp checks=156762112` と末尾の `FP32 checks PASS` を両方確認する。

3×3 畳み込みは両チップで 972 条件を検査する。ストライド 1 と 2、グループ分割、上下左右の端、全体実行と 1 行ずつの実行を含む。出力の前後にも検査値を置き、スカラー参照と FP32 のビット列が一致し、書き込み範囲を越えないことを確かめる。対象外の形状は従来の経路を使う。

### 積和とデータ移動のコストを分ける

`NOMI_FP32_RATES=ON` にすると、検査後に別々に丸める FP32 の乗算と加算を 1 コアと 2 コアで計測する。通常の検査用ビルドから分けるには、新しいビルド先を使う。

```sh
for target in esp32s3 esp32p4
do
  out="$PWD/target/fp32-rates-$target"
  idf.py -C tests/fp32 -B "$out" -D IDF_TARGET="$target" \
    -D SDKCONFIG="$out/sdkconfig" -D NOMI_FP32_RATES=ON build merge-bin || exit 1
  python3 tools/check_qemu.py "$out" --esp-emu esp-emu --chip "$target" \
    --fail-on-reset --timeout 1800 --marker 'nomi: FP32 checks PASS' > "$out/rates.log" || exit 1
done
```

各ワーカーが 7,077,888 回の積和を行い、2 コアでは仕事量も 2 倍になる。`register` はレジスタに置いた 1.5 と 0.5 を掛けて 4 本の和に加える。`projection` は 384 入力チャネル、48 位置、4 出力チャネルの行列積を 96 回行う。前者は全レーンの和、後者は最終回の出力全要素をスカラー参照と照合する。計時には起動済みのワーカーへの依頼、合流、結果の検査を含む。

| 対象 | レジスタ内 1 コア | レジスタ内 2 コア | 行列積 1 コア | 行列積 2 コア |
| --- | ---: | ---: | ---: | ---: |
| S3 160 MHz | 79.968 | 159.916 | 69.661 | 139.323 |
| P4 rev3 400 MHz | 198.410 | 396.743 | 160.522 | 321.014 |

`131e794` の検査コード、ESP-EMU 1.5.0、各 1 起動内で 3 回のゲスト時間の中央値。単位は百万積和/秒（`mac / us`）。行列積にはデータの読み書き、ループ制御、初期化なども含まれる。実機の命令の並列実行、キャッシュや PSRAM の影響、チップの使用率は未測定。

[Depth の計測に当てはめる](profile-sd.ja.md#目標時間との差を測る) · [ESP-EMU の計測手順に戻る](verify-profile.ja.md)
