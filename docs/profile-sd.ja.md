# SD 上のモデルを工程別に比較する

ESP-EMU 1.5.0 のゲスト時間を測る。ファームの計時は SD のマウント後に始まり、ファイルを閉じる前に終わる。入力、重み、一時データの読み書きと出力の書き込みを含む。実機の転送速度は未測定。

| 調べたいこと | 手順 |
| --- | --- |
| 推論のどの工程に時間がかかるか | [Depth Anything の実行を記録する](#depth-anything-の実行を記録する) |
| どの工程がヒープの上限を決めるか | [工程別にヒープのピークを調べる](#工程別にヒープのピークを調べる) |
| 目標時間に届くにはどの工程を何倍速くする必要があるか | [目標時間との差を測る](#目標時間との差を測る) |
| Attention の転置を省くとどれだけ得か | [先頭ヘッドで配置を選ぶ](#先頭ヘッドで配置を選ぶ) |
| FP32 の積和を省く余地がどこにあるか | [Depth のゼロと丸めを数える](#depth-のゼロと丸めを数える) |
| GELU と最終段の畳み込みで出力を保って短縮できたか | [Depth の中間値で比較する](#depth-の中間値で比較する) |
| 入力音声の何倍の時間がかかったか | [Whisper の音声長と実時間係数を読む](#whisper-の音声長と実時間係数を読む) |
| 追加の RAM にどの一時ファイルを置くか | [ファイル別の容量と時間を比べる](#一時ファイルを-ram-に置く候補を調べる) |
| 同じ画像の特徴量を使い回すと何回目から得か | [FastSAM のマスクと EfficientSAM の埋め込み](#画像の保存にかかる時間と再利用の効果) |
| 最初の指示と次の指示で応答時間がどう変わるか | [EfficientSAM の逐次処理](#同じ画像に続けて指示したときの応答時間) |
| 画像からの回答と保存済み特徴量からの回答を分けて測るには | [SmolVLM の直接入力と保存済み特徴量](#smolvlm-の直接入力と保存済み特徴量を測る) |

SD から重みを読みながら言語モデルで生成する場合は、[生成の計測と全ロジットの照合](llm-profile.ja.md)を使う。最初のトークンまでの時間、次のトークンからの生成時間、照合を除いた推論合計を比較できる。

## Depth Anything の実行を記録する

[モデルの準備](../models/README.md#depth-anything-v2-small) で `--source-size 512 512 --net-size 518 518` を指定する。512×512 の RGB 画像を 518×518 に拡大して推論し、512×512 の相対深度を返す。サイズを省略すると小さなテスト入力になる。

`target/depth` に `model.bin`、`input.bin` とホストで検証した `output.bin` を揃える。[専用ファームの環境](../examples/model-sd/README.md#build-and-run) を有効にして、リポジトリ直下から Bash で実行する。以下は P4 の例。S3 では `chip=esp32s3` に変更する。

```sh
chip=esp32p4
build="$PWD/target/models/depth-$chip"
before="target/depth-$chip-before"
idf.py -C examples/model-sd -B "$build" -D IDF_TARGET="$chip" \
  -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=depth -D NOMI_MODEL_IO_PROFILE=ON build merge-bin
python3 tools/bench_model_sd.py depth target/depth "$chip" "$build" \
  --cores 2 --rounds 3 --timeout 43200 --capture "$before" > "$before.json"
python3 tools/profile_sd.py "$before" --cores 2 --depth-input target/depth/input.bin
```

3 回の起動で出力を毎回 `output.bin` と照合する。まず全体の中央値と `All timed file callbacks` の割合を見る。工程ごとの `Wall ms` は `File ms` を含む。`Outside ms` はその差で、演算のほかに待ち時間や転置も含む。

読み出し中に別コアで計算すると、重なった時間は `File ms` に入る。読み出し量と `File ms` が同じでも、並行化によって `Wall ms` は短くなりうる。I/O だけを高速化した場合の試算は、演算との重なりがないと仮定した値として読む。

`--depth-input` は入力の SHA-256 と出力サイズを照合し、テンソル形状から計算した積和回数を工程別に表示する。
518×518 ではクラスを含めて 1,370 トークン、全体で約 576 億 MAC。QK と PV が 30.0%、FFN の 2 行列が 33.6% を占める。
積和回数は畳み込みと行列積の論理値。パディングや補間、正規化、活性化を含めていない。`MMAC/s outside` はこの回数をファイル I/O 以外の経過時間で割った値で、待ち時間や活性化も分母に入る。
旧版ではスキップ接続の保存時間を FFN に含めたため、`skip` 工程がない記録との比較では FFN とデコーダーをまとめて表示する。

`--timeout` は各回で待つホスト側の秒数。入力ディレクトリ内の `.nomi-bench-*` を作業場所にして、各起動で一時 SD イメージを用意する。論理サイズはモデルと入力、任意のキャッシュの合計に 32 MiB を足し、2 のべき乗に切り上げた値。並行して起動する数に応じてディスクの空きを確保する。

Linux で `/proc/self/fd` が使える場合、SD イメージは匿名の一時ファイルになる。強制終了しても、最後に開いていたプロセスがファイルを閉じると領域が解放される。ほかの環境では名前付きの一時ファイルを通常終了時に削除する。強制終了後に残った作業ディレクトリを整理する前に、使用中の計測がないことを確認する。

長い計測では、各回の照合が終わるたびに進捗、推論時間、Rust ヒープのピークを標準エラーに出す。別の端末から `python3 tools/profile_sd.py --progress "$before"` を実行すると、保存済みの UART と出力を再検証して、完了数と過去の失敗回数を確認できる。保存先を複数並べてもよい。計測中の回には時間を付けず、中央値の比較と合否判定は全予定回が揃ってから行う。

中断したら同じコマンドで再開できる。`--capture` の保存先から各回の UART ログを再解析し、実際の出力ファイルをホストの期待値と照合する。一時 SD イメージは再開に使わない。

タイムアウト、再起動、ウォッチドッグ警告、出力の不一致があった回は失敗として扱う。保存できた試行は `failed-round-<回>-<コア数>c-*` に残る。`failure.json` に失敗理由と保存ファイルの SHA-256、`guest.log` に UART、`runner.log` に標準エラー、`guest.bin` に出力が入る。再開時は失敗した回と未完了の回を再実行し、検証を通った `round-*` だけを集計する。

## 変更前後のファームを交互に起動する

同じ入力で実装を比較するには、`--baseline-build` に変更前のファームを指定する。両方に同じ `sdkconfig` と `NOMI_MODEL*` の設定が必要になる。

前節のように `-D SDKCONFIG="$build/sdkconfig"` でビルドした場合、通常の再計測に必要なファイルは 3 個だけ。変更前のビルドを片付ける前に、新しいディレクトリへ保存する。

```sh
(
  set -eu
  saved="$build-before"
  mkdir "$saved"
  cp "$build/merged-binary.bin" "$build/sdkconfig" "$saved/"
  grep '^NOMI_MODEL' "$build/CMakeCache.txt" > "$saved/CMakeCache.txt"
)
```

元の `CMakeCache.txt` には `SDKCONFIG` の絶対パスが入ることがある。上の手順で計測用の設定だけを抜き出すと、移動後もファームと同じ場所の `sdkconfig` を照合できる。別の場所に `SDKCONFIG` を指定した場合は、ビルドに使ったファイルを `$build-before/sdkconfig` にコピーする。PC サンプリングを行うファームは対応する ELF も残す。

変更後のファームを `$build` にビルドしてから、各回、各コア数で変更前、変更後の順に起動する。以下では計 6 回起動し、変更後の中央値が遅くなったら比較コマンドが失敗する。

```sh
pair="target/depth-$chip-pair"
python3 tools/bench_model_sd.py depth target/depth "$chip" "$build" \
  --baseline-build "$build-before" --cores 2 --rounds 3 --timeout 43200 \
  --capture "$pair" > "$pair.json"
python3 tools/profile_sd.py "$pair" --cores 2 --depth-input target/depth/input.bin \
  --max-regression-pct 0 --csv "$pair.csv" --html "$pair.html"
```

`--capture` の下に `baseline` と `candidate` の 2 組の記録を残す。標準出力の JSON と任意の `--pc-elf` は変更後のビルドが対象。両方の記録に 2 つのファームの SHA-256 を保存し、どちらか一方でも変わったら再開を拒否する。変更前の照合が済んだところで中断した場合も、同じコマンドでその出力と UART を再検証し、変更後の起動から続行できる。

`profile_sd.py` に親ディレクトリを渡すと、記録したファームの組み合わせと新旧の割り当て、計測条件を照合し、両側の全起動を再検証する。途中は `python3 tools/profile_sd.py --progress "$pair"` で保存済みの回だけ確認できる。

短縮が何度再現したかは、同じコア数の同じ回で変更後から変更前を引いた時間差で読む。端末と HTML には短縮した組数と時間差の最小値・中央値・最大値を表示する。工程ごとの CSV の `paired_rounds` は両側にその工程がある組数、`paired_faster` は短縮した組数、`paired_min_us`、`paired_median_us`、`paired_max_us` はその時間差を表す。これらは代表回どうしの差 `delta_wall_us` と異なる場合がある。`--max-regression-pct` は従来どおり、変更前後それぞれの処理時間の中央値で判定する。

### 重みの格納形式を交互に比較する

同じファームで [Whisper の語彙表を可逆変換](../models/README.md#repack-a-whisper-vocabulary) した効果を調べるには、変換後のディレクトリと変換前の `model.bin` を指定する。以下は `chip` と `build` に測定対象とビルド先を設定した場合の例。

```sh
pair="target/whisper-$chip-layout"
python3 tools/bench_model_sd.py whisper target/whisper-en-intervals "$chip" "$build" \
  --baseline-model target/whisper-en/model.bin --cores 2 --rounds 3 --timeout 43200 \
  --capture "$pair" > "$pair.json"
python3 tools/profile_sd.py "$pair" --allow-model-change --whisper-work \
  --reject-allocation-failures --html "$pair.html"
```

`--baseline-model` は各組の最初の起動だけに使う。入力、キャッシュ、期待出力は全起動で共通。両方の記録に新旧のモデルのサイズと SHA-256 を保存し、どちらかが変われば再開を拒否する。集計では `--allow-model-change` が必要になる。同時にファームも変えたい場合は `--baseline-build` を併用できる。格納形式の違いだけに時間差を帰属できるのは、同じファームで比較した場合に限る。

## 工程別にヒープのピークを調べる

`NOMI_MODEL_IO_PROFILE=ON` でビルドすると、工程ごとに使用中の Rust ヒープの最大値を記録する。工程の開始時に残っているバッファも含め、同じ工程を何度も通る場合は一番大きい値を残す。工程間で使用期間が重なるため合計はできない。スタックやアロケータの管理領域、断片化による空きの損失は含まない。

`profile_sd.py` の工程表、CSV、HTML は時間の中央値に最も近い起動を使う。CSV の `peak_rust_heap` と `delta_peak_rust_heap` の単位は B。工程別の記録がない旧版との比較では差を空欄にする。各起動で工程別の最大値と推論全体のピークが一致することを検証し、`--max-heap-bytes` は全起動の最大値で判定する。

空き容量の合計が足りていても、連続した領域を確保できずに SD 経由でやり直す場合がある。生の記録を渡すと、端末に `allocation_failed` が出た回と工程、要求バイト数、アラインメント、PSRAM の空き総量と最大連続領域を表示する。`--progress` でも確認できる。出力が一致した再試行も検出したい場合は、`NOMI_MODEL_IO_PROFILE=ON` で計測し、`--reject-allocation-failures` を付ける。選択したコア数の変更版で UART に確保失敗が 1 件でもあれば検査に失敗する。集計 JSON 単体ではこの判定はできない。

配置を変える前に PC でもピークの位置を調べられる。上で準備した入力を使い、一時ディレクトリに出力して毎回参照と照合する。

```sh
(
  set -e
  run=$(mktemp -d target/depth-heap.XXXXXXXX)
  trap 'rm -f "$run"/{model,input,output}.bin && rmdir "$run"' EXIT
  ln -s "$PWD/target/depth/"{model,input}.bin "$run/"
  for mib in 8 32; do
    cargo run --locked --release --manifest-path models/Cargo.toml \
      -p nomi-model-runner --features depth,heap-profile -- \
      --psram-mib "$mib" --profile-io depth "$run"
    cmp "$run/output.bin" target/depth/output.bin
  done
)
```

たとえば `6d8a452` の PC 版で [518×518 の入力](benchmarks.ja.md#sd-上のモデル) を処理した結果は次の通り。どちらも出力全体が参照と一致した。

| PC で指定した容量 | 射影 | Attention | FFN | 深度ヘッド |
| --- | ---: | ---: | ---: | ---: |
| 8 MiB | **8,236,352 B** | 8,187,200 B | 8,232,832 B | 7,139,776 B |
| 32 MiB | 11,763,328 B | 9,862,528 B | **13,878,400 B** | 9,794,816 B |

8 MiB の配置では射影だけを軽くしても、FFN が同じならピークは最大 3,520 B しか下がらない。PC の容量指定はモデルの配置選択に使う。実際に確保できる連続領域やターゲット専用カーネルの作業領域は、各チップの記録で確認する。

### P4 で FFN の処理幅を変えた例

P4 の FP32 カーネルは 6 位置をまとめて処理する。32 トークンずつ渡すと毎回 2 位置が余る。518×518 の入力では、1,370 トークンを 1,374 位置にそろえ、最初の 24 位置に続いて 30 位置ずつ 45 回処理すると、端数を毎回処理する必要がなくなる。

上の P4 ビルドに `-D NOMI_MODEL_PLAN_MIB=8` を加え、ESP-EMU の PSRAM は 32 MiB のまま、モデルの配置予算を 8 MiB に指定した。2 コアで変更前後各 1 回。両方ともモデル読み出しは 98,847,436 B、一時ファイルの読み書きは 0 B、出力は 1,048,576 B すべてがホストと一致した。

| 処理幅 | FFN 12 層 | 推論全体 | FFN のピーク | 全体のピーク |
| --- | ---: | ---: | ---: | ---: |
| 32（`914652a`） | 88.728 秒 | 216.247 秒 | 8,229,472 B | 8,229,472 B |
| 24 と 30（[`14d509b`](https://github.com/Hosi121/nomi/tree/14d509b5c5bd7d52bf205d95e68fca72387a5613) の変更） | 67.010 秒 | 194.529 秒 | 8,214,112 B | 8,226,112 B |

全体で 10.04% 短縮した。FFN は 15,360 B 節約できたが、射影が新たなピークとなり、全体の削減は 3,360 B だった。標準の P4 32 MiB 設定は FFN を全位置まとめて実行するため、この処理幅の変更は適用されない。

## 目標時間との差を測る

`--max-median-us` で推論時間の中央値に上限を設ける。単位はマイクロ秒。以下は 1 枚 60 秒を仮定した例で、既定の合格条件はない。

```sh
python3 tools/profile_sd.py "$before" --cores 2 --max-median-us 60000000
```

上限を超えると、必要な短縮時間と全体の速度比を表示して終了コード 1 を返す。指定した CSV と HTML は残る。`--cores` を省くと、記録したコア数ごとに判定する。

試算表は各工程からファイル I/O を引き、全ファイルの I/O を別に集計する。所要時間の中央値が大きいものから順に、改善対象を 1 行ずつ**累積**する。各行で対象外の時間を固定し、対象に同じ倍率を仮定して各起動の合計時間と中央値を計算し直す。

| 列 | 読み方 |
| --- | --- |
| `At 2x` | 対象をすべて 2 倍速にした場合の全体時間 |
| `If free` | 対象の時間をすべてゼロにしても残る時間 |
| `Required` | 上限に達するための最小倍率を 0.001 倍単位で切り上げた値。有限の倍率で届かなければ `unreachable` |

`54464b0` の 518×518、2 コア、各 3 起動から 60 秒までの差を試算した。FFN と Attention の 2 工程、さらに射影と深度ヘッドを加えた 4 工程について、ファイル I/O とそれ以外の工程を固定している。

| 対象 | 実測中央値 | 2 工程が 2 倍速なら | 2 工程がゼロ秒なら | 60 秒に必要な 4 工程の倍率 |
| --- | ---: | ---: | ---: | ---: |
| S3 | 460.112 秒 | 307.674 秒 | 155.237 秒 | 11.605 倍 |
| P4 | 193.370 秒 | 130.633 秒 | 67.897 秒 | 3.714 倍 |

両チップとも FFN と Attention の計算時間をすべて省いても 60 秒を超える。4 工程の倍率は目標から逆算した値で、達成可能性は別に検証する必要がある。

### 積和の回数から所要時間を見積もる

[FP32 の対照実験](profile-kernels.ja.md#積和とデータ移動のコストを分ける) を同じ ESP-EMU と周波数で実行したら、ログを渡して演算量を時間に換算できる。

```sh
python3 tools/profile_sd.py "$before" --cores 2 --depth-input target/depth/input.bin \
  --fp32-rates "target/fp32-rates-$chip/rates.log"
```

518×518 の 12 層で、射影、QK と PV、FFN の行列積は計 46,387,630,080 回の積和になる。すべてを同じ速度で実行すると仮定した 2 コアの試算を示す。

| 対象 | レジスタ内の積和の速度で換算 | 384 入力チャネルの行列積の速度で換算 |
| --- | ---: | ---: |
| S3 | 290.075 秒 | 332.950 秒 |
| P4 rev3 | 116.921 秒 | 144.503 秒 |

レジスタ内の積和の速度でも、60 秒で処理できるのは S3 で約 96 億回、P4 で約 238 億回。現在の積和回数をそれぞれ約 79%、49% 減らす計算になる。さらに埋め込み、Softmax、GELU、デコーダー、SD 入出力の時間も必要になる。これは現在の丸め順と密な行列積を前提にした試算で、他のアルゴリズムや実機の性能上限は分からない。

ツールはチップ名、3 回分の両コア設定の計測行、一定の設定周波数、検査の完了を確認する。ログだけでは別の SD ビルドとのクロックやエミュレータの一致までは検証できない。試算は `--max-median-us` の合否には使わない。

## 時間のかかる処理を関数まで追う

工程を絞ったら、同じ計測先とビルドに `--pc-elf` を指定して、実行位置（PC）を記録する。完了済みの時間計測を再検証したあと、各コア数で 1 回だけ追加起動する。時間の中央値は元の起動だけから計算する。

```sh
python3 tools/bench_model_sd.py depth target/depth "$chip" "$build" \
  --cores 2 --rounds 3 --timeout 43200 --capture "$before" \
  --pc-elf "$build/nomi_model_sd.elf" --pc-period 97 > /dev/null
python3 tools/profile_sd.py "$before" --cores 2 --pc-top 12
```

ESP-EMU が実行中のアプリと ELF の一致を確認でき、出力・読み書きしたバイト数・並列ジョブ数が元の起動と一致した場合に結果を保存する。中断しても同じコマンドで再開できる。ファーム、入力、サンプリング間隔を変える場合は別の計測先を使う。

- `Samples` は ESP-EMU が残した PC ごとの標本数を関数別に足した値。起動処理やアイドル待ちも含む。記録に残らなかった PC があるため、標本数の比率を所要時間の比率には換算できない。
- `Peak PC` はその関数で最も標本が多かった命令のアドレス。`pc-2c/pc.csv` にシンボル名、アドレス、関数と命令の標本数がある。対応する ELF を逆アセンブルすると、どのループを調べるか絞り込める。
- `--pc-top` は UART、出力本体、ヒストグラム、CSV の整合性を再確認する。既定の記録間隔は 97 トレースティック。Linux ではトレースをパイプで受け取り、タスク切り替え履歴をディスクに残さない。

## 先頭ヘッドで配置を選ぶ

上の Depth 入力を使って、エンコーダー第 1 層の先頭ヘッドを比較する。
ホストが通常の Attention で作る参照出力は 64 チャネル × 1,370 トークンの FP32。
深度画像の `output.bin` を上書きしないように専用ディレクトリを使う。

```sh
chip=esp32p4
request="$PWD/target/attention"
mkdir -p "$request"
ln -s "$PWD/target/depth/"{model,input}.bin "$request/"
cargo run --locked --release --manifest-path models/Cargo.toml \
  -p nomi-model-runner --features attention -- attention "$request"
build="$PWD/target/models/attention-$chip"
capture="target/attention-$chip-grid"
idf.py -C examples/model-sd -B "$build" -D IDF_TARGET="$chip" \
  -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=attention \
  -D NOMI_MODEL_IO_PROFILE=ON build merge-bin
python3 tools/bench_model_sd.py attention "$request" "$chip" "$build" \
  --cores 2 --rounds 3 --timeout 43200 --capture "$capture" > "$capture.json"
python3 tools/profile_sd.py "$capture" --cores 2 \
  --attention-plans "$capture-plans.json" --max-attention-scratch-bytes 300000
```

各起動で画像から Q・K・V を一度だけ計算する。`query` はクエリごとにスコアを並べ、正規化した確率を転置する。`key` は最初からキーごとに並べ、同じ領域で正規化して V との積を取る。S3 で 16・32・48・64、P4 で 24・48・72・96 クエリを試す。
ファームが 8 通りの出力をバイト単位で照合し、全起動の出力をホスト参照と照合する。不一致や計測漏れがあれば選択を中止する。

候補の時間は QK・正規化・PV・書き戻しを合わせた各工程の中央値。`qkv`、タイルの確保と入力の復元を行う `setup`、照合する `check` は別計上する。全体の `elapsed_us` は 8 通りを合計した検証時間になる。
上限はヘッド固有の作業領域だけに適用する。Q・K・V や検証用出力は別に必要。上限を省くと全候補から選び、同じ時間なら作業領域が小さい方を優先する。
JSON に全起動の測定値、採用候補、入力とファームのハッシュを残す。保存先には新しい名前を指定する。
ベストの時間から少しの差で RAM を節約できる候補も表示する。`frontier` はメモリ上限に収まる候補を時間順に並べ、それまでの候補よりも作業領域の小さいものだけを残したリスト。
`--attention-within-pct 0.2` を加えると、上限に収まる最速の中央値から 0.2% 以内で作業領域が最小のものを選ぶ。省略時は 0%。変えるのは時間の許容幅だけで、全候補に同じ出力一致検査を適用する。
通常の `depth` ビルドには探索用のカーネルを含めない。選択結果を全層に当てはめる前に、実際のメモリ配置と全体時間を確認する。

### 1,370 トークンでの選択例

[`bd2e8c2`](https://github.com/Hosi121/nomi/tree/bd2e8c27963d6f950e95f5f1268f8617f96dd64c) の探索用ファームを ESP-EMU 1.5.0 で各 3 回起動した。S3 は 160 MHz・8 MiB、P4 rev3 は 400 MHz・32 MiB で、両方とも 2 コア。各起動で 8 候補すべての出力 350,720 B がホストと一致した。以下は同じ起動内での先頭ヘッドの比較で、単位はゲスト時間の中央値と専用作業領域のバイト数。

| 対象 | クエリ数 | `query` 時間 | `key` 時間 | `query` 作業領域 | `key` 作業領域 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S3 | 16 | 2,133.589 ms | 2,074.884 ms | 183,936 B | 92,160 B |
| S3 | 32 | 2,126.804 ms | 2,071.604 ms | 367,872 B | 184,320 B |
| P4 | 24 | 916.997 ms | 862.100 ms | 275,712 B | 138,144 B |
| P4 | 48 | 915.880 ms | 867.255 ms | 551,424 B | 276,288 B |

S3 の最速は `key32`。通常のビルドは 3.280 ms（0.158%）の差で 92,160 B を節約する `key16` を使う。P4 は `key24` が最速で、作業領域も最小になった。いずれも K 全体を別の行列に転置せず、QK の積を直接 PV の入力順に書き込む。S3 は 2 クエリ × 4 キー、P4 は 4 クエリ × 6 キーを一度に処理する。

## Depth のゼロと丸めを数える

全 12 層の各ヘッドで QK、Softmax、PV をホスト上で順に計算し直す。PV の各加算で、加算前後の FP32 ビット列が同じ回数を数える。各ヘッドの全出力と、最後の深度画像の全バイトが一致したときだけ、標準出力に 72 行と見出しの CSV を書く。集計は標準エラーに出る。元の 3 ファイルは読み取り専用で、中間行列のファイルは作らない。

```sh
cargo run --locked --release --manifest-path models/Cargo.toml \
  -p nomi-depth --features replay --example record_depth -- target/depth --sparsity \
  > target/depth-sparsity.csv
```

518×518 の学習済みモデルと上の 512×512 入力 1 枚で、Softmax 後にゼロだった確率は 135,136,800 個中 0 個、GELU 後のゼロは 25,251,840 個中 44,938 個（0.178%）だった。PV の 8,648,755,200 回の積和について、同じキーで全要素が変わらなかった組だけを数えると次のようになった。端の不完全な組とパディングは数えない。

| CSV の列 | 判定する範囲 | 該当する積和の回数 | PV に占める割合 |
| --- | --- | ---: | ---: |
| `unchanged` | 1 チャネル × 1 クエリ | 807,816,409 | 9.340% |
| `unchanged_1x8` | 1 チャネル × 8 クエリ | 368,177,368 | 4.257% |
| `unchanged_4x6` | 4 チャネル × 6 クエリ | 334,847,928 | 3.872% |

各行は同じ加算を別の単位で集計している。1×8 と 4×6 で該当する回数は、エンコーダーの主要な行列積全体の約 0.79% と 0.72%。加算後に初めて判明するため、そのまま計算を省く条件には使えない。事前に安全性を判定する費用もかかるので、この入力ではゼロ判定を実行経路に加えなかった。

## Depth の中間値で比較する

`depth-replay` は、同じ起動内で各入力を参照実装と候補実装の両方に渡す。GELU は全 12 層から先頭の 32 トークン × 1,536 チャネルを使う。最終段の 3×3 畳み込みと ReLU は 0、112、296、512 行目から各 8 行を使う。先頭は 0 行目で、最後の区間は 6 行になる。畳み込みの入力には前後の必要な行も含める。

上の `target/depth` を使う。`record_depth` は 8 MiB 設定で 518×518 の推論をホストで実行し、元の深度画像と全バイトが一致したら新しいディレクトリに比較用のデータを作る。既存のディレクトリは上書きしない。S3 と P4 で同じデータを使える。

```sh
request="$PWD/target/depth-replay"
cargo run --locked --release --manifest-path models/Cargo.toml \
  -p nomi-depth --features replay --example record_depth -- target/depth "$request"

chip=esp32p4
build="$PWD/target/models/depth-replay-$chip"
capture="target/depth-replay-$chip"
idf.py -C examples/model-sd -B "$build" -D IDF_TARGET="$chip" \
  -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=depth-replay \
  -D NOMI_MODEL_IO_PROFILE=ON build merge-bin
python3 tools/bench_model_sd.py depth-replay "$request" "$chip" "$build" \
  --cores 2 --rounds 3 --timeout 10800 --capture "$capture" > "$capture.json"
python3 tools/profile_sd.py "$capture" --cores 2 --max-regression-pct 0
```

ゲストは 16 回とも FP32 のバイト列を比較する。さらにホストが起動ごとに全 4,348,416 バイトを照合する。各工程の実行回数と読み書きの有無を検査し、参照と候補それぞれの工程別中央値を比較する。上のコマンドは片方でも遅くなると失敗する。判定には保存したログと出力を含むディレクトリが必要。別途 `--baseline` を指定した場合は、通常どおり起動ごとの合計時間の中央値をビルド間で比較する。

| 対象 | GELU（libm → 専用実装） | 3×3 と ReLU（全積和 → 負値を事前判定） |
| --- | ---: | ---: |
| S3 | 301.501 → 218.058 ms（−27.7%） | 1,125.449 → 559.116 ms（−50.3%） |
| P4 rev3 | 91.266 → 48.884 ms（−46.4%） | 419.871 → 275.678 ms（−34.3%） |

`38823e3`、ESP-EMU 1.5.0、2 コア、各 3 回。各列は全サンプルの処理時間で、読み書きと照合を除く。畳み込みでは、丸め誤差を含めて負と証明できる範囲だけ ReLU の出力をゼロにし、それ以外は元の順で FP32 の積和を行う。P4 の通常の推論では 28 行ずつ処理するため、この 8 行の比較から画像全体の時間は求められない。全体の短縮は `depth` を使って確かめる。

## ビルドの変更を比較する

ソースを変更したら、同じシェルで同じオプションのまま再ビルドし、別のディレクトリに記録する。例では全体の中央値が 2% を超えて遅くなったときに検査が失敗する。

```sh
after="target/depth-$chip-after"
idf.py -C examples/model-sd -B "$build" build merge-bin
python3 tools/bench_model_sd.py depth target/depth "$chip" "$build" \
  --cores 2 --rounds 3 --timeout 43200 --capture "$after" > "$after.json"
python3 tools/profile_sd.py "$after" --baseline "$before" --cores 2 \
  --max-regression-pct 2 --max-model-read-bytes "$(wc -c < target/depth/model.bin)" \
  --csv "$after.csv" --files-csv "$after-files.csv" --html "$after.html"
```

- HTML はオフラインで開ける。工程を押して I/O 以外、工程内の I/O、工程全体、全工程のファイル I/O のいずれかを選ぶと、仮定した倍率での全体の短縮見込みを試算できる。たとえば FFN の計算を速くした場合と、SD の転送を速くした場合の効果を比べられる。起動ごとの実測値、読み書きしたバイト数、ファイルの SHA-256 も表示する。
- `Δwall` は工程全体、`Δfile` はファイルの読み書き、`Δoutside` は残り時間の増減を示す。正の値は時間の増加。表の単位は ms、CSV は µs。片方だけにある工程の差分は空欄になる。CSV と HTML の出力先には新しいファイル名を指定する。
- `--files-csv` は代表回どうしでファイル ID をそろえ、バイト数、書き込み終端、時間、呼び出し回数、シーク回数とその差を出力する。ID は 0 がモデル、1 が入力、2 が出力、3〜7 が一時ファイル、8 が保存済み特徴量。片方にないファイルや古いログで計測していない項目の差は空欄になる。
- `--max-model-read-bytes` は指定したコア数の変更版の全起動で `model.bin` の読み出し総量を検査する。上の例ではモデルと同じバイト数まで許す。重複した読み出しも毎回数える。オフセットの網羅性や SD カードの物理転送量は判定できない。
- 速度の判定には起動ごとの経過時間の中央値を使う。工程の内訳は、変更前後それぞれで中央値に最も近い 1 回を選ぶ。`--max-heap-bytes` は比較対象のコア数で計測した変更版の全回を検査する。対象は Rust の生存中の割り当てで、RTOS スタックは含まない。
- 入力、キャッシュ、ホスト出力、チップ、エミュレータ、SDK 設定、モデルのビルドオプションを揃える。モデルの格納形式を変えた比較だけは `--allow-model-change` でアーカイブの違いを明示する。JSON 単体を指定した場合は集計値を検査できる。ログと出力まで再検証するには記録ディレクトリを指定する。

`--csv` の `read_bytes` と `write_bytes` は代表起動の各工程でファイル API が読み書きした量を示す。`model_bytes` と `model_us` は、そのうちファイル 0（モデル）を読み出した量と時間。各起動について工程の合計とファイル別の合計を照合する。これらのカウンターがない旧版の記録では該当の列と差分を空欄にする。

モデルの連続読み出しを使う場合、`--files-csv` と HTML の「ファイル別の読み書き」で、ファイル 0 のうち連続読み出しが占める量と時間を確認できる。`stream_buffer` は DMA 用の内部 RAM のバイト数で、Rust ヒープに含まれない。専用バッファやファイルを用意できず通常の読み出しに戻った場合は 0 になる。

S3 の 2 コア版で Whisper の計算と SD の先読みを並行させた場合、同じ表でモデルと作業ファイルを別々に確認できる。読み出し量が同じまま遅くなったら、まず `staged_max_us` と `staged_us` を比較する。

| 列 | 計測するもの |
| --- | --- |
| `staged_calls`、`staged_bytes` | 先頭部分に内部バッファの使用を指定して成功した呼び出しの回数と総バイト数 |
| `staged_prefix` | 各回の要求サイズまでに制限した先頭部分の合計 B。セクター境界の調整や直接読み出しへの切り替えがあるので、実際の DMA 転送量はここからは分からない |
| `staged_us`、`staged_max_us` | 直接読み出す残りの部分も含む呼び出しの合計時間と最長時間（µs）。ほかのコアで同時に計算していた時間も含む |

これらの呼び出しと連続読み出し（`stream_*`）はそれぞれファイル別の合計に含まれ、両者の間に重複はない。`--max-staged-model-read-us 10000` を付けると、選んだコア数の変更版について、1 回でもモデルの先読みが 10 ms を超えた場合に失敗する。10 ms は指定例。先読みの記録がない起動も検出するため、旧版や P4 の記録にはこのオプションを付けない。

`stream_us / stream_calls` の平均と `stream_max_us` の最長時間を比べる。1 回は Rust 側が依頼したタイル単位で、複数の SD 転送を含み得る。最長時間の長い試行では、平均転送速度に加えて工程全体の増減も確認する。プロファイラは `stream_bytes`、呼び出し回数、合計・最長時間がファイル 0 の記録と整合するかを全起動で検査する。

## Whisper の音声長と実時間係数を読む

`profile_sd.py` は `whisper` の記録で、入力音声の長さと実時間係数（RTF）を端末と HTML に表示する。音声長は `input.bin` のバイト数を 32,000 で割った秒数。16 kHz、モノラル、符号付き 16 ビットの波形を想定する。JSUT の例は 66,538 B なので 2.0793125 秒になる。

`nomi-whisper/classifier-bench` で語彙探索だけを測る場合、入力は `NWHQRY01` 形式の特徴ベクトルになる。プロファイラはビルド設定、入出力サイズ、各回の入力読み出し量からこの経路を識別し、RTF の代わりにクエリ数と初期化を含む 1 件あたりの時間を表示する。同じビルドでも通常の PCM 入力では RTF を表示する。

RTF は処理時間の中央値をゼロ埋め前の音声長で割った値。1 なら音声と同じ時間、2 なら音声の 2 倍の時間がかかる。エンコーダーの処理窓は 30 秒で固定されるため、短い発話の RTF から長い発話の時間は予測できない。`--progress` は保存済みの各起動についてその回の RTF を表示する。

`--whisper-work` を付けると、音声長にかかわらず実行する行列積と、予測回数に応じて増える処理を分けて確認できる。`--capture` で保存したディレクトリを指定する。変更前後を交互に測った場合は両方を含む親ディレクトリを渡す。

```bash
python3 tools/profile_sd.py target/whisper-pair --cores 2 --whisper-work \
  --html target/whisper-work.html
```

HTML の棒グラフでは、同じ起動の時間を音声処理、デコーダー、語彙探索、その他に分ける。音声処理には前処理、エンコーダー、音声 K/V の射影を含める。下の表で予測 1 回あたりの処理時間とファイル転送量を比較できる。古い記録で転送量が不明な欄は「—」で示す。認識文やトークン列は HTML に保存しない。

反復があると、デコーダーは確定済みのトークン列から続きを先読みする。直前の予測が候補と一致したときだけ、その候補を入力にした結果を使う。最初に外れた位置では通常の予測を出力し、残りを破棄する。例えば 62 回の予測に対してデコーダーを 37 回実行した場合、一致した先読みは 25 個。初回の固定プロンプトは 1 回の実行に数える。

先読みの幅には、入力が確定している最初の 1 件も含む。上から順に、224 回の予測上限に収まる最初の条件を使う。

| 確定済みの末尾 | 1 回の入力数 | 計測区間 |
| --- | ---: | --- |
| 直近の 12 件が 1〜4 件周期で反復 | 24 | `decoder_repeat_wide` |
| 直近の 7 件と同じ並びが過去にあり、続きも必要数だけ確定済み | S3 は 16、P4 は 12 | `decoder_repeat_wide` |
| 直近の 4 件と同じ並びが過去にあり、続きも必要数だけ確定済み | 2〜4 | `decoder_repeat` |
| 上記以外 | 1 | `decoder` |

`--whisper-work` は出力 ID を順にたどり、各起動で上の実行回数を照合する。`decoder` は準備 1 回も含む。`vocabulary_group` は複数の予測で語彙表を共有した回数。最大 8 件ずつ探索し、そこまでの予測が一致した場合だけ次の探索に進む。作業領域が足りなければ 4 件ずつ、または個別に探索する。1 予測あたりの時間と転送量には、破棄した候補の処理も含める。

Whisper tiny と tiny.en では、エンコーダーの射影、Attention、MLP と、デコーダー用の音声 K/V 射影を密行列で実行すると **19,298,304,000 MAC** になる。表の MMAC/s は省略した積和も含めて各工程の計算量を換算し、その工程のゲスト時間で割った値。時間には活性化関数や読み書きも含む。同じチップで測った [FP32 の対照実験](profile-kernels.ja.md#積和とデータ移動のコストを分ける) のログを `--fp32-rates` に渡すと、同じ積和数を対照実験の速度で実行した場合の秒数も表示する。

`guest.bin` の予測数と、各起動の `vocabulary` の実行回数が一致することを検査する。`decoder` には準備のための 1 回が加わる。終端を予測した場合はその 1 回も数える。予測あたりのデコーダー時間には最初のプロンプトの処理も含むため、2 トークン目以降だけの速度を表す値とは異なる。

工程ごとの転送量を記録したファームウェアでは、予測あたりのモデル読み出しと、それ以外の読み出しも別々に表示する。S3 の `decoder` で `Other read B` が大きければ、音声の K/V や長い自己注意の履歴が一時ファイルから読み戻されている。各列は工程内の平均で、計算と重なり得る。PSRAM だけに置いた配列へのアクセスはファイル転送に含めない。

### Whisper のデコーダーを同じ音声特徴量で比較する

語彙検索やデコーダーの変更を試すときは、ホストで 30 秒窓を一度処理し、最後の正規化を終えた特徴量を保存できる。[通常の入力と参照出力](../models/README.md#whisper-tiny-and-tinyen) を用意してから、次をリポジトリのルートで実行する。保存先は試行ごとに独立させ、重みは元のファイルを共有する。

```bash
set -e
clip="$PWD/target/whisper-ja"
work=$(mktemp -d "$PWD/target/whisper-replay.XXXXXX")
mkdir "$work/encode" "$work/decode"
ln -s "$clip/model.bin" "$work/encode/model.bin"
ln -s "$clip/input.bin" "$work/encode/input.bin"
ln -s "$clip/model.bin" "$work/decode/model.bin"
cargo run --locked --release --manifest-path models/runner/Cargo.toml \
  --features whisper-replay -- whisper-encode "$work/encode"
ln -s "$work/encode/output.bin" "$work/decode/input.bin"
cargo run --locked --release --manifest-path models/runner/Cargo.toml \
  --features whisper-replay -- whisper-replay "$work/decode"
cmp "$clip/reference.bin" "$work/decode/output.bin"

chip=esp32s3
build="$work/build-$chip"
capture="$work/run-$chip"
idf.py -C examples/model-sd -B "$build" -D IDF_TARGET="$chip" \
  -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=whisper-replay \
  -D NOMI_MODEL_IO_PROFILE=ON build merge-bin
python3 tools/bench_model_sd.py whisper-replay "$work/decode" "$chip" "$build" \
  --cores 2 --rounds 1 --timeout 43200 --capture "$capture" > "$capture.json"
python3 tools/profile_sd.py "$capture" --cores 2 --whisper-work --reject-allocation-failures
```

`whisper-encode` の出力は `NWHAUD01` の 8 バイトと、384 チャンネル × 1,500 位置のリトルエンディアン FP32。合計は 2,304,008 B。特徴量にモデルの識別子は含まれないため、保存と再生には同じ `model.bin` を使い、通常の推論の参照出力と照合する。

再生時間には `load_audio`、音声 K/V の射影、プロンプト、予測、出力が含まれる。特徴量の読み出しは再生固有のコストで、フロントエンドとエンコーダーは計測外。実時間係数は表示しない。同じ保存データで候補を絞った後、音声からの所要時間は `whisper` で再計測する。

### Whisper の FFN をビット単位で照合する

[日本語または英語の入力と期待出力](../models/README.md#whisper-tiny-and-tinyen) を用意する。次の例では、日本語の 30 秒窓を ESP32-S3 向けに検査する。P4 では `chip=esp32p4` に変更する。ビルド時に `whisper-verify` を指定し、起動するモデル名は `whisper` のままにする。

```bash
chip=esp32s3
build="$PWD/target/whisper-verify-$chip"
capture="$PWD/target/whisper-verify-$chip-run"
idf.py -C examples/model-sd -B "$build" -D IDF_TARGET="$chip" \
  -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=whisper-verify \
  -D NOMI_MODEL_IO_PROFILE=ON build merge-bin
python3 tools/bench_model_sd.py whisper target/whisper-ja "$chip" "$build" \
  --cores 2 --rounds 1 --timeout 43200 --capture "$capture" > "$capture.json"
python3 tools/profile_sd.py "$capture" --cores 2 --require-whisper-kv-check --reject-allocation-failures
```

エンコーダーの FFN は、直前のタイルでゼロが多ければ整数の上界で GELU の結果を判定する。誤差を含めた上界から負のゼロを保証できる場合だけ、8 位置の積和を省く。後段はタイル全体がゼロのチャネルをまとめて除外し、残る積和の順序を保つ。

検査用ビルドは各タイルで同じ入力から密行列の結果も計算し、4 層分の GELU 出力 **9,216,000 個** と残差加算後の出力 **2,304,000 個** を FP32 のビット単位で照合する。不一致があれば推論が失敗する。照合回数が不足したログや通常ビルドと検査用ビルドを混ぜた比較は `profile_sd.py` が拒否する。

音声 K/V は、デコーダーの最初の 3 層で保存したキーと値を、SD または PSRAM から読み直す。各層 6 ヘッド、K と V の計 **36 面、3,456,000 個** を保存前の FP32 とビット単位で比較する。SD 側では 1 面ずつ可逆圧縮を試み、例外の多い面は元の配列で保存する。PSRAM 側は元の配列を直接参照できる。最終層は一時ファイルを使わないため、この検査に含めない。

`--require-whisper-kv-check` は `--whisper-work` を有効にし、全起動で `kv_verify` が 36 回あるか、SD から読み直した量が保存量と一致するかも検査する。以前の FFN 検査だけを収録したログは `--whisper-work` で読める。

`Up and GELU` と `Down and add` は同じ起動内の各処理時間を比較する。全体の時間とヒープには再計算と照合のコストが入るため、速度や必要メモリの公表値は通常ビルドの `whisper` で別に測る。

## 一時ファイルを RAM に置く候補を調べる

一時ファイルの書き込み総量から必要な RAM は決められない。同じ領域を何度も上書きする場合や、離れた位置に書き込む場合がある。
新しいファームで `NOMI_MODEL_IO_PROFILE=ON` を指定すると、各ファイルに書いた最後のバイトの次の位置を `written_extent` として記録する。

次は [Whisper の日本語入力](../models/README.md#whisper-tiny-and-tinyen) を使う例。P4 のモデル配置に使える容量を 8 MiB に固定し、一時ファイルを SD に置いて測る。その記録から、あと 10 MiB 使えた場合の候補を調べる。

```sh
chip=esp32p4
build="$PWD/target/models/whisper-$chip"
capture="target/whisper-$chip-scratch"
idf.py -C examples/model-sd -B "$build" -D IDF_TARGET="$chip" \
  -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=whisper \
  -D NOMI_MODEL_PLAN_MIB=8 -D NOMI_MODEL_IO_PROFILE=ON build merge-bin
python3 tools/bench_model_sd.py whisper target/whisper-ja "$chip" "$build" \
  --cores 2 --rounds 3 --timeout 43200 --capture "$capture" > "$capture.json"
python3 tools/profile_sd.py "$capture" --cores 2 --scratch-bytes 10485760 --html "$capture.html"
```

対象は作業用の `TMP3`～`TMP7`。コア数ごとに全起動で観測したファイル別の最大容量を取り、指定バイト数に収まる組み合わせのうち、代表回で読み書きに最も多くの時間を使ったものを表示する。
HTML では追加容量を変えられる。以前のログに書き込み終端がない場合は容量の試算を省く。

対象の I/O 時間は、その部分を丸ごと省けたときの短縮幅の上限。RAM 内のコピーにも時間がかかる。入力が変われば必要な容量も変わるので、実装ではモデルが要求し得る最大サイズを使う。
Whisper では `NOMI_MODEL_PLAN_MIB=0` で検出した PSRAM 容量に合わせて配置する。予算を変更した試行は別の記録先に保存し、出力、Rust ヒープのピークと全体時間を再確認する。

一時ファイルへの退避を禁止して検証する場合は `python3 tools/profile_sd.py "$capture" --cores 2 --max-scratch-io-bytes 0` を使う。
指定したコア数の全起動で `TMP3`～`TMP7` の読み書きバイト数を合計し、上限超過または計測漏れで失敗する。同じ場所への再書き込みも毎回数える。モデル、入力、出力、保存済み特徴量の `cache.bin` は含めない。

## FastSAM と EfficientSAM 用のファームを用意する

次の例では `sam` と `promptsam` を同じファームに含める。P4 では `chip=esp32p4` に変更する。

```sh
chip=esp32s3
sam_build="$PWD/target/models/sam-$chip"
idf.py -C examples/model-sd -B "$sam_build" -D IDF_TARGET="$chip" \
  -D SDKCONFIG="$sam_build/sdkconfig" -D NOMI_MODELS=sam,promptsam \
  -D NOMI_MODEL_IO_PROFILE=ON build merge-bin
```

### 画像の保存にかかる時間と再利用の効果

どちらかのモデルを選び、同じ画像と指示で 3 種類の入力を準備する。

| モデル | RGB から直接応答 | 指示なしで保存 | 保存データで応答 |
| --- | --- | --- | --- |
| [FastSAM-s](../models/README.md#fastsam-s) | `target/sam-run`、640×640、2 点 | `encode/` | `replay/` の `cache.bin` にマスクを保存 |
| [EfficientSAM-Ti](../models/README.md#efficientsam-ti-and-s) | `target/promptsam-run`、160×90、3 件の指示 | `encode/` | `batch/` の `input.bin` に 256×256 のエンコーダから得た埋め込みと 3 件の指示を格納 |

保存と再利用のディレクトリは RGB 入力のディレクトリ直下に置く。まず再利用時の時間だけを測る。以下の `model` は EfficientSAM なら `promptsam`、FastSAM なら `sam` にする。

```sh
model=promptsam
d="target/$model-run"
saved=batch
if [ "$model" = sam ]; then saved=replay; fi
prefix="target/$model-$chip"
python3 tools/bench_model_sd.py "$model" "$d/$saved" "$chip" "$sam_build" \
  --cores 2 --rounds 3 --timeout 43200 --capture "$prefix-$saved" > "$prefix-$saved.json"
python3 tools/profile_sd.py "$prefix-$saved" --cores 2
```

初回の保存コストも含めるには、同じファームで直接応答と保存を追加計測し、3 件の記録ディレクトリを使って比較する。

```sh
for name in direct encode; do
  dir="$d/$name"
  if [ "$name" = direct ]; then dir="$d"; fi
  python3 tools/bench_model_sd.py "$model" "$dir" "$chip" "$sam_build" \
    --cores 2 --rounds 3 --timeout 43200 --capture "$prefix-$name" > "$prefix-$name.json"
done
python3 tools/profile_sd.py "$prefix-$saved" --cores 2 \
  --image-reuse "$prefix-direct" "$prefix-encode" "$d/input.bin" --html "$prefix-reuse.html"
```

RGB 入力と保存時の実出力から、保存用と再利用用のリクエストを復元して照合する。
FastSAM では保存したデータと `cache.bin` の完全一致、再利用時のモデル読み込み
0 バイト、キャッシュ読み込み量も全起動で検査する。EfficientSAM では
`ESAMRGB1`、`ESAMENC1`、一括処理の `ESAMDEC1` の組み合わせに対応する。
どちらも同じモデル、チップ、ファーム、SDK 設定、エミュレータ、指示の順序、
最終出力を要求する。`--max-heap-bytes` を指定すると 3 条件すべてに適用する。

保存時間と保存後の応答時間は別々の実測値。画面では各中央値から、保存 1 回と
再利用を合わせた合計時間が毎回の直接処理を下回る最初の回数を試算する。
1 回は指定した全指示を処理するリクエスト 1 件を指す。別の画像や点の組み合わせでは
保存量や応答時間が変わる。

### 同じ画像に続けて指示したときの応答時間

[EfficientSAM の逐次処理例](../models/README.md#answer-one-query-at-a-time) で、同じ画像と指示から
保持上限が 0 B と 4 MiB の逐次入力を作る。両方とも同じ `promptsam` 用の
I/O 計測付きファームを使う。

```sh
d=target/promptsam-run
prefix="target/responses-$chip"
for bytes in 0 4194304; do
  python3 tools/bench_model_sd.py promptsam "$d/clicks-$bytes" "$chip" "$sam_build" \
    --cores 2 --rounds 3 --timeout 43200 --capture "$prefix-$bytes" > "$prefix-$bytes.json"
done
python3 tools/profile_sd.py "$prefix-4194304" --baseline "$prefix-0" \
  --prompt-inputs "$d/clicks-0/input.bin" "$d/clicks-4194304/input.bin" \
  --html "$prefix.html"
```

`--prompt-inputs` には比較元、変更後の順に計測時の入力ファイルを渡す。
ファームとモデルの一致、各入力のハッシュ、`ESAMSEQ1` の保持上限 4 バイト以外の
完全一致、指示数と応答回数を検査する。指示は 2 件以上必要。
初回と、起動ごとの 2 件目以降の平均について、それぞれ起動間の中央値を示す。
応答時間には指示の読み取りからマスクの書き込みまでが入る。画像特徴の読み出しや
保持領域の確保は全体時間にだけ含める。まとめて処理する入力では従来どおり
デコーダーの各工程を計測する。

## SmolVLM の直接入力と保存済み特徴量を測る

[512×512 の同じ写真と質問](../models/README.md#compare-direct-and-cached-captions) で 3 通りのリクエストを作る。`rgb` は画像からの回答、`encode` は特徴量の保存、`cached` は保存済み特徴量からの回答。ホストで `rgb/output.bin` と `cached/output.bin` の一致を確認しておく。`cached/cache.bin` は `encode/output.bin` を参照する。

次の例は同じファームと重みを使い、各リクエストを 1 回ずつ計測する。P4 では `chip=esp32p4` に変更する。

```sh
chip=esp32s3
d=target/smolvlm-512
build="$PWD/target/models/smolvlm-$chip"
idf.py -C examples/model-sd -B "$build" -D IDF_TARGET="$chip" \
  -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=vilt,whisper,smolvlm \
  -D NOMI_MODEL_IO_PROFILE=ON build merge-bin
for mode in rgb encode cached; do
  capture="target/smolvlm-$chip-$mode"
  python3 tools/bench_model_sd.py smolvlm "$d/$mode" "$chip" "$build" \
    --cores 2 --rounds 1 --timeout 43200 --capture "$capture" > "$capture.json"
  python3 tools/profile_sd.py "$capture" --cores 2
done
```

同じ写真で特徴量を初めて作る場合は `encode` と `cached` の時間を足す。保存後の質問は `cached` の時間だけを使う。入力形式が異なるため、各記録を個別に読む。`--image-reuse` が対応するのは FastSAM と EfficientSAM の一括処理。

[ESP-EMU の計測手順に戻る](verify-profile.ja.md)
