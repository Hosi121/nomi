# SD 上のモデルを工程別に比較する

[工程別の内訳](#depth-anything-の実行を記録する) で重みの読み込みと計算のどちらに時間がかかるかを絞る。
同じ画像に複数の指示を出す場合は、[画像を保存するコスト](#画像の保存にかかる時間と再利用の効果) と [指示ごとの応答時間](#同じ画像に続けて指示したときの応答時間) を分けて測る。
ここで測るのは ESP-EMU 内のゲスト時間。実機の SD カードの転送速度は別途測定する。

SD から重みを読みながら言語モデルで生成する場合は、[生成の計測と全ロジットの照合](llm-profile.ja.md)を使う。最初のトークンまでの時間、次のトークンからの生成時間、照合を除いた推論合計を比較できる。

## Depth Anything の実行を記録する

[モデルの準備](../models/README.md#depth-anything-v2-small) を済ませ、`target/depth` に `model.bin`、`input.bin` とホストで検証した `output.bin` を揃える。
[専用ファーム](../examples/model-sd/README.md#build-and-run) のビルド環境を有効にし、リポジトリ直下で I/O 計測付きの P4 版を作る。

```sh
build="$PWD/target/models/profile-esp32p4"
idf.py -C examples/model-sd -B "$build" -D IDF_TARGET=esp32p4 \
  -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=depth -D NOMI_MODEL_IO_PROFILE=ON build merge-bin
python3 tools/bench_model_sd.py depth target/depth esp32p4 "$build" \
  --cores 2 --rounds 3 --timeout 43200 --capture target/depth-before > target/depth-before.json
python3 tools/profile_sd.py target/depth-before
```

`--timeout` は各回で待つホスト側の秒数。入力ディレクトリ内の `.nomi-bench-*` を作業場所にして、各起動で一時 SD イメージを用意する。論理サイズはモデルと入力、任意のキャッシュの合計に 32 MiB を足し、2 のべき乗に切り上げた値。並行して起動する数に応じてディスクの空きを確保する。

Linux で `/proc/self/fd` が使える場合、SD イメージは匿名の一時ファイルになる。強制終了しても、最後に開いていたプロセスがファイルを閉じると領域が解放される。ほかの環境では名前付きの一時ファイルを通常終了時に削除する。強制終了後に残った作業ディレクトリを整理する前に、使用中の計測がないことを確認する。

中断したら同じコマンドで再開できる。`--capture` の保存先から各回の UART ログを再解析し、実際の出力ファイルをホストの期待値と照合する。一時 SD イメージは再開に使わない。

タイムアウト、ウォッチドッグ警告、出力の不一致などで失敗した回は、試行ごとに `failed-round-<回>-<コア数>c-*` に残る。`failure.json` に失敗理由と保存ファイルの SHA-256 がある。UART は `guest.log`、実行コマンドの標準エラーは `runner.log`、出力は `guest.bin` で、取得できたものだけを保存する。再開時は失敗した回を再実行し、検証に通った `round-*` だけを集計する。ホストの電源断などで保存処理自体が止まった場合も、未完了の回は再利用しない。

## ビルドの変更を比較する

ソースを変更したら、同じオプションで再ビルドして別のディレクトリに記録する。

```sh
idf.py -C examples/model-sd -B "$build" build merge-bin
python3 tools/bench_model_sd.py depth target/depth esp32p4 "$build" \
  --cores 2 --rounds 3 --timeout 43200 --capture target/depth-after > target/depth-after.json
python3 tools/profile_sd.py target/depth-after --baseline target/depth-before \
  --cores 2 --max-regression-pct 2 --csv target/depth-change.csv \
  --html target/depth-change.html
```

- HTML はオフラインで開ける。工程を押して I/O 以外、工程内の I/O、工程全体、全工程のファイル I/O のいずれかを選ぶと、仮定した倍率での全体の短縮見込みを試算できる。たとえば FFN の計算を速くした場合と、SD の転送を速くした場合の効果を比べられる。起動ごとの実測値、読み書きしたバイト数、ファイルの SHA-256 も表示する。
- 計測中の再起動やタスクウォッチドッグの警告は失敗として扱う。記録ディレクトリを読み直す場合も、正しい出力が残っていてもこれらの警告を含む回は採用しない。
- `Δwall` は工程全体、`Δfile` はファイルの読み書き、`Δoutside` は残り時間の増減を示す。正の値は時間の増加。待ち時間や転置も `outside` に含まれる。表の単位は ms、CSV は µs。片方だけにある工程の差分は空欄になる。
- 速度の判定には起動ごとの経過時間の中央値を使う。工程の内訳は、変更前後それぞれで中央値に最も近い 1 回を選ぶ。`--max-heap-bytes` は比較対象のコア数で計測した変更版の全回を検査する。対象は Rust の生存中の割り当てで、RTOS スタックは含まない。
- 入力、キャッシュ、ホスト出力、チップ、エミュレータ、SDK 設定、モデルのビルドオプションを揃える。モデルの格納形式を変えた比較だけは `--allow-model-change` でアーカイブの違いを明示する。JSON 単体を指定した場合は集計値を検査できる。ログと出力まで再検証するには記録ディレクトリを指定する。

## FastSAM と EfficientSAM 用のファームを用意する

次の 2 例では S3 で `sam` と `promptsam` を有効にし、以下のビルド先を使う。

```sh
sam_build="$PWD/target/models/profile-esp32s3"
idf.py -C examples/model-sd -B "$sam_build" -D IDF_TARGET=esp32s3 \
  -D SDKCONFIG="$sam_build/sdkconfig" -D NOMI_MODELS=sam,promptsam \
  -D NOMI_MODEL_IO_PROFILE=ON build merge-bin
```

### 画像の保存にかかる時間と再利用の効果

[FastSAM-s の例](../models/README.md#fastsam-s) で同じ画像、同じ点を使って
RGB から直接応答、指示なしで保存、保存済み画像から応答の 3 条件を作成する。
同じファームで計測した記録ディレクトリを渡す。

```sh
d=target/sam-run
for name in direct encode replay; do
  dir="$d/$name"
  if [ "$name" = direct ]; then dir="$d"; fi
  python3 tools/bench_model_sd.py sam "$dir" esp32s3 "$sam_build" \
    --cores 2 --rounds 3 --timeout 43200 --capture "target/sam-$name" > "target/sam-$name.json"
done
python3 tools/profile_sd.py target/sam-replay \
  --image-reuse target/sam-direct target/sam-encode "$d/input.bin" \
  --max-heap-bytes 8388608 --html target/sam-reuse.html
```

RGB 入力と保存時の実出力から、保存用と再利用用のリクエストを復元して照合する。
FastSAM では保存したデータと `cache.bin` の完全一致、再利用時のモデル読み込み
0 バイト、キャッシュ読み込み量も全起動で検査する。EfficientSAM では
`ESAMRGB1`、`ESAMENC1`、一括処理の `ESAMDEC1` の組み合わせに対応する。
どちらも同じモデル、チップ、ファーム、SDK 設定、エミュレータ、指示の順序、
最終出力を要求する。ヒープ上限は 3 条件すべてに適用する。

保存時間と保存後の応答時間は別々の実測値。画面では各中央値から、保存 1 回と
再利用を合わせた合計時間が毎回の直接処理を下回る最初の回数を試算する。
1 回は指定した全指示を処理するリクエスト 1 件を指す。別の画像や点の組み合わせでは
保存量や応答時間が変わる。

### 同じ画像に続けて指示したときの応答時間

[EfficientSAM の例](../models/README.md#efficientsam-ti-and-s) で、同じ画像と指示から
保持上限が 0 B と 4 MiB の逐次入力を作る。両方とも同じ `promptsam` 用の
I/O 計測付きファームを使う。

```sh
d=target/promptsam-run
for bytes in 0 4194304; do
  python3 tools/bench_model_sd.py promptsam "$d/clicks-$bytes" esp32s3 "$sam_build" \
    --cores 2 --rounds 3 --capture "target/responses-$bytes" > "target/responses-$bytes.json"
done
python3 tools/profile_sd.py target/responses-4194304 --baseline target/responses-0 \
  --prompt-inputs "$d/clicks-0/input.bin" "$d/clicks-4194304/input.bin" \
  --max-heap-bytes 8388608 --html target/responses.html
```

`--prompt-inputs` には比較元、変更後の順に計測時の入力ファイルを渡す。
ファームとモデルの一致、各入力のハッシュ、`ESAMSEQ1` の保持上限 4 バイト以外の
完全一致、指示数と応答回数を検査する。指示は 2 件以上必要。
初回と、起動ごとの 2 件目以降の平均について、それぞれ起動間の中央値を示す。
応答時間には指示の読み取りからマスクの書き込みまでが入る。画像特徴の読み出しや
保持領域の確保は全体時間にだけ含める。まとめて処理する入力では従来どおり
デコーダーの各工程を計測する。

[ESP-EMU の計測手順に戻る](verify-profile.ja.md)
