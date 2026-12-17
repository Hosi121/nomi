# 複数モデルで遅い演算と性能の回帰を探す

[共通ファームの手順](verify-profile.ja.md#共通ファームを作る) で用意した `nomi-host`、Nomi と ESP-DL のファーム、シェル変数を使う。
まず 1 モデルに絞ると、全件の計測を始める前に入力の作り方や照合結果を確認できる。

| 目的 | 方法 |
| --- | --- |
| 固定入力で改善候補を探す | [`catalog` と `rank`](#複数モデルの順位) |
| 写真や音声も含めて検証する | [入力の準備と一括実行](#入力を作って同じ条件で測り直す) |
| 保存した記録から優先順位を決める | [`matrix` の読み方](#結果を読み直す) · [効果の試算](#実入力で改善の効果を見積もる) |
| ファーム更新の影響を調べる | [変更前後を比較する](#一括で変更前後を比べる) |
| メモリ上限を守って高速化する | [プランとコア数を選ぶ](#モデルごとにプランとコア数を選ぶ) |

固定カタログとは別のモデルを試す場合は [配布カタログ外の 10 モデルによる検証](espdl-holdout.ja.md) へ進む。

## 複数モデルの順位

```sh
python3 "$v" catalog "$chip" "$espdl" "$nomi" "$b/catalog" \
  --cores 2 --rounds 1 --reference-image "$ref" --check-ops --timeout 3600
python3 "$v" rank "$b/catalog" --top 8
python3 "$v" html "$b/catalog" --output "$b/index.html"
```

`catalog` は固定入力でカタログを順次実行する。`--filter human_face_detect` などでパスを絞れる。`--jobs` は並行するシミュレータの数。`--timeout` は各ファームの実行を待つホスト側の秒数。大きなモデルの全演算照合には時間がかかる。中断時は同じ引数で**出力先だけ新しく**し、`--reuse-from "$b/catalog"` を加える。完了済みのログ・バイナリのハッシュ・実行条件が一致した計測をコピーする。互換性がないものは失敗として記録する。

`summary.csv` に成功、失敗した段階と原因、未対応を残す。`rank` と HTML は元の検証済みレポートから再集計する。各モデルの重みは同じで、使わない演算は 0% とする。たとえば平均 30% を占める処理だけが 2 倍速になれば、他の費用が一定の場合の短縮幅は平均 15%。これは優先順位を決めるための試算。1 回の計測は候補探しに使い、採用前に複数入力で反復し直す。

別のビルドで同じカタログを `"$b/catalog-next"` に記録した場合は、次のように比較する。

```sh
python3 "$v" compare "$b/catalog" "$b/catalog-next" --allow-plan-change --top 8
python3 "$v" html "$b/catalog-next" \
  --baseline "$b/catalog" --allow-plan-change --output "$b/compare.html"
```

`html` には、カタログに加えて [個別計測や単体再生](verify-profile.ja.md#写真と合成入力で時間の差を見る) のディレクトリも渡せる。比較時は先頭から順に `--baseline` の各ディレクトリと対応づける。モデルを増減率順に並べ、アリーナ、パック、ワーカーの空きスタックの差も確認できる。パックが一つでも変わると、そのカタログの変更前後は全件を入力込みで比較する。ESP-DL との速度比は、同じ入力方式の通常実行どうしで計算する。

`inventory.json` は実行開始時の対象一覧。中断した行が欠けていれば未完了と表示する。比較は両方が完了し、成功したモデルの集合と、元からそのプランに未対応のモデルの集合がそれぞれ一致する場合に限る。失敗したモデルを黙って除外しない。時間やメモリは CSV の数値を信用せず、各ディレクトリの JSON と UART ログを再照合して取得する。

## 実入力と合成入力をまとめて検証する

固定カタログにはチップとモデルの組が計 52 件ある。各画像モデルには [写真入力と ESP-DL 出力の SHA-256](../tests/fixtures/int8_photos.json) を 1 組、話者照合の 3 秒用と 6 秒用には [WAV ごとの固定値](../tests/fixtures/speaker_profiles.json) を各 3 組用意した。合成入力を含めた全件比較は次の構成になる。

| チップ | モデル数 | 写真 | 音声 | 合成入力 4 種 | 比較件数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S3 | 22 | 22 | 0 | 88 | 110 |
| P4 | 30 | 28 | 6 | 120 | 154 |
| 合計 | 52 | 50 | 6 | 208 | 264 |

### 入力を作って同じ条件で測り直す

[一括実行スクリプト](../tools/run_profile_matrix.py) はチップごとに使う。[共通ファーム](verify-profile.ja.md#共通ファームを作る) を S3 と P4 の両方で用意し、P4 では [話者照合の前処理ファーム](profile-audio.ja.md#話者照合を公式-wav-から再現する) もビルドする。画像の再作成には NumPy と Pillow が必要。入力は NumPy 2.4.2 と Pillow 12.1.1 で確認した。

最初は `--filter human_face_detect_msr` で各チップ 1 モデルに絞れる。絞り込みは実行側の `run_profile_matrix.py` と集計側の `matrix` の両方に指定する。話者照合を含まない場合は `--audio-image` を省略できる。`--prepare-only` で推論の比較を始める前にモデルと入力を確認できる。話者照合の前処理だけはこの段階でも ESP-EMU で実行する。音声の特徴量は ESP-DL の公式 WAV から、画像は固定した bus.jpg または ESP-DL のサンプルから [変換手順](../tools/prepare_profile_photo.py) に沿って作る。画像は一部に切り出しを含む。同じテンソルを使う速度比較であり、検出精度や話者の識別率は評価しない。

```sh
bus="$PWD/target/bus.jpg"
curl -fL https://raw.githubusercontent.com/ultralytics/assets/f87be446817321d32d1b6c0d4fec6d0ae1792f71/im/bus.jpg -o "$bus"
echo "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63  $bus" | sha256sum -c -

for target in s3 p4
do
  root="$PWD/target/profile-$target"
  python3 tools/run_profile_matrix.py "$target" "$espdl" "$root/runs" \
    --image "$root/nomi/merged-binary.bin" --reference-image "$root/espdl/merged-binary.bin" \
    --bus "$bus" --audio-image "$root/wav/merged-binary.bin" --jobs 2 || exit 1
done
python3 tools/verify_profile.py matrix target/profile-{s3,p4}/runs \
  --csv target/matrix.csv --shapes-csv target/shapes.csv --html target/matrix.html \
  --markdown target/benchmark.md --min-speedup 1.2 --min-win-rate 0.9
```

### 中断した計測を再開する

どこまで測れたかを調べるには、実行中または中断したディレクトリを `coverage` に渡す。次はチップ別の検証済み入力数、実入力数、全入力が揃ったモデル数と、モデルごとに残っている入力を表示する。

```sh
python3 "$v" coverage target/profile-{s3,p4}/runs
python3 "$v" coverage target/profile-p4/runs --chip p4 --filter sv_tdnn_tiny --json
```

保存された JSON と UART ログを照合する。全入力が揃うと終了コード 0、未完了なら 1、重複やビルドの混在、照合エラー、失敗記録があれば 2 を返す。`--json` では `chips` の各チップの `missing` に未完了の入力名が並ぶ。途中のチェックポイントは数えない。速度の判定には全件が揃った後で `matrix` を使う。

すべての出力先に新しいディレクトリを指定する。中断した場合は新しい出力先で同じコマンドに `--reuse-from "$root/runs"` を追加する。完了している計測はバイナリ、入力、出力と UART ログを照合してコピーし、未完了の分を実行する。ファームなどが変わったときは再利用を外して再測定する。全件では時間がかかるので `--jobs` で同時実行数を調整する。表示する時間はシミュレータ内の経過時間で、並列実行の待ち時間を含まない。

ESP-DL と対にした計測で、Nomi の検証後にプロセスが中断すると `nomi.checkpoint` と `nomi.log` が残る。`run_profile_matrix.py` と `catalog` の `--reuse-from` はこの場合も使える。単体の `run` では出力先を変え、`--resume-from 中断した計測ディレクトリ` を付ける。ホストで再コンパイル・再推論し、入力や出力、ファーム、UART ログなどが一致した場合に ESP-DL だけを再実行する。途中の記録は集計に含めず、`failure.json` がある計測からは再開しない。

### 結果を読み直す

[`README` の速度比](../README.md#two-core-esp-dl-catalog) を更新するときは `--markdown` で新しいファイルに表を書き出す。チップ別の集計に加えて、実入力を転送込みの速度比が低い順に確認できる。`--min-staged-speedup 1.2` を併用すると 1.2 倍以上の実入力の件数も載る。

`Combined` は対象モデルを等しく重み付けした幾何平均。各チップの平均を単純に平均すると、モデル数の少ないチップの比重が大きくなる。プラン、計測コア数、反復回数、ホスト変換器、エミュレータがチップ間で異なる場合は全体値を出さない。`--filter` を付けた場合の集計対象は絞り込んだ範囲に限る。合否は引き続きチップ別に判定する。

`matrix` は保存した計測を使って、入力の欠落と速度目標を別々に判定する。たとえば P4 の話者照合だけなら、3 秒用と 6 秒用にそれぞれ公式 WAV 3 本と合成入力 4 種を用意し、同じビルドで合計 14 件を実行する。全件を測ったディレクトリからもこの 14 件だけを抽出できる。

```sh
p4="$PWD/target/profile-p4"
python3 "$v" matrix "$p4/runs" --filter sv_tdnn_tiny \
  --csv "$p4/speaker.csv" --html "$p4/speaker.html"
```

`--html` で入力別の時間を比べられる。上部のリンクから、全入力のうち ESP-DL に対する速度比が最も低い入力を開ける。`--baseline` と比べて遅くなった入力があれば、増加率が最大の入力を優先する。モデルを選び、写真、音声、合成入力のボタンを切り替えると演算の内訳も切り替わる。演算別の時間に差があれば、固定入力との中央値の差が最も大きい演算にリンクから移動できる。モデル一覧の時間と速度比は実入力だけで集計し、複数の音声はモデルごとに幾何平均を取る。

- `--filter` は固定カタログのパスの部分一致。`--chip s3` または `--chip p4` も使える。指定しないと両チップの全件が必要。
- 各ディレクトリ以下の `report.json` を読み、Nomi と ESP-DL の両方の UART ログを再解析する。`failure.json`、出力の不一致、入力の欠落や重複、同一チップ内の別ビルドの混入はエラー。別プランや別ビルドの計測は別ディレクトリで管理する。
- 全体推論を `--reference-image`、`--check-ops`、`--rounds 3` 以上で計測する。コアの設定も統一する。集計は既定で 2 コア。1 コアの記録があれば `matrix --cores 1` で集計できる。
- 入力の種別はモデルとテンソルの SHA-256 から特定する。写真と WAV は固定の入出力に照合し、合成入力の `fixed`、`random`、`edges`、`zeros` は入力を再生成して確かめる。`fixed` の出力は固定カタログにも照合する。
- 推論の中央値から ESP-DL の時間を Nomi の時間で割る。実入力について各モデル内で幾何平均を取り、さらにチップごとにモデルの幾何平均を取る。WAV が 3 本あるモデルも写真 1 枚のモデルも同じ重み。1 倍を超えたモデルだけを勝ちとする。合成入力の集計は別に表示する。
- `--min-speedup 1.20 --min-win-rate 0.90` を付けると、どちらかを下回るチップがあれば失敗する。両方とも実入力の推論区間が対象。入力転送込みの比率も別に表示する。検証済みで速度目標だけが未達なら、原因を調べられるように CSV を残す。既存 CSV は上書きしない。
- 写真や音声の **全件** で入力転送込みの 1.2 倍速を求める場合は、同じ `matrix` コマンドに `--min-staged-speedup 1.2` を付ける。WAV は同じモデルでも 1 本ずつ判定する。各チップで達成件数と最低倍率を表示し、未達の場合は倍率の低い順に `--top` 件まで目標時間と必要な短縮量を示す。たとえば ESP-DL が 30 ms なら Nomi は 25 ms 以下が目標。CSV の `real` が `True` の行を `staged_speedup` 昇順で確認できる。

CSV の `delta_vs_fixed_us` は同一モデルの固定入力に対する推論時間の差。正なら遅くなった。`hot_op` はその入力で最も時間がかかった演算、`moved_op` は固定入力から中央値の変化が最も大きい演算。変化がなければ空欄。`moved_ranges_overlap` が真なら両者の標本範囲が重なる。演算別の値は計測付き実行で得た調査用の値なので、採否は計測用フックを外した全体時間で決める。

### 演算の形状とメモリのピークを見る

`shapes.csv` でチップを選び、`mean_share_pct` の大きい行から調べる。たとえば `56x56x32->32 s1x1` は 56×56、入力 32 チャンネル、出力 32 チャンネル、縦横ストライド 1 を表す。同じ形でも ReLU、活性化なし、コンパクトな表、4 列の共有表は別々の行になる。形状を復元できない演算では出力バイト数など、記録にある範囲の情報を表示する。

- `mean_share_pct` は実入力を使った計測のうち、演算別タイマーを有効にした代表フレームに占める割合。各モデル内で入力を平均し、その形が現れないモデルも 0 として全モデルを等しく重み付けする。推論の速度判定には引き続きタイマーを外した計測を使う。
- `calls` と `total_us` は代表フレームに含まれる呼び出しの単純合計。`macs_per_cycle` は畳み込みと Attention の論理積和数を、合計時間とゲスト CPU 周波数の積で割る。2 コア時は両コアの合計処理量を表す。タイマーで 0 µs となった呼び出しがあれば、件数を `zero_us_calls` に残して処理量の欄を空にする。
- `example_directory` には、その形を 1 回実行したときのフレーム内の割合が最も大きい入力の記録がある。`example_op` と `example_trial` から該当箇所を確認し、変更後に同じ入力で測り直す。

`matrix` はチップごとに全入力から最大のアリーナ、最大のパック、2 コア時の最小の空きスタックを探す。HTML 上部の各数値から該当モデルの入力を開ける。合成入力でのみスタックが減る場合も調べられる。

たとえば `matrix` に `--min-worker-stack-bytes 512` を加えると、ワーカーの空きが 512 B 未満の入力が 1 件でもあれば、検査済みのデータと診断用のレポートを残してエラー終了する。`--max-arena-bytes` と `--max-pack-bytes` は個別の上限で、アプリ全体の RAM や Flash 使用量は含まない。これらの制約は比較時も変更版に適用する。モデルごとに上限を変えるには `--chip` と `--filter` で対象を絞る。

### 実入力で改善の効果を見積もる

次の例では、演算の種類ごとに、その種類だけが 2 倍速くなったときの全体の速度比と勝数を試算する。

```sh
python3 "$v" matrix "$p4/runs" --filter sv_tdnn_tiny \
  --estimate-op-speedup 2 --estimates-csv "$p4/estimates.csv" --top 3
```

各実入力で、計測付き推論の総時間が中央値に最も近い回を 1 回選ぶ。その回で対象の演算が占める比率を `p`、指定した倍率を `f` とし、通常推論の実測速度比を `1 − p + p / f` で割る。残りの処理やメモリ転送の費用が変わらないと仮定した概算になる。実測と同じくモデル内、チップ内の順に幾何平均を取る。対象の演算がないモデルも、比率を 0 として集計に残す。

試算用 CSV は予想される全体の速度比 `estimated_speedup` の順に並ぶ。`example_directory` はその種類で単独の演算が最も大きな時間比率を占めた記録。`example_op` を `--op` に渡すと同じ演算を調べられる。試算は実測 CSV、速度目標や回帰の判定に影響しない。採用前には変更したファームで再計測する。

### 一括で変更前後を比べる

例では P4 の顔検出 MSR で、ファームの更新によって時間が延びた入力がないかを調べる。変更前の `$p4/runs` に加え、更新後に同じ手順で `$p4/runs-next` を用意しておく。1 件の固定入力だけを測った `before` と `after` は [`compare`](verify-profile.ja.md#変更前後を比べる) で比べる。

```sh
python3 "$v" matrix "$p4/runs-next" --baseline "$p4/runs" \
  --chip p4 --filter human_face_detect_msr --require-new-firmware \
  --max-regression-pct 2 --csv "$p4/msr-change.csv"
```

両方の計測を独立に検証してから、モデルと入力の SHA-256 で対応づける。ESP-DL のファーム、シミュレータ、対象チップ、クロック、コア数、反復数、出力が一致することを確認する。`--require-new-firmware` は、古い Nomi ファームを両方に指定するミスを検出する。

通常は推論時間を比較する。パックやプランの変更を許す場合は `--allow-plan-change` を付ける。いずれかが変わったチップでは、全件とも入力の読み込みを含む時間で比較する。パックが変わった行では、演算番号を対応づけず、種類別の時間差を表示する。

上の例では合成入力を含む 1 件でも中央値が 2% を超えて延びると、CSV を保存してエラー終了する。2% は指定例。CSV の `change_us` は変更後から変更前を引いた値で、負の値が短縮を示す。`ranges_overlap` は反復の最小値から最大値までの範囲が重なることを表す。原因を調べるときは `changed_category` と `changed_op` で差の大きい種類と演算を特定し、`baseline_directory` と `directory` を `compare` に渡す。演算別の時間は別の計測回から取得するため、差の合計と通常推論の差は一致しない場合がある。

## モデルごとにプランとコア数を選ぶ

`--tune` では、各モデルの `full`、`small` と対応している場合の `stream` をコンパイルし、同じバイト列のパックをまとめる。既定では 1 コアと 2 コアを両方測る。`--cores 2` で絞り込める。`--plan` とは併用できない。

次の例は P4 の 6 秒の話者照合を対象に、作業領域を 2,000,000 バイトに制限する。2 コアのときはワーカーのスタックに最低 512 バイトの空きが必要になる。パック自体のサイズも制限する場合は `--max-pack-bytes` を追加する。通常の候補がすべて容量制限を超える場合は [行分割した候補も試す](profile-memory.ja.md#これから計測する場合)。配置できる候補があれば、比較のために利用者指定の上限を超える候補も測定する。

```sh
p4="$PWD/target/profile-p4"
python3 tools/run_profile_matrix.py p4 "$espdl" "$p4/plans" \
  --image "$p4/nomi/merged-binary.bin" --reference-image "$p4/espdl/merged-binary.bin" \
  --audio-image "$p4/wav/merged-binary.bin" --filter sv_tdnn_tiny_6s --tune \
  --max-arena-bytes 2000000 --min-worker-stack-bytes 512 --max-regret-pct 5
```

上限を超える候補を起動する必要がないときは `--tune --fit-only` と `--max-arena-bytes` または `--max-pack-bytes` を指定する。`full` を計測できないときは、`choices.csv` の `full_us`、`full_arena_bytes`、`full_eligible` と、そこから計算する節約量・速度比の欄が空になる。

固定した合成入力で、入力コピー込みの中央値が最小の候補を選ぶ。その後、選択に使わなかった写真または各 WAV 由来のテンソルで、同じ制約を満たす最速候補に対する遅れを調べる。音声から特徴量を作る時間は含まない。この例では、1 件でも遅れが 5% を超えたり、選択した候補が制約を外れたりすると、そのモデルを出力しない。全モデルで試すときは、新しい出力先を指定し、`--filter` と `--max-arena-bytes` を外して `--bus "$bus"` を追加する。前回の計測は `--reuse-from "$p4/plans"` で照合して再利用できる。

同じビルドで `full` の一括計測を終えていれば、上のコマンドの出力先を変え、`--cores 2 --reuse-full-from "$p4/runs"` を追加する。各モデルの固定入力と全実入力をハッシュで探し、UART ログと実行条件を検証する。これで追加計測は `full` とパックが異なる候補だけになる。複数のディレクトリを指定できる。入力の重複や欠落、コア数の違い、失敗記録があれば中止する。

- モデルごとに検証を通過すると `<チップ>-<モデル名>/selected/` に `model.q8`、`arena.json`、`selection.json` を保存する。候補を除外した理由や同じパックになったプランは `selection.json` で確認できる。
- 全件が成功すると `choices.csv` に採点用入力ごとの結果が残る。`selected_us` と `best_us` は選んだ候補と採点時の最速候補の時間、`regret_pct` はその差を最速候補の時間で割った百分率。`full_us` と `arena_saved_bytes` は選んだ候補と同じコア数での `full` の時間と、そこから削減できた作業領域を示す。`full_eligible` が偽なら、その `full` は指定条件では使えない。

[1 モデルのプラン選択](profile-memory.ja.md#これから計測する場合) · [ESP-EMU の計測手順に戻る](verify-profile.ja.md)
