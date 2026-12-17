# 作業領域に収まる推論を選ぶ

[共通ファームを作る](verify-profile.ja.md#共通ファームを作る) で設定した変数を同じシェルで使う。
ホストだけで配置や出力を検査する場合は ESP-IDF や ESP-EMU の実行を省き、`nomi-host` をビルドすればよい。

| 目的 | 方法 |
| --- | --- |
| 常駐入力でメモリを減らす | [`small` と `budget`](#作業領域に上限を設ける) |
| 入力画像を行単位で渡す | [`stream-budget`](#入力を行単位で読む) |
| 分割で何が遅くなったか調べる | [`bands`](#行分割による再計算を調べる) |
| カタログ全体で上限を試す | [`verify_budgets.py`](#複数モデルで同じ上限を再現する) |
| 速い構成を選んで保存する | [新規に計測する `tune`](#これから計測する場合) · [記録を使う `choose`](#すでに候補ごとの計測記録がある場合) |
| 選択したパックを検査する | [`run --packed`](#変換済みパックの再検証) |

## 作業領域に上限を設ける

特徴マップが PSRAM に収まらない場合は、まず `--plan small` を試す。
通常の省メモリ配置が S3 で 7.5 MiB、P4 で 31.5 MiB を超えると、変換器は大きな中間テンソルを行方向に分けて計算できるか調べる。
この上限は比較用の目安で、分割できなければ元の省メモリ配置を返す。
上限をバイト単位で指定し、超過するパックの生成を止めるには次のコマンドを使う。

```sh
python3 "$v" run "$chip" "$model" "$nomi" "$b/bounded-run" \
  --plan budget --max-arena-bytes 7864320 --cores 2 --cooperative --check-ops --timeout 43200
python3 tools/verify_arena.py "$b/bounded-run/report.json"
```

全体の検証では元の `.espdl` からホスト用の `full` も作り、同じ入力の全出力がバイト単位で一致したときだけゲストを起動する。
`full` 自体がターゲットに収まる必要はない。計測は制限付きのパックだけで行う。
`report.json` の `compile_arena_bytes` で指定値、`full_host` で元の配置の作業領域や演算数を確認できる。

Attention のスコア行列が大きいときは、まずヘッド単位で分割する。上限に収まらず、スコアから確率の並べ替えまでの中間結果をほかで読まない場合は、クエリを 32 行ずつ処理する配置も試す。
各行の Softmax は全キーを使い、確率を元の順に格納してから最後の行列積を行う。[姿勢推定の計測例](benchmarks.ja.md#メモリ上限と実行方法の選択) では、作業領域と引き換えに増える入力読み出し量と実行時間を確認できる。

LT-DETRv2 では、通常の配置が上限を超える場合に、各候補の分類スコアを行ごとに計算して保存する。全候補を元と同じ順序で順位付けし、選ばれた 300 行だけマスク、射影、正規化をやり直す。
正規化した全行や分類スコアが別の出力にも必要な場合、この方法は使わない。

文字認識のように末尾の射影で出力幅が大きく増える場合、出力の先頭 1 行に射影の入力全体が収まることがある。`budget` は上限を超えたときだけ、入力の先頭 1 行を呼び出し側のスタックに最大 160 B 退避して、残りの行から順に出力を作る。最終出力は全クラスを保持する。この配置を使うパックには同じ版のランタイムを使う。

`--cooperative` は [ウォッチドッグ対策](verify-profile.ja.md#長時間の推論とタスクウォッチドッグ) で、待ち時間も合計に含む。ESP-DL との同時比較や `bands` に使うときは外す。

## 入力を行単位で読む

入力画像の全体を置く余裕がない場合は、行単位で読める入力元を用意し、`--plan stream-budget` を試す。
後段の演算が使う上下の隣接行も含め、各区間に必要な入力と中間テンソルを同じ上限に収める。
次は 224×224 RGB の猫検出で、画像 1 枚分の 150,528 バイトを作業領域の上限にする例。

```sh
cat_model="$espdl/models/cat_detect/models/$chip/espdet_pico_224_224_cat.espdl"
python3 "$v" run "$chip" "$cat_model" "$nomi" "$b/read-rows" \
  --plan stream-budget --max-arena-bytes 150528 --cores 2 --rounds 3 --check-ops
target/release/nomi-host compile-espdl-stream-budget "$chip" "$cat_model" "$b/rows.q8" 150528
```

Rust では `Model::run_from_reader`、C では `nomi_i8_run_from_reader` または `nomi_i8_run_dual_from_reader` に読み出し関数を渡す。
オフセットと長さはバイト単位。同じ範囲を再度要求したり、前の行に戻ったりするため、推論中は同じ入力を任意の位置から読める必要がある。
カメラのフレームバッファなど入力元のメモリは上限の外にある。ESP-EMU の速度比較では両者の入力読み込みを含める。
`tune --plans full budget stream-budget --max-arena-bytes 150528` で同じ入力と上限の候補を比べられる。
配置を見つけられなかった候補は `not_measured` に記録する。変換器の異常終了や出力不一致は検証を中止する。

## 行分割による再計算を調べる

行分割でどの畳み込みの仕事が増えたかは、同じ入力を使った 2 件の計測を `bands` に渡すと分かる。
先ほどの猫検出なら、同じファームで `full` も実行する。

```sh
python3 "$v" run "$chip" "$cat_model" "$nomi" "$b/rows-full" \
  --plan full --cores 2 --rounds 3 --check-ops
python3 "$v" bands "$b/rows-full" "$b/read-rows" --csv "$b/bands.csv"
```

両方に同じ Nomi ファームと入力を使い、`--check-ops` 付きで計測した UART ログのあるディレクトリを渡す。同じ `full` パックを基準に検証した制限付きの配置同士も比べられる。
入力込みの時間は通常実行の中央値。内訳には演算別計測の合計時間が中央値に最も近い 1 回を使う。
演算の順序や重みの格納位置は配置で変わるため、入力幅、チャネル数、カーネルやストライドなどが等しい畳み込みをまとめる。
高さと上下のパディングは区別せず、同じ形状の別の層も合算する。`#` に続く番号は各配置で最初に現れた例を示す。
`delta_valid_macs` は上下の重複行を含み、画像外のゼロとの積和を除く。積和数がほぼ同じで時間が増えたら、呼び出し回数や入力の再読み込み量も確認する。

### 行分割の候補と配置表を確認する

上限は入出力を含む推論用の作業領域だけに適用する。計測器や他のタスクのメモリ、PSRAM の空き領域の断片化も考慮する。
対象はバッチ 1 の状態を持たない NHWC グラフの一部。INT8 と INT16 が混在する場合は、各テンソルの要素幅を使って行の位置をバイト単位で計算する。
行列積は両方の入力を揃えてから実行する。境界に必ず 1 画素のパディングを加える INT16 の 3×3 畳み込みは、まず分割せずに配置を試す。
収まらない場合は、余分な出力行を計算して捨てることで元の画像と同じ位置の画素だけを使う。
畳み込みと拡大に必要な隣接行を読み、同じ行を必要とする複数の経路はひとつの区間にまとめる。
外部に返す出力はすべて保持する。中間結果を使い回せない区間では演算数とパックのサイズが増える。
複数の出力経路が重い畳み込みを別々に計算する場合は、末尾の行だけを保存する配置や、全行を一度ずつ計算して読み終わった範囲を順に解放する配置も試す。
上限に収まる候補のうち、パディングを含む畳み込みの積和演算が少ないものを優先し、同数なら入力の読み出しバイト数、次に演算子数で選ぶ。
実際の処理時間は行数、データの移動量やコア間の分担にも左右されるため、変更前後の時間を別に測る。
入力サイズ、丸め、重みは維持する。探索は有限で、上限超過のエラーは他の配置でも実行不能であることを意味しない。

範囲ごとに解放する場合、配置表の `bands.buffers` が各テンソルの連続した予約範囲を、`bands.views` が演算ごとの入出力とテンソルの対応を示す。
`verify_arena.py` に計測結果の `report.json` を渡すと、パックから復号した演算が各範囲の寿命を守ること、書き込む前の読み出しや最終出力の書き残しがないことも検査する。
配置表だけで検査する場合は予約範囲と寿命の検査まで行う。通常の量子化グラフでも `--graph` を添えると、アリーナの容量、各演算の書き込み先、バイアス加算や最終射影の領域再利用をパックと照合できる。`expansion` があるときは、入力の最終使用位置、退避する行の長さ、出力の先頭行に重なる範囲も検査する。
次の例では常駐入力で 7.5 MiB の上限を指定し、シミュレータを使わずに演算と照合する。

```sh
target/release/nomi-host compile-espdl-budget "$chip" "$model" "$b/bounded.q8" 7864320 \
  --arena-report "$b/bounded.arena.json"
target/release/nomi-host inspect "$b/bounded.q8" --json > "$b/bounded.graph.json"
python3 tools/verify_arena.py "$b/bounded.arena.json" --graph "$b/bounded.graph.json" --max-arena-bytes 7864320
```

ONNX の場合は [YOLO11n 320 の準備](guide.ja.md#fp32-の出力を-onnx-runtime-と照合する) 後、コンパイラの配置表を [verify_arena.py](../tools/verify_arena.py) で直接検査できる。ピーク時に生きている領域を大きい順に表示し、予約範囲の重なり、ビュー、寿命、領域再利用を検査する。

```sh
target/release/nomi-host compile-budget target/fixtures/yolo11n_320.onnx \
  "$b/yolo.nomi" 8388608 --arena-report "$b/arena.json"
python3 tools/verify_arena.py "$b/arena.json" --max-arena-bytes 8388608
```

## 複数モデルで同じ上限を再現する

[測定結果](benchmarks.ja.md#メモリ上限と実行方法の選択)と同じ上限を使うには、[52 件の基準サイズ](../tests/fixtures/espdl_arena.csv) を指定する。
各行には ESP-DL のリビジョン、対象チップ、モデルとコンパイラの SHA-256、基準版の `full` と `small` のバイト数を記録した。

```sh
python3 tools/verify_budgets.py "$espdl" --baseline tests/fixtures/espdl_arena.csv \
  --stream-budget --nearby-steps 7 --csv "$b/catalog-limits.csv"
```

50% の行で `status` が `verified` なら入力を常駐できる。`status` と `stream_status` のどちらかが `verified` なら行読み出しも許す場合の件数に一度だけ数える。
追加で探索した上限でのみ収まる場合は件数に含めない。

### 自分で基準を作る場合

シミュレータで時間を測る前に、カタログの固定入力で出力と配置を検査できる。
次の例では各モデルの `full` と `small` のうち小さい方を基準に、90%、75%、50% の上限を試す。2 行目の例では P4 の OCR にバイト単位の上限を指定する。

```sh
python3 tools/verify_budgets.py "$espdl" --csv "$b/budgets.csv"
python3 tools/verify_budgets.py "$espdl" --chip p4 --filter pp_ocr --bytes 4194304 8388608 --csv "$b/ocr.csv"
```

`--percent 80 60` で基準に対する比率を変更できる。端数はバイト単位で切り捨てる。
`--bytes` だけを指定すると固定上限だけを試す。両方を指定すると両系列を記録する。
別の版と比較する場合、`full` や `small` が小さくなると同じ比率でも上限が変わる。
変更前の CSV と同じ `--percent` を使い、次のように基準を固定する。

```sh
python3 tools/verify_budgets.py "$espdl" --baseline "$b/budgets.csv" --csv "$b/after.csv"
python3 tools/verify_budgets.py "$espdl" --baseline "$b/budgets.csv" --stream --csv "$b/rows.csv"
python3 tools/verify_budgets.py "$espdl" --baseline "$b/budgets.csv" --stream-budget --csv "$b/limited-rows.csv"
```

`anchor_bytes` と `anchor_host_sha256` が上限計算の基準を示す。比較結果を次の基準に渡しても初回の値を引き継ぐ。
`full_bytes` と `small_bytes` は毎回測り直す。対象モデルが基準にない場合、カタログやモデルのハッシュが異なる場合、基準の変換器が混在する場合は停止する。
出力先は未使用のパスを選ぶ。入力モデルのハッシュ、配置、固定入力に対する出力の長さと SHA-256 を確認し、同一パックの推論は 1 回にまとめる。
出力が異なる場合や変換器が異常終了した場合は CSV を作成しない。

* `verified` はホスト上で検証を通った配置、`no-plan` は現在の探索で上限内の配置を見つけられなかった条件を示す。
* `pressure` は `no-plan` の調査用。入力または最大の単一出力が上限を超えると `-exceeds-limit`、同じなら `-equals-limit`、どちらも小さければ `layout` と記す。複数の出力は領域を共有できるため、論理出力の合計を必要容量の下限には使わない。
* `--stream` は行単位で入力を読めるカタログのモデルを追加で調べる。通常入力の `status` はそのまま残す。`stream_status` は上限内を `verified`、超過を `over-limit`、未対応を `unsupported`、オプション省略時を `not-requested` とする。超過しても検証済みの容量とハッシュを `stream_*` に記録する。`additional` は行入力だけが上限内に収まった件数。
* `--stream-budget` は各上限で行入力と中間テンソルの分割を一緒に探索する。`stream_plan` に方式、`stream_status` に `verified` または `no-plan` を記録する。`stream_input_reads` が読み出し回数、`stream_input_read_bytes` が重複込みの要求バイト数。入力元への負荷はこの値を `input_bytes` で割ると比較できる。
* `arena_bytes` と `live_bytes` の差は、同時に必要な領域を超えて確保したバイト数。パック自体の容量は `pack_bytes` に別記する。
* `conv_macs` と `full_conv_macs` の差で、分割による畳み込みの再計算量を調べられる。画像外のパディングや SIMD の余分なレーンは数えない。端末への集計は通常入力で上限内に収まり、`full_conv_macs` が正の全件について、増減率の中央値と最大値を示す。
* 速度とゲストでの一致は、候補行の `limit_bytes` を上の `--max-arena-bytes` に渡して確かめる。

### 上限に収まらないときの見通しを立てる

`--nearby-steps` を指定すると、選んだ入力方式のすべてが上限を超えた条件ごとに、追加で試す上限の数を指定できる（0～32、既定は 0）。行入力の失敗理由 `stream_pressure` では、入力全体を常駐させる場合の制約を除く。

```sh
python3 tools/verify_budgets.py "$espdl" --chip p4 --filter yolo26n_512_s8_p4 \
  --bytes 917504 --stream-budget --nearby-steps 7 --csv "$b/yolo26-nearby.csv"
```

追加の試行でも固定入力に対する全出力を照合する。元の上限での `status`、`stream_status` と成功件数は変えない。
同じモデルで試した全候補のうち、検証済みで作業領域が最も小さいものを `nearby_plan` に記録する。

| 確認したいこと | CSV で見る値 |
| --- | --- |
| アプリ側で確保する容量 | `nearby_arena_bytes`。このうちピーク時に同時に使う量が `nearby_live_bytes` |
| 元の上限から増やす量 | `nearby_extra_bytes`。別の上限で生成したパックが元の上限に収まれば 0 |
| 同じ計画を再生成する条件 | `nearby_plan` と `nearby_compile_bytes`。後者が空欄ならコンパイル時の上限指定は不要 |
| 生成物と推論結果の照合 | `nearby_pack_sha256` と `nearby_output_sha256` |

計画の分割位置は上限によって変わる。追加の上限は二分して選ぶため、試していない上限でもっと小さな計画が見つかる可能性がある。
再現するときは同じモデルとコンパイラを使い、`run` の `--plan` と `--max-arena-bytes` に生成時の条件を渡す。

## メモリの上限から構成を選び、計測したパックを書き出す

写真の用意に NumPy と Pillow を使う。全カタログに同じ条件を適用するには [複数モデルのプラン選択](profile-matrix.ja.md#モデルごとにプランとコア数を選ぶ) へ進む。

### これから計測する場合

`tune` は候補を変換し、同じパックになった候補をまとめてから、各候補の出力と全演算を照合する。固定入力で最速の構成を選び、別の入力でその選択を評価する。次は作業領域 310,000 バイト、パック 1 MiB、2 コア時のワーカーの空きスタック 512 バイトを条件にした例。

```sh
cat_model="$espdl/models/cat_detect/models/$chip/espdet_pico_224_224_cat.espdl"
python3 tools/prepare_profile_photo.py "$cat_model" "$espdl/examples/cat_detect/main/cat.jpg" "$b/tune-cat.i8"
python3 "$v" tune "$chip" "$cat_model" "$nomi" "$b/tuned-cat" \
  --reference-image "$ref" --cores both --rounds 3 \
  --max-arena-bytes 310000 --max-pack-bytes 1048576 --min-worker-stack-bytes 512 \
  --holdout "$b/tune-cat.i8" --max-regret-pct 5
```

成功すると `$b/tuned-cat/selected/` にパック、配置表、選択理由が揃う。各候補の計測記録は `$b/tuned-cat/<プラン>/fixed/` と `holdout-1/` などに残り、`show` や `compare` で確認できる。予算に収まる候補がない場合や、写真での遅れが 5% を超える場合はパックを書き出さない。

- カタログ掲載モデルでは登録された全プランを使う。その他のモデルでは `full` と `small` を試す。`--plans` で候補を指定できる。同じバイト列になったプランは `selection.json` の `equivalent_plans` に記録する。
- `--max-arena-bytes` を指定し、`small` を含む既定の候補がどれも作業領域とパックサイズの両方の上限を満たせない場合、同じ作業領域の上限で常駐入力の `budget` と行読み出しの `stream-budget` を追加で試す。両方が収まれば、入力の読み出しを含めて比較する。行読み出しを使えないアプリでは `--plans full small budget` と明示する。明示した候補に自動追加はしない。
- 作業領域がチップの PSRAM 容量を超える候補、パックがモデル用パーティションに入らない候補は起動せず、`selection.json` の `not_measured` にサイズと理由を残す。利用者指定の上限だけを超える候補は比較のために計測する。作業領域とパックサイズを両方満たす候補が 1 件もなければ、エミュレータを起動する前に終了する。ワーカーの空きスタックは実行後に判定する。長い推論では `tune` でも `--cooperative` を使える。
- `--reference-image` を付けると入力ごとに先頭の候補で ESP-DL を実行し、残りの候補にも同じ入出力の SHA-256 を要求する。参照実行のあるプランを `reference_plan` に記録する。
- `--holdout` には量子化済みの入力ファイルを複数渡せる。カタログの固定入力と登録済みの写真・音声で `full` を計測済みなら、`--reuse-full` に固定入力、続いて採点用入力と同じ順で記録ディレクトリを渡す。元のログ、ビルド、計測条件、入出力を再検査する。

**上限を超える候補の実行を省く場合**は `--fit-only` を使う。次の例は ESPDet-Pico 224 の猫検出を 150,528 B 以内に収める。上の例で用意した `cat_model` と写真を使う。

```sh
python3 "$v" tune "$chip" "$cat_model" "$nomi" "$b/tuned-cat-150k" \
  --reference-image "$ref" --cores 2 --rounds 3 --fit-only \
  --max-arena-bytes 150528 --min-worker-stack-bytes 512 \
  --holdout "$b/tune-cat.i8" --max-regret-pct 5
```

選択された `stream-budget` は入力を部分的に読み直す。[行読み出しの契約](#入力を行単位で読む) に従ってコールバックを実装する。省略した計画は `not_measured` に残り、先頭の実行可能な候補を ESP-DL と比較する。予算内の候補が一つだけなら、写真で遅れが 0% でも、別の方法より速いことは示せない。

途中で停止したときや、同じ候補を別のメモリ上限で採点するときは、前回の `tune` の出力を `--reuse-from` に渡し、新しい出力先を指定する。たとえば先ほどの猫検出でアリーナの上限だけを緩めるには次を実行する。

```sh
python3 "$v" tune "$chip" "$cat_model" "$nomi" "$b/tuned-cat-360k" \
  --reference-image "$ref" --cores both --rounds 3 \
  --max-arena-bytes 360000 --max-pack-bytes 1048576 --min-worker-stack-bytes 512 \
  --holdout "$b/tune-cat.i8" --max-regret-pct 5 --reuse-from "$b/tuned-cat"
```

再利用できるのはカタログのモデルと登録済みの入力に限る。採点用入力は前回と同じ順序で指定する。各候補を再変換し、完了済みの記録については UART ログ、パック、入出力、計測条件を検査する。Nomi の計測後に参照実行が中断した場合は、チェックポイントが一致すれば ESP-DL だけを実行する。未計測の候補は新規に測る。失敗記録や条件の不一致があれば停止する。前回の選択結果は読み込まず、固定入力で選び直してから採点用入力で検査する。

### すでに候補ごとの計測記録がある場合

`choose` は既存の記録を読み取る。次の手順では先に各候補の記録を個別に作成する。

```sh
cat_model="$espdl/models/cat_detect/models/$chip/espdet_pico_224_224_cat.espdl"
for plan in full small stream; do
  python3 "$v" run "$chip" "$cat_model" "$nomi" "$b/cat-$plan" --plan "$plan" --check-ops
done
python3 "$v" choose "$b"/cat-{full,small,stream} --max-arena-bytes 310000 \
  --min-worker-stack-bytes 512
```

同一ビルドで計測した候補から、指定した制約を満たして入力込みの中央値が最小の方式とコア数を表示する。この例の上限は 310,000 バイトで、2 コア時に必要なワーカーの未使用スタックを 512 バイトと仮定した。アリーナは活性値の領域だけで、Flash、スレッドのスタック、モデル管理領域などは別。候補がなければ失敗する。未知の入力や実機での最良構成を保証するものではない。

選択したプランが別の入力でも速いかを確かめるには、`--holdout` に採点専用の計測を渡す。次の例は固定入力で 1 回選び、既定の合成入力とは異なる写真で採点する。写真に合わせた選び直しは行わない。採点側の同じ予算で実行できた最速の候補に比べ、遅れが 5% を超えると失敗する。

```sh
python3 tools/prepare_profile_photo.py "$cat_model" "$espdl/examples/cat_detect/main/cat.jpg" "$b/cat-photo.i8"
for plan in full small stream; do
  python3 "$v" run "$chip" "$cat_model" "$nomi" "$b/test-$plan" --plan "$plan" \
    --input "$b/cat-photo.i8" --reference-image "$ref" --check-ops
done
python3 "$v" choose "$b"/cat-{full,small,stream} --max-arena-bytes 310000 \
  --max-pack-bytes 1048576 --min-worker-stack-bytes 512 \
  --holdout "$b"/test-{full,small,stream} --max-regret-pct 5 \
  --model "$cat_model" --export "$b/selected"
```

複数の採点用入力も渡せる。入力の SHA-256 ごとに、選択側と同じプランをすべて 1 件ずつ用意する。入力の使い回し、比較対象の欠落、パックやファームの違いを検出する。`choose --cores 2` と指定すると、両側で 2 コアの設定だけを選択・採点の対象にする。

`--max-pack-bytes` は変換済みの `model.q8` 単体のバイト数を制限する。この例では 1 MiB とした。ファームウェアや他のデータが使う Flash は別に確保する。`run`、`catalog`、`show`、`compare` でも同じ上限を検査できる。

`--export` には未作成のディレクトリを指定する。採点に合格したら、計測時の `nomi-host` と元の `.espdl` の SHA-256 を照合して再変換する。ホストの場所が異なる場合は `--host` で指定できる。パックの全バイトの SHA-256、グラフ、配置表を確認できた場合だけ、次の 3 ファイルをまとめて出力する。

| ファイル | 使い方 |
| --- | --- |
| `model.q8` | 選んだプランで変換したモデルを推論に渡す。 |
| `arena.json` | 必要な作業領域と各テンソルの寿命を調べる。 |
| `selection.json` | `cores` で実行側のコア数を設定する。`candidates` で各候補の時間と除外理由、`holdouts` で別入力での最速候補との差を確認する。 |

コア数はパックには記録されない。入力転送込みの時間は、各回の転送時間と推論時間を足してから中央値を取る。候補を比較するときには、採取したチップ、クロック、ファームウェア、入力、出力を揃える。

## 変換済みパックの再検証

`tune` で選んだパックや自作のテスト用グラフをそのまま検証するには、`run` または `sweep` に `--packed` を付ける。たとえば `full` のパックで、全演算の出力をホストと照合してから第 0 演算だけを再生できる。

```sh
pack="$b/replay.q8"
target/release/nomi-host compile-espdl "$chip" "$model" "$pack"
python3 "$v" run "$chip" "$pack" "$nomi" "$b/pack-check" --packed --check-ops
python3 "$v" run "$chip" "$pack" "$nomi" "$b/pack-op0" --packed --op 0 --check-ops
```

直接検証で指定できる方式は `full`、`small`、`stream`。行単位で入力するパックには `--plan stream` を指定する。`budget` と `stream-budget` の上限を含めて再検証する場合は元の `.espdl` を使う。チップの丸め方式とストリーム入力の有無を実行前に確認する。常駐入力の `full` と `small` の区別は利用者が指定する。ホストとゲストには同じパックを渡す。元の ESP-DL モデルとの比較には `.espdl` と `--reference-image` を使う。配置表は変換時にのみ生成されるため、パックを直接検証した記録には含まれない。

[ESP-EMU の計測手順に戻る](verify-profile.ja.md)
