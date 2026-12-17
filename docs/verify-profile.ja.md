# ESP-EMU で出力を検証して遅い演算を探す

[verify_profile.py](../tools/verify_profile.py) は単一入力の量子化 `.espdl` を S3 または P4 向けに変換し、ESP-EMU 上の Nomi を検証する。比較用の ESP-DL ファームも指定すれば、同じ入力を両方に渡して全出力を照合し、時間を比較できる。実機は不要。

最初は小さなモデルを 1 件だけ実行し、`show` の上位演算を `--op` で再現する。変更後はモデル全体を再実行して `compare` で採否を決める。改善する演算の候補が多ければ [複数モデルの順位](#複数モデルの順位) を見る。

## 共通ファームを作る

`tests/catalog` の新規構成では両チップで `CONFIG_NOMI_ESPDL_TRANSFORMER=y` を有効にする。
この設定には注意機構に加え、画像の双線形補間などのテンソル演算も含む。
既存の `sdkconfig` とアプリ用コンポーネントでは、変換時にこの設定を要求された場合に有効にして再ビルドする。

リポジトリ直下から Bash で実行する。Python 3.10 以降、ESP-IDF 5.5.2、ESP-EMU 1.5.0、Rust を使用。S3 には Espressif の Rust ツールチェーン `esp` と rust-src、P4 には `riscv32imafc-unknown-none-elf` を用意する。対象チップを変えるときはこの節からやり直す。

```sh
chip=s3                          # または p4
espdl=/absolute/path/to/esp-dl
test "$(git -C "$espdl" rev-parse HEAD)" = 1fedcc4a67ce1dcedb7132526df2e089d2d6f798 || exit 1
esp-emu --version
cargo build --release --locked -p nomi-host -p esp-profile

b="$PWD/target/profile-$chip"
mkdir -p "$b/nomi" "$b/espdl"
idf.py -C tests/catalog -B "$b/nomi" -D IDF_TARGET="esp32$chip" \
  -D SDKCONFIG="$b/nomi/sdkconfig" build merge-bin
idf.py -C tests/catalog -B "$b/espdl" -D IDF_TARGET="esp32$chip" \
  -D SDKCONFIG="$b/espdl/sdkconfig" -D NOMI_CATALOG_ESPDL="$espdl" build merge-bin

nomi="$b/nomi/merged-binary.bin"
ref="$b/espdl/merged-binary.bin"
model="$espdl/models/human_face_detect/models/$chip/human_face_detect_msr_s8_v1.espdl"
v=tools/verify_profile.py
```

参照用 ESP-DL は [固定カタログ](../tests/fixtures/espdl_catalog.json) と同じ 3.3.16。オフラインで依存関係を揃える場合は、`dl_fft` 0.8.0 と `esp_new_jpeg` 1.0.2 のコンポーネントを置いた親ディレクトリを、参照ビルドに `-D EXTRA_COMPONENT_DIRS=/absolute/path/to/components` として渡し、`IDF_COMPONENT_MANAGER=0` で実行する。

S3 は 160 MHz・PSRAM 8 MiB、P4 は rev3・400 MHz・32 MiB。両方とも性能優先のビルド。P4 の ESP-DL では LT-DETRv2 専用演算のソースに限り [浮動小数点の積和の結合を抑止](../tests/catalog/main/CMakeLists.txt) している。GCC の最適化で積和の丸めが変わると固定出力に一致しないためで、この条件は UART にも記録する。

## 1 件を実行する

```sh
python3 "$v" run "$chip" "$model" "$nomi" "$b/before" \
  --reference-image "$ref" --check-ops
python3 "$v" show "$b/before" --top 8
python3 tools/verify_arena.py "$b/before/report.json" --top 4
python3 "$v" html "$b/before" --output "$b/before.html"
target/release/esp-profile wall "$b/before/trace-2c.json" 1 1 category
```

出力先には新しいパスを指定する。実行開始時に読み取ったファームのバイト列をハッシュし、モデルと入力は一時コピーだけに書き込む。既定は 1 コア・2 コアの両方で各 3 回。`--cores 2` で 2 コアだけにできる。モデル領域は 16 MiB（Nomi はヘッダー 16 バイト込み）、入力領域は 12 MiB（ヘッダー 32 バイト込み）。

P4 の一部の INT16 畳み込みと全結合は `Wide.PackedConv`、パディング付きの 3×3 畳み込みは条件が合えば `Wide.PackedConv3x3` になる。入力が INT16、重みが INT8 の場合は `Wide.PackedConvW8` で重みを 1 バイトのまま読み込める。これらを使う場合、ホストとファームを同じ版からビルドすること。既存パックは引き続き読み込める。古いファームは追加された演算を解釈できない。

| 出力 | 判断に使う情報 |
| --- | --- |
| `before.html` | ブラウザで開く。演算別の時間割合、個別の形状と所要時間、指定した倍率で高速化できた場合の短縮幅。外部通信は不要 |
| `report.json` | 全サンプル、グラフ、各バイナリ・入出力の SHA-256、照合先、周波数、メモリ構成、モデル全体の配置表 |
| `nomi.log`、`espdl.log` | UART 原文。`show DIR` は JSON とログを再照合する。`show DIR/report.json` は JSON 内の整合性のみ検査する |
| `operators.csv` | 演算番号、形状、出力位置、各回の範囲、中央値、代表回の時間と割合、積和数とその算出方法、1 コアと 2 コアの差 |
| `reference.csv` | `--reference-ops` 指定時の ESP-DL の各層、出力長・ハッシュ、一致した Nomi の演算候補、代表回の時間差 |
| `reference-ranges.csv` | `--reference-ops` 指定時に、順序の対応が取れた出力を境界にして集計した区間ごとの時間差 |
| `trace-1c.json`、`trace-2c.json` | Perfetto または `esp-profile wall` で見る演算順と時間の内訳。両コアの作業が合流した 1 本の時系列 |

### 作業領域に上限を設ける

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
変換だけを行う場合は `target/release/nomi-host compile-espdl-budget "$chip" "$model" "$b/bounded.q8" 7864320 --arena-report "$b/bounded.arena.json"` を使う。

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

行分割でどの畳み込みの仕事が増えたかは、同じ入力を使った 2 件の計測を `bands` に渡すと分かる。
先ほどの猫検出なら、同じファームで `full` も実行する。

```sh
python3 "$v" run "$chip" "$cat_model" "$nomi" "$b/cat-full" \
  --plan full --cores 2 --rounds 3 --check-ops
python3 "$v" bands "$b/cat-full" "$b/read-rows" --csv "$b/bands.csv"
```

どちらにも UART ログと `--check-ops` が必要。同じ `full` パックを基準に検証した制限付きの配置同士も比べられる。
入力込みの時間は通常実行の中央値。内訳には演算別計測の合計時間が中央値に最も近い 1 回を使う。
演算の順序や重みの格納位置は配置で変わるため、入力幅、チャネル数、カーネルやストライドなどが等しい畳み込みをまとめる。
高さと上下のパディングは区別せず、同じ形状の別の層も合算する。`#` に続く番号は各配置で最初に現れた例を示す。
`delta_valid_macs` は上下の重複行を含み、画像外のゼロとの積和を除く。積和数がほぼ同じで時間が増えたら、呼び出し回数や入力の再読み込み量も確認する。

上限は入出力を含む推論用の作業領域だけに適用する。計測器や他のタスクのメモリ、PSRAM の空き領域の断片化も考慮する。
対象はバッチ 1 の状態を持たない NHWC グラフの一部。INT8 と INT16 が混在する場合は、各テンソルの要素幅を使って行の位置をバイト単位で計算する。
行列積は両方の入力を揃えてから実行する。境界に必ず 1 画素のパディングを加える INT16 の 3×3 畳み込みは、まず分割せずに配置を試す。
収まらない場合は、余分な出力行を計算して捨てることで元の画像と同じ位置の画素だけを使う。
畳み込みと拡大に必要な隣接行を読み、同じ行を必要とする複数の経路はひとつの区間にまとめる。
外部に返す出力はすべて保持する。中間結果を使い回せない区間では演算数とパックのサイズが増える。
複数の出力経路が重い畳み込みを別々に計算する場合は、末尾の行だけを保存する配置や、全行を一度ずつ計算して読み終わった範囲を順に解放する配置も試す。
上限に収まる候補のうち、パディングを含む畳み込みの積和演算が少ないものを優先し、同数なら演算子数で選ぶ。
実際の処理時間は行数、データの移動量やコア間の分担にも左右されるため、変更前後の時間を別に測る。
入力サイズ、丸め、重みは維持する。探索は有限で、上限超過のエラーは他の配置でも実行不能であることを意味しない。

範囲ごとに解放する場合、配置表の `bands.buffers` が各テンソルの連続した予約範囲を、`bands.views` が演算ごとの入出力とテンソルの対応を示す。
`verify_arena.py` に計測結果の `report.json` を渡すと、パックから復号した演算が各範囲の寿命を守ること、書き込む前の読み出しや最終出力の書き残しがないことも検査する。
配置表だけで検査する場合は予約範囲と寿命の検査まで行う。シミュレータを使わずに演算と照合するには次のようにする。

```sh
target/release/nomi-host inspect "$b/bounded.q8" --json > "$b/bounded.graph.json"
python3 tools/verify_arena.py "$b/bounded.arena.json" --graph "$b/bounded.graph.json" --max-arena-bytes 7864320
```

### 同じメモリ上限で複数モデルを調べる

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

### 長時間の推論とタスクウォッチドッグ

Nomi 単独で長いグラフを検証する場合、更新した catalog ファームウェアで次を実行できる。

```sh
python3 "$v" run "$chip" "$model" "$nomi" "$b/cooperative" \
  --plan small --cores 2 --cooperative --check-ops --timeout 43200
```

`--cooperative` は各回の開始または前回の待機終了から 500 ms 以上経過した演算境界で `vTaskDelay(1)` を呼ぶ。
通常の計測と区別するため、このモードを IDF などと同じ比較条件に含める。ESP-DL とのペア計測には使えない。
計測時間にはタイマーの確認と待ち時間を含む。演算別の時間からは待ち時間だけを外し、
`trace-*.json` に待機した位置と長さを記録する。`report.json` の各サンプルでは `delays` が回数、
`delay_us` が合計、演算別の計測回では `waits_us` が各演算の直後の待ち時間を表す。
ひとつの演算の途中では制御を渡せない。ウォッチドッグ警告を含む計測はこのモードでも失敗として保存する。

### 変換済みパックの再検証

`tune` で選んだパックや自作のテスト用グラフをそのまま検証するには、`run` または `sweep` に `--packed` を付ける。たとえば `full` のパックで、全演算の出力をホストと照合してから第 0 演算だけを再生できる。

```sh
pack="$b/replay.q8"
target/release/nomi-host compile-espdl "$chip" "$model" "$pack"
python3 "$v" run "$chip" "$pack" "$nomi" "$b/pack-check" --packed --check-ops
python3 "$v" run "$chip" "$pack" "$nomi" "$b/pack-op0" --packed --op 0 --check-ops
```

実際のパックに合わせて `--plan small` または `--plan stream` を指定する。チップの丸め方式とストリーム入力の有無を実行前に確認する。常駐入力の `full` と `small` の区別は利用者が指定する。ホストとゲストには同じパックを渡す。元の ESP-DL モデルとの比較には `.espdl` と `--reference-image` を使う。配置表は変換時にのみ生成されるため、パックを直接検証した記録には含まれない。

### Nomi の変更を繰り返し試す

既定では毎回両方のファームを実行する。ESP-DL のファームと入力を固定したまま Nomi を改良する間は、前回の ESP-DL の計測だけを再利用できる。上の例のあとで Nomi とホストを再ビルドし、次のように実行する。

```sh
python3 "$v" run "$chip" "$model" "$nomi" "$b/candidate" \
  --reference-image "$ref" --check-ops --reuse-reference "$b/before"
python3 "$v" compare "$b/before" "$b/candidate"
```

前回の `report.json` と両方の UART ログを照合し、モデル、入出力、チップ、ESP-EMU、ESP-DL ファーム、コア、反復数、演算数、モジュール計測の指定が同じ場合に限って使う。照合に失敗したら実行を止める。条件を変えるときは `--reuse-reference` を外して両方を計測する。Nomi とホストの出力は今回も検証する。

新しい計測先には ESP-DL のログのコピーと、元のレポート、ログ、ファームの SHA-256 が残る。`show` と HTML にも再利用の有無を表示する。`catalog`、`tune`、`run_profile_matrix.py` では前回の同じコマンドの出力ディレクトリを指定する。`--reuse-from` も指定したときは、検証済みで条件の合う完了分を丸ごと引き継ぎ、未完了分に `--reuse-reference` を使う。

### ESP のカーネルを単独で検査する

[検査用グラフ](../host/examples/kernel_fixture.rs) は ESP-DL のモデルを用意せずに実行できる。両チップ共通の 540 演算を次の条件で検査する。

- 2〜7 タップの時系列畳み込みの向き、非整列入力、積和の上限
- 行列積の端数、行の先頭が揃わない畳み込み、Softmax の丸め、複数入力の連結、チャンネルの並べ替え
- 画像端の窓、7×7 と RGB の畳み込み、1×1 の出力端数、INT16 入力と INT8 または INT16 の重み
- 1画素の全結合層の2コア分割、S3の20ビット累積値を退避する間隔、最後の短い区間
- 双線形補間の境界、INT8・INT16 の LayerNorm の定数行、丸めの中間値、二乗和の40ビット境界

P4 では Attention の係数がゼロになる位置を変えた INT8 の 21 演算と、入力の配置や最後のタイルの長さを変えた INT16 の 10 演算を加え、合計 571 演算になる。各出力の前後にガード領域を設け、入力やガード領域を含む作業領域全体を最終出力として照合する。

```sh
cargo run --locked -p nomi-host --example kernel_fixture -- "$chip" "$b/cases"
python3 "$v" run "$chip" "$b/cases/model.q8" "$nomi" "$b/guard" \
  --packed --input "$b/cases/input.i8" --check-ops --rounds 1 --cores both
```

追加の検査には出力先を変え、`--input` を `--pattern edges` または `--pattern random` に置き換える。失敗した演算は同じ入力に `--op 番号` を付けて切り出せる。比較先はホストのポータブル実装。対象は出力の一致と範囲外の書き込みで、実モデルの性能評価からは除外する。

P4 の INT16 Attention で桁上がりや符号を調べるときは、[PIE 単体検査](../tests/pie/main/attention.c)を使う。FP32 への変換前に、値ベクトルと係数の積和を 64 ビット整数で直接照合する。8〜64 行の 15 通り、行間隔 8 通り、境界値を含む 3 種類のデータについて、8 レーンずつ計 2,880 個を比較する。INT16 の再量子化では、1〜14 ビットの左シフトと飽和処理を各 65,536 入力で調べる。

```sh
out=$(mktemp -d)
idf.py -C tests/pie -B "$out/build" -D IDF_TARGET=esp32p4 -D SDKCONFIG="$out/sdkconfig" build merge-bin
python3 tools/check_qemu.py "$out/build" --esp-emu esp-emu --chip esp32p4 \
  --marker 'nomi: PIE attention PASS' --fail-on-reset
```

### 正しさをどこまで確かめたか

- ホストで得た連結出力のバイト数と SHA-256 をウォームアップも含めて毎回照合する。既定入力の既知モデルではカタログ、既知のモデルと写真入力の組では [写真の固定値](../tests/fixtures/int8_photos.json) も検査する。元の `.espdl` と量子化後の入力で識別するので、パックの形式を変えても検査できる。手元に正解の連結バイト列があれば `--expected OUTPUT.bin` で追加できる。
- `--reference-image` で ESP-DL を実行し、同じモデル、入力、出力、デバイス設定を照合する。モデルや入力が未知で参照も指定しない場合、確認できる範囲は Nomi のホストとファームの一致まで。
- `--check-ops` は別の実行で Nomi の各演算が書き終えた直後の領域をホストと照合する。最初の不一致を番号・種類・形状・位置で報告する。
  計時中にエラーが返った単発入力でも、デュアルコア対応ファームは作業領域を初期化して同じ入力を再実行する。
  `failure.json` の `error` で、モデル・入力のハッシュ、演算順、各出力の長さとハッシュを照合できた範囲を確認できる。
  例えば `matched 37/202` と `First incomplete operator #37 Tensor.Bilinear` は、先頭37演算が一致し、次の出力を取得できなかったという意味。
  この場合はファームの `CONFIG_NOMI_ESPDL_TRANSFORMER` も確認する。再実行に成功しても元の計測は失敗として残す。連続入力、リセット、タイムアウトにはこの再実行を行わない。
- `--reference-ops` は `--reference-image` と組み合わせて使用し、`--check-ops` も有効にする。ESP-DL の各層の出力について、バイト数と SHA-256 が等しい Nomi の演算候補を列挙する。複数出力はグラフの出力順に連結する。両コア設定の検査では、ESP-DL 同士でも層ごとに一致を確認する。
- `--require-match NOMI_OP ESPDL_MODULE` は指定した 2 つの出力の一致を必須にする。番号はそれぞれ 0 始まり。複数指定できる。`run` では `--reference-ops` を有効にして判定条件も保存する。`show` では収集済みの両側の記録を再検査できる。
- `.espdl` の変換後に [配置検査](../tools/verify_arena.py) で領域の衝突、共有範囲、寿命、同時に必要な予約量のピークを確認する。HTML の「メモリ配置」にはピーク時のバッファが並ぶ。配置表はコンパイラのステップを使うため、実行時の演算番号と区別する。`--op` の単体再生では元モデルの配置を検査してから単体用のスナップショットを作り、配置表は記録しない。配置表を含まない旧形式の記録も読める。
- リセット、未完の試行、照合失敗、ウォッチドッグ警告のある計測は採用しない。ESP-DL が演算をスキップしても後段が同じ出力を返すことがあるため、最終ハッシュが一致しても ESP-IDF のエラーログがあれば失敗とする。ファームの失敗時にはログと `failure.json` を確認する。参照照合や時間の検査だけで失敗した場合、既に得た Nomi の内訳を `diagnostic.csv` と `diagnostic-*c.json` に残す。これらは原因調査専用。
- ウォッチドッグ警告で失敗したディレクトリを `show` に渡すと、UART ログを再照合し、警告の直後に記録された試行をエンジン、コア数、種類別に数える。`3 before 1c clean` は 1 コアの通常計測の結果が出る前に警告が計 3 回あったという意味。警告の発生箇所を絞る手掛かりとして使う。両コア数をまとめて測った場合は全体を無効とし、必要なコア数を `--cores 2` などで指定して新しいディレクトリで取り直す。
- ESP-DL との照合で失敗し、両方の中間出力がそろっていれば、`diagnostic-reference.csv` にも候補を残す。`show` は最初に候補が消えた ESP-DL の層と、その前に候補を一つに絞れた位置を示す。融合や分割があっても候補は消えるので、境界を確かめてから原因を特定する。たとえば文字認識の出力が合わなければ、直前の乗算の入力、繰り返すチャネルの長さ、丸めの順を確認できる。

### 正常な入力を使って差が出た層を探す

同じビルドで入力によって成否が変わる場合は、両方を `--reference-ops` 付きで記録する。たとえば次のコマンドでは、写真で対応が取れた層に絞って、極端な値を交互に入れたときの差を探す。

```sh
python3 tools/verify_profile.py locate "$dir/edges" --control "$dir/photo" \
  --csv "$dir/boundaries.csv"
```

`--control` には検証済みのディレクトリを渡す。両方の UART ログを再解析し、モデル、パック、実行ファイル、ターゲット、コア設定と ESP-DL の層の並びを確認する。入力は異なる必要がある。出力の対応だけを調べるので計測回数は異なってもよい。

正常時に出力の長さと SHA-256 が両側で一意に対応した組だけを比較する。CSV の `equal` は今回も一致、`different` は今回不一致、`unknown` は対応を絞れなかった層を示す。最初に差が出た候補と直前の一致位置の間にある `unknown` も調査対象に含める。入力によって偶然同じ値になる場合もあるので、候補が分かったら `--require-match` や単独演算の再生で確認する。

失敗した記録の診断は CSV を書いた後も非ゼロで終了する。速度集計には使えない。途中で切れたログや、同じ入力で参照の最終出力が揺れた記録からは対応を推定しない。

### 時間の読み方

`clean` は 1 回のウォームアップ後に測る、演算ごとの時計読み出しを含まない推論の中央値。初期化、画像変換、後処理、出力ハッシュ、UART は除外する。`incl. input` は毎回の推論と入力コピーを足してから取った中央値。行入力は推論中の読み込みにコピー時間を含む。両方式を比べるときは入力込みで見る。

`instrumented` は別に同じ回数を測る。内訳には合計時間が中央値に最も近い実際の 1 回を採用する。演算間の処理やコールバック費用も含み、最初の区間には呼び出し開始時の処理も入る。積和数はクリップされた境界とグループ数を考慮し、埋め草の計算を除く。`MAC/guest cycle` は積和数をゲスト時間と設定周波数から求めたサイクル数で割った両コア合計の参考値。実機の使用率や消費電力はここから推定できない。

`mac_basis` は畳み込みで `valid_convolution`、自己 Attention で `dense_attention` になる。後者は Q と K の積、重みと V の積の合計を `2 × ヘッド数 × トークン数² × ヘッド幅` で数える。ゼロの重みを省略しても分子は固定し、分母には softmax の時間も含める。パックが変わった比較では、同じ演算の配置違いをまとめて増減を表示する。INT8 と INT16 の Attention は別々に集計する。

`--cores both` では、HTML の「2 コアで時間が増えた順」で、並列化の見直し候補を絞れる。CSV の `one_core_over_two_cores` は記録付き実行での演算ごとの中央値の比、`two_minus_one_core_us` は 2 コア側で増えた時間。計時や同期の費用を含み、2 コア設定でも実際に分割しない演算がある。小さな差の場合は `--op N` で再現し、採否は全体の通常実行で判断する。

### ESP-DL のどの層で差がつくか

`--reference-ops` の場合も、通常実行には ESP-DL の `model.run(runtime)` を使う。内訳を取るときだけ 1 層ずつ同じコア設定でステージ実行する。ハッシュ用にもう 1 回実行し、メモリを再利用する前に各出力を読む。各層の時間にはステージ呼び出しや時計の費用が入る。通常実行の差を内訳の合計で置き換えない。

HTML の「ESP-DL の層と照合」または `reference.csv` を見る。`unique` は両側で一致候補が 1 件ずつのとき。正の `nomi_minus_espdl_us` が大きいほど Nomi 側で時間が増えている。`ambiguous` は同じ値が複数ある場合で、候補の番号をすべて残す。`unmatched` には演算の結合・分割やデータ配置の違いも含む。ゼロ入力などでは無関係な出力が一致することもある。別の入力でも調べ、形状や前後の演算から処理範囲を確認した上で `--require-match` に指定する。

### 結合された演算の所要時間を比べる

Nomi の畳み込みが活性化関数も処理する場合、出力が一致する ESP-DL の層は活性化関数だけになりうる。HTML の「ESP-DL の層と照合」で「一致した出力までの区間」に切り替え、畳み込みを含む範囲で比べる。以前の記録からも同じ区間を取り出せる。

```sh
python3 "$v" show "$dir/profile" --ranges-csv "$dir/ranges.csv"
```

両側で出力が一意に一致し、ほかの一意の候補と実行順が逆転しない位置で区切る。連続する活性化関数はまとめる。たとえば ESP-DL が 2 本の畳み込みに続けて 2 本の Swish を実行した場合、その 4 層をまとめて Nomi の 2 演算と比べる。最後に残った処理はモデルの最終出力までの 1 区間に含める。

`first` と `last` は両端を含む。両側とも代表回の演算ごとの時間を一度ずつ集計し、演算の外側の時間は除く。区間は時間差の調査候補で、同じ計算範囲である保証はない。分岐やデータの再配置がある場合は、前後の区間や元の `reference.csv` も確認する。

### 連続した入力で時系列モデルの履歴を検査する

ESP-DL の `StreamingCache` は過去のフレームを次の推論に渡す。同じ入力を何度も流すと状態が進むので、独立した入力の `verify_profile.py run` と区別する。上でビルドした両ファームと、固定した ESP-DL の公式チュートリアルを使う。

```sh
t="$espdl/examples/tutorial/how_to_deploy_streaming_model/test_streaming_model/main/models/esp32$chip"
python3 tools/profile_sequence.py "$chip" "$t/streaming_model.espdl" "$nomi" "$b/sequence" \
  --reference-image "$ref" --batch-model "$t/model.espdl" --chunks 16 --rounds 3
```

既定の入力は再現可能な乱数列。上の例では 1 回に 3 フレーム × 16 チャネルの INT8 を渡す。実データなら `--input` にモデルのバイト順で 16 回分を連結した 768 B のファイルを指定する。状態は各系列の先頭だけでリセットする。初回の系列、通常計測 3 周、演算別計測 3 周のすべてで各回の出力を検査する。両コア設定で Nomi の各演算の出力をホストと照合し、各キャッシュの履歴を ESP-DL と照合する。さらに `--batch-model` を指定すると、24 フレーム分が揃った時点から毎回、直近 24 フレームを通常版でホスト実行した結果とも照合する。この例では 9 窓になる。

- `steps.csv` で更新ごとの中央値と、入力コピーを含めた時間を確認する。系列のリセットは計測外。
- `operators.csv` には計測合計が中央値に最も近い回の演算時間と、別の検証走行による出力の SHA-256 が残る。
- `sequence.json` は全照合の成功時だけ保存する。同じコマンドに `--recheck` を加えると、UART ログと入力・モデル・ビルドの一致を調べ、ホストで全ステップを再実行して CSV と JSON を検査する。ESP-EMU は起動しない。

アプリでは `nomi_i8_is_stateful` が 1 を返すパックごとに、系列が異なる場合は別々のゼロ初期化済みアリーナを使う。次の呼び出しでは入力範囲だけを更新する。欠落、推論失敗、系列の切り替え時には `nomi_i8_reset_state` を呼んでから再開する。Rust では `Model::is_stateful` と `Model::reset_state` が対応する。ホストでは `nomi-host run-quant-sequence MODEL.q8 INPUT.bin OUTPUT.bin` が各回の出力を順に連結する。画像を行単位で読み込む `--plan stream` と時系列の状態保持は独立の機能で、この検証には `full` と `small` を使える。

#### 繰り返し推論で計画を再利用する

短い推論では毎回の演算列の読み取りが目立つ。上の計測を対照に、同じファームで初回だけ演算を展開する場合を比べられる。

```sh
python3 tools/profile_sequence.py "$chip" "$t/streaming_model.espdl" "$nomi" "$b/prepared" \
  --reference-image "$ref" --batch-model "$t/model.espdl" --chunks 16 --rounds 3 \
  --prepared --baseline "$b/sequence"
```

`--prepared` では Nomi だけが PSRAM に演算列を保持する。時間の計測と演算ごとの出力照合で同じ展開済み計画を使う。追加バイト数はアリーナと別に記録し、準備時間には必要量の計算、確保、展開を含める。`--baseline` は通常版の UART、CSV、JSON を同じ入力・両ファームのハッシュ・ホストの期待値で再検査する。両方を再検査するには上のコマンドに `--recheck` を付ける。

回収までの更新回数は、準備時間を 1 回あたりの推論時間の中央値の差で割り、切り上げた推定値。入力コピー、履歴の初期化、計測用フックは推論時間から除く。差がゼロ以下なら回収できない。短い系列やメモリに余裕のない場合は通常版を使える。

Rust は `Model::operation_count` 個の `Op::EMPTY` を用意して `Model::prepare` に渡す。ESP-IDF は [nomi.h](../esp-idf/include/nomi.h) の `nomi_i8_plan_size` で必要量を調べ、16 バイト境界の領域を `nomi_i8_plan_init` に渡す。成功後は `nomi_i8_run_plan` または `nomi_i8_run_plan_dual` を繰り返し呼べる。元のパックと展開先は最後の推論が完了するまで移動・変更・解放しない。展開先はビルド固有で、永続化しない。複数の系列で共有できるのはパックと展開済み計画で、アリーナは系列ごとに分ける。

### 話者照合を公式 WAV から再現する

共通ファームを `chip=p4` で用意する。[前処理専用のテスト](../tests/speaker_input) は同じ ESP-DL の `SpeakerVerification` をそのままビルドして、メルフィルタバンク、平均の減算、INT16 量子化を実行する。テスト用の呼び出し元だけに `-fno-access-control` を指定して非公開の入力を取り出す。下の例では、分散を求める途中の二乗が両側で一致することも検証する。

```sh
mkdir -p "$b/wav"
idf.py -C tests/speaker_input -B "$b/wav" -D IDF_TARGET=esp32p4 \
  -D SDKCONFIG="$b/wav/sdkconfig" -D NOMI_CATALOG_ESPDL="$espdl" build merge-bin

seconds=3                        # または 6
sample=a                         # a, b, c
sv="$espdl/models/speaker_verification/models/p4/sv_tdnn_tiny_${seconds}s.espdl"
wav="$espdl/examples/speaker_verification/main/audio_${sample}.wav"
dir="$b/speaker-$sample-${seconds}s"
python3 tools/prepare_profile_audio.py "$espdl" "$b/wav/merged-binary.bin" \
  "$wav" "$dir" --seconds "$seconds"
python3 "$v" run p4 "$sv" "$nomi" "$dir/profile" --input "$dir/input.i16" \
  --reference-image "$ref" --cores 2 --rounds 3 --require-match 8 13
python3 "$v" show "$dir/profile" --require-match 0 0 --require-match 8 13
python3 "$v" html "$dir/profile" --output "$dir/profile.html"
```

`audio.json` に前処理だけの 3 回の時間、入力と埋め込みの SHA-256 を残す。`input.i16` は 3 秒で 48,000 B、6 秒で 96,000 B。モデルの 512 B の生出力までを比較し、録音、ファイル読み込み、特徴抽出、埋め込みの正規化、話者間の類似度計算を推論時間に含めない。公式の 3 ファイルは [固定のハッシュ](../tests/fixtures/speaker_profiles.json) も検査する。手元の 16 kHz・モノラル・符号付き 16 ビット PCM の WAV を使う場合、`audio.log` に音声の特徴量がそのまま含まれるので、入力と同様に扱う。

P4 の話者照合モデルでは、INT8 の各フレームを必要なときだけ INT16 に広げて集計する。
Nomi の `Wide.FrameMean` は ESP-DL の 9 番と 10 番の平均、13 番の二乗平均に対応する。
平均との差を INT16 に飽和させ、二乗した値をフレームごとに偶数丸めしてから合計する。
幅を広げた系列、中間の差、丸めた二乗は、この先の演算や外部出力が必要とするときだけ保存する。
この演算を含むパックは対応するファームウェアと組み合わせる。

両モデルの `full` と `small` では、平均の出力を比べる指定は `--require-match 6 9 --require-match 7 10`、
二乗平均は `--require-match 8 13`、結合後は `--require-match 14 18`。
結合は 2 回のコピーに分かれる。変換器の更新後は演算番号と出力の長さを確認する。
同じ入力で省メモリ配置も試す場合は次のようにする。両方式が同一のパックになる場合もある。

```sh
python3 "$v" run p4 "$sv" "$nomi" "$dir/small" --plan small --input "$dir/input.i16" \
  --reference-image "$ref" --cores 2 --rounds 3 --require-match 8 13
python3 "$v" compare "$dir/profile" "$dir/small" --allow-plan-change
python3 "$v" choose "$dir/profile" "$dir/small" --max-arena-bytes 2000000
python3 "$v" html "$dir/small" --baseline "$dir/profile" --allow-plan-change --output "$dir/small.html"
```

### P4 で WAV から埋め込みまでを比べる

上で設定した `b`、`sv`、`wav`、`seconds` を使う。実行するパックはホストでコンパイルするか、同じモデルを `tune` で選んだ `selected/model.q8` を使う。入力をアリーナに置く `full` と `small` に対応する。

```sh
mkdir -p "$b/pipeline"
idf.py -C tests/speaker_input -B "$b/pipeline" -D IDF_TARGET=esp32p4 \
  -D SDKCONFIG="$b/pipeline/sdkconfig" -D NOMI_CATALOG_ESPDL="$espdl" \
  -D NOMI_SPEAKER_PIPELINE=ON build merge-bin
pack="$b/speaker-${seconds}s.q8"
target/release/nomi-host compile-espdl-small p4 "$sv" "$pack"
python3 tools/prepare_profile_audio.py "$espdl" "$b/pipeline/merged-binary.bin" \
  "$wav" "$dir/pipeline" --seconds "$seconds" --compare-pack "$pack"
```

同じファームに二つの経路を入れ、メモリ上の WAV のデコードから 512 B の埋め込みまで連続して測る。ESP-DL は公式の前処理とマルチコア推論を使う。Nomi は ESP-DL のフィルタバンクを 2 個用意し、フレームの処理とメル帯域ごとの平均値の減算を 2 コアで分担する。末尾の全サンプルがゼロ埋めのフレームは 1 回だけ計算する。どちらも起動、モデルの準備、ハッシュ計算、埋め込みの正規化、類似度の計算は含めない。

`audio.json` の `pipeline` に初回を除く 3 回の前処理・推論・合計時間をマイクロ秒単位で記録する。各欄の中央値は独立に求める。初回を含む全埋め込みと、別の検証走行での入力テンソルを照合する。公式 WAV は保存済みの正解も使う。リンク時に Rust の静的ライブラリ内の数学関数が ESP-IDF の関数より先に選ばれると、両経路の特徴量が同じようにずれる場合がある。IDF コンポーネントは C/C++ の数学関数を先に解決する。

同じ `prepare_profile_audio.py` コマンドに `--recheck` を足すと、再シミュレーションを省いて `audio.log` を読み直せる。`input.i16`、`audio.json`、指定した WAV、モデル、ファームウェアを照合し、結果は上書きしない。通し計測では `--compare-pack` と同じ ESP-EMU 実行ファイルも指定する。

アプリからは [nomi_speaker.hpp](../esp-idf/include/nomi_speaker.hpp) の `nomi::SpeakerInput::prepare` に、16 kHz モノラルの PCM16、パックの入力指数、互いに重ならない作業領域と出力を渡す。`CONFIG_NOMI_DUAL_CORE=y` と `REQUIRES esp-idf esp-dl` が必要。`SpeakerInput` は同時に処理する音声ごとに用意する。[計測用の実装](../tests/speaker_input/main/pipeline.cpp) は推論開始まで空いているアリーナの一部を作業領域に使い、同じワーカーで推論する。

### 連続音声の重なった区間を再利用する

3 秒窓なら 6 秒以上、6 秒窓なら 9 秒以上の WAV を用意する。公式例の `audio_a.wav` と `audio_b.wav` はどちらの窓でも使える。

```sh
python3 tools/prepare_profile_audio.py "$espdl" "$b/pipeline/merged-binary.bin" \
  "$wav" "$dir/windows" --seconds "$seconds" --compare-pack "$pack" --stream
```

`audio.json` の `windows` に、10・100・1,000 ms 刻みで各 4 窓の PCM、特徴量、埋め込みの SHA-256 と時間が残る。ESP-DL で各窓を個別に計算し、全窓を処理する Nomi と再利用する Nomi の両方で特徴量と 512 バイトの埋め込みを照合する。計測範囲はデコード済み PCM の受け取りから埋め込みまで。初回は全窓が必要なので、追加後 3 窓の中央値と分けて表示する。連続処理するなら合計時間を入力間隔と比較する。`--recheck` で窓の位置と記録を再検査できる。

アプリでは `SpeakerInput` と専用の FP32 領域を `SpeakerStream` より長く保持する。この領域は 3 秒なら 24,000 要素（96,000 B）、6 秒なら 48,000 要素（192,000 B）で、推論アリーナと共有できない。下の例では `features` がその領域、`input` がパックの INT16 入力領域。出力は次の推論までに読み取る。

```cpp
nomi::SpeakerStream stream(frontend, features);
auto infer = [&](std::span<const int16_t> samples) -> esp_err_t {
    ESP_RETURN_ON_ERROR(stream.push(worker, samples, info.input_exponent, input),
                        "speaker", "PCM preprocessing failed");
    return nomi_i8_run_dual(worker, pack, bytes, arena, info.arena_bytes, nullptr)
               ? ESP_FAIL : ESP_OK;
};
```

初回は 48,000 または 96,000 サンプルを渡す。その後は、新たに届いた 160 の倍数のサンプルだけを 1 窓分まで渡す。例のマクロには `esp_check.h` を使う。音声が途切れたときや処理が失敗したときは `stream.reset()` し、全窓から再開する。末尾でゼロを補った 2 フレームは毎回計算し直し、全フレームを元の順に加算して平均を引く。

## 単一の演算にすべての入力値を通す

話者照合の分散計算では、最終的な 512 バイトが一致していても、途中の二乗が 1 だけずれることがある。たとえば `8194 × 8194 / 65536` は最後に一度だけ丸めれば 1025 だが、積を先に FP32 にすると 1024 に丸められる。次のコマンドでこの層だけを取り出し、符号付き INT16 の 65,536 値すべてを検査できる。

```sh
python3 "$v" sweep p4 "$sv" "$nomi" "$dir/square-all" --op 12
```

`sweep` は `Lut`、`Tensor.Clip`、`Wide.Requant`、`Wide.Lookup`、両入力が同じテンソルを指す `Wide.Binary` の二乗に対応する。対象の入力領域に INT8 なら 256 要素、INT16 なら 65,536 要素以上が必要。最小値から順に並べ、残りには同じ列を繰り返す。入力範囲と出力範囲が重なる場合は拒否する。小メモリ版の話者照合では `--plan small --op 11` を使う。

INT8 の `Lut` では、ReLU、符号付き入力順に並べた256バイトの表、4列をまとめて格納した表のいずれも、−128 から 127 の順に期待値を復元する。たとえば S3 用のファームをビルドした状態で次を実行すると、YOLO11n 320 の変換表を1コアと2コアで検査できる。

```sh
yolo="$espdl/models/coco_detect/models/s3/coco_detect_yolo11n_320_s8_v1.espdl"
python3 "$v" sweep s3 "$yolo" "$nomi" "$b/lut-all" --op 12 --cores both
```

`PRelu` は 256 画素以上あれば、各チャンネルに −128 から 127 までの全値を渡せる。隣り合うチャンネルでは入力値を 1 ずつずらし、モデル内の傾き、正負で異なるシフト、丸め、飽和を検査する。たとえば `human_face_feat_mfn_s8_v1.espdl` の `--op 5` は 128 チャンネル、`--op 34` は 256 チャンネルを検査する。

`Transformer.Rotary` と `Transformer.RotaryKeys` では実部と虚部を組にして、符号付き 8 ビットの全 65,536 組を渡す。実際の位置ごとの係数とシフトを使い、それぞれの結果を飽和まで検査する。全係数それぞれについて全組を走査する検査ではない。P4 の LT-DETRv2 512 では `--op 23` と `--op 225` で 14 ビットと 15 ビットの右シフトを検査できる。`--op 24` と `--op 226` はキーを 16 行ずつ転置した配置にも対応し、端数の行を含めて比較する。差があれば転置前の行とチャンネル、入力の組が分かる。

独立した Python の整数計算とホストのバイト列を比較し、さらに各コア設定の Nomi ファームを検査する。ホストでずれた場合は入力値と期待値、実際の値を表示する。結果は `sweep.json` と `nomi.log` に残る。差し替えた中間値に対する検査なので、ESP-DL とのモデル全体の照合や速度集計からは分離している。

## 最初に見る演算を決める

`show` 末尾の `#N` はコンパイル後の 0 始まりの番号。次の例では、S3 の MobileNetV2 で入力による時間の差を調べ、52 番の演算を再生する。写真の準備には Pillow と NumPy が必要。

```sh
mobile="$espdl/models/imagenet_cls/models/$chip/imagenet_cls_mobilenetv2_s8_v1.espdl"
python3 tools/prepare_profile_photo.py "$mobile" \
  "$espdl/examples/mobilenetv2_cls/main/cat.jpg" "$b/cat.i8"
python3 "$v" run "$chip" "$mobile" "$nomi" "$b/photo" \
  --reference-image "$ref" --input "$b/cat.i8" --cores 2 --check-ops
for input in fixed zeros random edges; do
  python3 "$v" run "$chip" "$mobile" "$nomi" "$b/$input" \
    --reference-image "$ref" --pattern "$input" --cores 2 --check-ops
done
python3 "$v" inputs "$b"/{photo,fixed,zeros,random,edges}
python3 "$v" run "$chip" "$mobile" "$nomi" "$b/op52" \
  --pattern zeros --cores 2 --check-ops --op 52
```

`inputs` はファーム、パック、コア数などを揃え、入力ごとの演算時間の中央値の差が大きい順に表示する。範囲が重なる場合はその旨も示す。番号は変換方法で変わるので、実際のレポートに合わせて選ぶ。

`--input` は量子化済みの生データを受け取る。INT16 はリトルエンディアン。[写真変換](../tools/prepare_profile_photo.py) は既知のモデルをハッシュで識別し、対応するサイズ、色順、正規化、丸め規則で量子化する。必要なら `--crop LEFT TOP RIGHT BOTTOM` でリサイズ前の領域を指定できる。座標は元画像の左上が原点で、右端と下端は含めない。デコードやリサイズはホストで行う。実機のカメラ処理や検出精度は対象外。

`--op` はホストで直前まで実行し、アリーナを復元して指定の演算を同じ配置で実行する。元の演算の書き込み結果とも照合する。入力の準備時間にはアリーナ全体の復元が入る。単体時間には呼び出しや同期も含む。前後の演算によるキャッシュ状態は再現しない。`ReadInput` 自体の単独実行と、モデル全体用の `--reference-image`、`--expected` の併用には対応しない。

### 演算内で繰り返し実行される命令を調べる

演算の中でどこに時間がかかるかを調べるには、`--op` と `--cores 1` または `--cores 2` に、計測したファームと同じビルドの ELF を指定する。

```sh
python3 "$v" run "$chip" "$mobile" "$nomi" "$b/pc52" \
  --pattern zeros --cores 2 --op 52 --pc-elf "$b/nomi/nomi_catalog.elf"
```

通常の計測と出力照合を保存した後、同じ入力を別の ESP-EMU プロセスで再生する。ELF のハッシュ、実行環境、最終出力と演算の出力を再検査する。追加の再生で測った時間は集計に入らない。

- `pc.csv` の `retained_samples` は ESP-EMU が出力した上位の命令アドレスについて、関数ごとに合計したサンプル数。`peak_pc` はその関数で最もサンプルが多かったアドレス。P4 なら `riscv32-esp-elf-objdump -d`、S3 なら `xtensa-esp32s3-elf-objdump -d` で同じ ELF を逆アセンブルして照らし合わせる。
- `pc-trace.json` はタスク切り替えと命令アドレスの記録。`pc.json` に ELF の SHA-256 とサンプリング間隔、`pc.log` に追加の再生ログを残す。

起動処理、待機、入力コピー、ハッシュ計算も含まれ、出力されない命令アドレスもある。サンプル数から推論時間の割合は求められない。`--pc-period` の既定値は 3（1 tick は 256 サイクル）。周期的なループでは 5 や 7 に変えて、同じ箇所が候補に残るか確認する。採用判断には通常計測の `clean` を使う。

## 変更前後を比べる

カーネルを変更したらホストと Nomi ファームを再ビルドし、先ほどと同じ条件で計測する。

```sh
cargo build --release --locked -p nomi-host
idf.py -C tests/catalog -B "$b/nomi" build merge-bin
python3 "$v" run "$chip" "$model" "$nomi" "$b/after" \
  --reference-image "$ref" --check-ops
python3 "$v" compare "$b/before" "$b/after" --require-new-firmware --max-regression-pct 0
python3 "$v" html "$b/after" --baseline "$b/before" --output "$b/changes.html"
```

比較では入力、モデル、出力、回数、コア構成、エミュレータ、ターゲット設定を照合する。`--require-new-firmware` は Nomi ファームの SHA-256 が同一なら失敗する。カーネルの変更後に、古い結合済みバイナリを再計測してしまうのを防げる。ホスト側の変換だけを変更した場合はこの指定を外す。

### 単体再生の短縮が推論全体に何 ms 効くか

`impact` は単体再生の前後と、変更前の通し測定を結び付ける。例では同一モデルの演算 0 と 1 を調べる。`old_fw` には変更前の結合済みファームのパスを設定する。通し測定と同じ入力、コア構成、回数、プランを使う。

```sh
for i in 0 1; do
  python3 "$v" run "$chip" "$model" "$old_fw" "$b/old-$i" --op "$i" --check-ops
  python3 "$v" run "$chip" "$model" "$nomi" "$b/new-$i" --op "$i" --check-ops
done
python3 "$v" impact "$b/before" --cores 2 \
  --pair "$b/old-0" "$b/new-0" --pair "$b/old-1" "$b/new-1" \
  --candidate "$b/after" --csv "$b/impact.csv"
```

各演算の短縮見込みは、変更前の推論時間の中央値に「計測フレーム内での時間の割合」と「単体再生での短縮率」を掛けた値。たとえば 100 ms のうち 2% を占める演算を 10 倍に高速化すると、全体で見込める短縮は 1.8 ms。遅くなった演算も含め、指定した番号だけを合算する。同じ形の別の演算へは外挿しない。未測定の欄は CSV で空欄になる。

変更後の通し測定がまだなければ `--candidate` を省くと、未測定で時間を使っている層が分かる。指定すると通しの実測と予測の差、単体再生していない層で増減の大きかった時間を表示する。単体再生には呼び出しの費用も含まれる。採用の判断には通しの実測を使う。

すべて `--check-ops` 付きで計測し、UART ログを含むディレクトリを指定する。元のパック、元の入力、演算番号と属性、出力ハッシュ、変更前後それぞれのファームを照合する。重複した番号、別の試作ファームとの混在、演算順が変わるプラン、協調実行や入力ストリーミングは対象外。

### パックの配置も変わる場合

同一パックなら個々の演算の増減も表示する。変換方式が違う場合は意図を確認して `--allow-plan-change` を指定する。パックが異なるモデル全体の比較では、入力込みの時間と種類別の差を見る。単体再生でフィルターの配置を変更した場合は、元の入力、演算番号、正規化した演算の属性、実行直前のアリーナ全体と出力が一致したときだけ、復元時間を除いた実行時間を比べられる。`--max-regression-pct` は一つでも指定率を超えて遅くなれば非ゼロで終了する。小さな変動を改善と解釈する前に範囲と反復回数も確認する。

Attention の単体再生では、K や V を SIMD 向けに並べ替えると、同じ計算でも実行直前のメモリの SHA-256 が変わる。`run --op` は実際の入力に加えて、K と V をトークン順に戻したアリーナ全体と、パラメータ領域全体の SHA-256 を `isolated.attention` に記録する。INT8 の K は16トークン未満の末尾を元の順序で残し、V は INT8 なら16チャネル、INT16 なら8チャネルごとに並びを復元する。

```sh
python3 "$v" compare "$b/row-order" "$b/blocked" --allow-plan-change
```

配置が異なるときは、両側の記録で元の入力、演算番号、属性、トークン順のアリーナ、パラメータ、出力がすべて一致した場合に限って比較できる。ほかの領域が1バイトでも異なる場合や、片方の記録に復元後のハッシュがない場合は比較を止める。単体の時間には、前段で V を転置する時間は含まれない。転置のコストも含めた効果はモデル全体で確認する。

INT8 の変換表の配置を変えたときは `Lut`、または変換表を組み込んだ同種の `Conv`、`AlignedConv`、`JoinedPointwise` を単体比較できる。`isolated.lookup_sha256` は、その入力で使わなかった値も含めた全256個の変換結果と、組み込んだ層の重み、バイアス、シフトの全バイトを照合する。S3 の積和の上限値も含む。別の列にあるほかの層の表は対象外。表の配置が違う場合は両方の記録にこのハッシュが必要で、入出力の位置が変わった場合も比較を止める。

INT8 の `Conv` と `AlignedConv` の間で単体比較をする場合は、グループ数 1 で活性化の変換表がない層が対象になる。採取時に余分な入力タップと出力チャンネルの重みがすべてゼロであることを調べ、有効な重み・バイアス・シフトの SHA-256 を `isolated.conv_sha256` に記録する。比較には両側の記録と丸め方式の一致が必要。古い記録でも同一パック同士なら引き続き比べられる。

たとえば P4 の INT16 RGB 畳み込みでは、3×3×3 の入力窓にゼロを5個足し、8出力ずつまとめて計算する。単体比較では `Wide.PackedConv3x3` のフィルターが1出力あたり64バイトで、その直後にバイアスとシフトが順に並ぶことを検査する。この配置だけを元の54バイトのフィルターに換算する。フィルター先頭位置や入出力の位置が違う場合は比較を止める。有効な積和数には埋めたゼロを含めない。

## メモリの上限から構成を選び、計測したパックを書き出す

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
- `--max-arena-bytes` 以下の候補がなく、既定の候補に `small` があるときは、指定した容量で行方向の分割を試す。明示的に候補を絞る場合は `--plans budget --max-arena-bytes 7864320` のように指定する。長い推論では `tune` でも `--cooperative` を使える。
- 作業領域がチップの PSRAM 容量を超える候補、パックがモデル用パーティションに入らない候補は起動せず、`selection.json` の `not_measured` にサイズと理由を残す。利用者指定の上限だけを超える候補は従来通り比較のために計測する。
- `--reference-image` を付けると入力ごとに先頭の候補で ESP-DL を実行し、残りの候補にも同じ入出力の SHA-256 を要求する。参照実行のあるプランを `reference_plan` に記録する。
- `--holdout` には量子化済みの入力ファイルを複数渡せる。カタログの固定入力と登録済みの写真・音声で `full` を計測済みなら、`--reuse-full` に固定入力、続いて採点用入力と同じ順で記録ディレクトリを渡す。元のログ、ビルド、計測条件、入出力を再検査する。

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

コンパイラの配置表も [verify_arena.py](../tools/verify_arena.py) で直接検査できる。ピーク時に生きている領域を大きい順に表示し、予約範囲の重なり、ビュー、寿命、領域再利用を検査する。Quint の導入は不要。

```sh
target/release/nomi-host compile-budget target/fixtures/yolo11n_320.onnx \
  "$b/yolo.nomi" 8388608 --arena-report "$b/arena.json"
python3 tools/verify_arena.py "$b/arena.json" --max-arena-bytes 8388608
```

## モデルなしで ESP の FP32 演算を検証する

[`tests/fp32`](../tests/fp32) は SD カードもモデルも使わず、最初に値がずれた演算名、ケース番号、要素番号、期待値と実際の FP32 ビット列を表示する。ESP-IDF 5.5.2 の環境で実行する。S3 は Rust の `+esp`、P4 は `riscv32imafc-unknown-none-elf` が必要になる。

```sh
cargo test --locked --manifest-path tests/fp32/Cargo.toml
for chip in esp32s3 esp32p4
do
  b="$PWD/target/fp32-$chip"
  idf.py -C tests/fp32 -B "$b" -D IDF_TARGET="$chip" -D SDKCONFIG="$b/sdkconfig" build merge-bin || exit 1
  python3 tools/check_qemu.py "$b" --esp-emu esp-emu --chip "$chip" --marker 'nomi: FP32 checks PASS' || exit 1
done
```

両チップで、キー数、物理ストライド、スケールを変えた 350 通りの Attention を通常の実装と照合する。射影はチャンネル数 1〜35、重みの開始位置 4 通り、処理単位 1〜4 個で結果と書き込み範囲を検査する。S3 は積と加算を個別に丸める経路と融合する経路の両方で計 1,120 件、P4 は個別に丸める経路で 560 件を実行する。

S3 では行の正規化 65,885 要素と指数関数の内部で使う除算 262,144 件も通常の除算と比較する。ケースは固定シードで再現できる。ホスト上の `cargo test` は Attention の入力と参照計算を確認する。ターゲット固有の命令は上のループで検査する。

3×3 畳み込みは両チップで 377 条件を検査する。ストライド 1 と 2、グループ分割、上下左右の端、全体実行と 1 行ずつの実行を含む。出力の前後にも検査値を置き、スカラー参照と FP32 のビット列が一致し、書き込み範囲を越えないことを確かめる。対象外の形状は従来の経路を使う。

## SD 上のモデルを工程別に比較する

SD から重みを読みながら言語モデルで生成する場合は、[生成の計測と全ロジットの照合](llm-profile.ja.md)を使う。最初のトークンまでの時間、次のトークンからの生成時間、照合を除いた推論合計を比較できる。

Depth Anything などの SD 版には[専用のファームウェア](../examples/model-sd/README.md#profile)を使う。`NOMI_MODEL_IO_PROFILE=ON` でビルドし、モデル、入力、ホストの期待出力を同じディレクトリに用意する。

```sh
python3 tools/bench_model_sd.py depth target/depth esp32p4 target/models/build-esp32p4 \
  --cores 2 --rounds 3 --capture target/depth-before > target/depth-before.json
python3 tools/profile_sd.py target/depth-before
```

中断したら同じコマンドで再開できる。完了した各回の UART ログを再解析し、実際の出力ファイルをホストの期待値と照合する。変更版は `--capture target/depth-after` と別の JSON 出力先で計測する。

タイムアウト、ウォッチドッグ警告、出力の不一致などで失敗した回は、試行ごとに `failed-round-<回>-<コア数>c-*` に残る。`failure.json` に失敗理由と保存ファイルの SHA-256 がある。UART は `guest.log`、実行コマンドの標準エラーは `runner.log`、出力は `guest.bin` で、取得できたものだけを保存する。再開時は失敗した回を再実行し、検証に通った `round-*` だけを集計する。ホストの電源断などで保存処理自体が止まった場合も、未完了の回は再利用しない。

```sh
python3 tools/profile_sd.py target/depth-after --baseline target/depth-before \
  --cores 2 --max-regression-pct 2 --csv target/depth-change.csv \
  --html target/depth-change.html
```

- HTML はオフラインで開ける。工程を押して I/O 以外、工程内の I/O、工程全体、全工程のファイル I/O のいずれかを選ぶと、仮定した倍率での全体の短縮見込みを試算できる。たとえば FFN の計算を速くした場合と、SD の転送を速くした場合の効果を比べられる。起動ごとの実測値、読み書きしたバイト数、ファイルの SHA-256 も表示する。
- 計測中の再起動やタスクウォッチドッグの警告は失敗として扱う。記録ディレクトリを読み直す場合も、正しい出力が残っていてもこれらの警告を含む回は採用しない。
- `Δwall` は工程全体、`Δfile` はファイルの読み書き、`Δoutside` は残り時間の増減を示す。正の値は時間の増加。待ち時間や転置も `outside` に含まれる。表の単位は ms、CSV は µs。片方だけにある工程の差分は空欄になる。
- 速度の判定には起動ごとの経過時間の中央値を使う。工程の内訳は、変更前後それぞれで中央値に最も近い1回を選ぶ。`--max-heap-bytes` は比較対象のコア数で計測した変更版の全回を検査する。対象は Rust の生存中の割り当てで、RTOS スタックは含まない。
- 入力、キャッシュ、ホスト出力、チップ、エミュレータ、SDK 設定、モデルのビルドオプションを揃える。モデルの格納形式を変えた比較だけは `--allow-model-change` でアーカイブの違いを明示する。JSON 単体を指定した場合は集計値を検査できる。ログと出力まで再検証するには記録ディレクトリを指定する。

### 画像の保存にかかる時間と再利用の効果

[FastSAM-s の例](../models/README.md#fastsam-s) で同じ画像、同じ点を使って
RGB から直接応答、指示なしで保存、保存済み画像から応答の 3 条件を作成する。
同じファームで計測した記録ディレクトリを渡す。

```sh
d=target/sam-run
for name in direct encode replay; do
  dir="$d/$name"
  if [ "$name" = direct ]; then dir="$d"; fi
  python3 tools/bench_model_sd.py sam "$dir" esp32s3 target/models/build-esp32s3 \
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
  python3 tools/bench_model_sd.py promptsam "$d/clicks-$bytes" esp32s3 target/models/build-esp32s3 \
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

## 複数モデルの順位

```sh
python3 "$v" catalog "$chip" "$espdl" "$nomi" "$b/catalog" \
  --cores 2 --rounds 1 --reference-image "$ref" --check-ops --timeout 3600
python3 "$v" rank "$b/catalog" --top 8
python3 "$v" html "$b/catalog" "$b/photo" "$b/op52" --output "$b/index.html"
```

`catalog` は固定入力でカタログを順次実行する。`--filter human_face_detect` などでパスを絞れる。`--jobs` は並行するシミュレータの数。`--timeout` は各ファームの実行を待つホスト側の秒数。大きなモデルの全演算照合には時間がかかる。中断時は同じ引数で**出力先だけ新しく**し、`--reuse-from "$b/catalog"` を加える。完了済みのログ・バイナリのハッシュ・実行条件が一致した計測をコピーする。互換性がないものは失敗として記録する。

`summary.csv` に成功、失敗した段階と原因、未対応を残す。`rank` と HTML は元の検証済みレポートから再集計する。各モデルの重みは同じで、使わない演算は 0% とする。たとえば平均 30% を占める処理だけが 2 倍速になれば、他の費用が一定の場合の短縮幅は平均 15%。これは優先順位を決めるための試算。1 回の計測は候補探しに使い、採用前に複数入力で反復し直す。

別のビルドで同じカタログを `"$b/catalog-next"` に記録した場合は、次のように比較する。

```sh
python3 "$v" compare "$b/catalog" "$b/catalog-next" --allow-plan-change --top 8
python3 "$v" html "$b/catalog-next" "$b/after" \
  --baseline "$b/catalog" "$b/before" --allow-plan-change --output "$b/compare.html"
```

HTML では先頭から順に比較元と対応づける。モデルを増減率順に並べ、アリーナ、パック、ワーカーの空きスタックの差も確認できる。パックが一つでも変わると、そのカタログの変更前後は全件を入力込みで比較する。ESP-DL との速度比は、同じ入力方式の通常実行どうしで計算する。

`inventory.json` は実行開始時の対象一覧。中断した行が欠けていれば未完了と表示する。比較は両方が完了し、成功したモデルの集合と、元からそのプランに未対応のモデルの集合がそれぞれ一致する場合に限る。失敗したモデルを黙って除外しない。時間やメモリは CSV の数値を信用せず、各ディレクトリの JSON と UART ログを再照合して取得する。

## 実入力と合成入力をまとめて検証する

固定カタログはチップ別に 52 件ある。各画像モデルには [写真入力と ESP-DL 出力の SHA-256](../tests/fixtures/int8_photos.json) を 1 組、話者照合の 3 秒用と 6 秒用には [WAV ごとの固定値](../tests/fixtures/speaker_profiles.json) を各 3 組用意した。合成入力を含めた全件比較は次の構成になる。

| チップ | モデル数 | 写真 | 音声 | 合成入力 4 種 | 比較件数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S3 | 22 | 22 | 0 | 88 | 110 |
| P4 | 30 | 28 | 6 | 120 | 154 |
| 合計 | 52 | 50 | 6 | 208 | 264 |

`matrix` は保存した計測を使って、入力の欠落と速度目標を別々に判定する。たとえば P4 の話者照合だけなら、3 秒用と 6 秒用にそれぞれ公式 WAV 3 本と合成入力 4 種を用意し、同じビルドで合計 14 件を実行する。

```sh
python3 "$v" matrix "$b/speaker-runs" --filter sv_tdnn_tiny \
  --csv "$b/speaker.csv" --html "$b/speaker.html"
```

`--html` で入力別の時間を比べられる。上部のリンクから、全入力のうち ESP-DL に対する速度比が最も低い入力を開ける。`--baseline` と比べて遅くなった入力があれば、増加率が最大の入力を優先する。モデルを選び、写真、音声、合成入力のボタンを切り替えると演算の内訳も切り替わる。演算別の時間に差があれば、固定入力との中央値の差が最も大きい演算にリンクから移動できる。モデル一覧の時間と速度比は実入力だけで集計し、複数の音声はモデルごとに幾何平均を取る。

- `--filter` は固定カタログのパスの部分一致。`--chip s3` または `--chip p4` も使える。指定しないと両チップの全件が必要。
- 各ディレクトリ以下の `report.json` を読み、Nomi と ESP-DL の両方の UART ログを再解析する。`failure.json`、出力の不一致、入力の欠落や重複、同一チップ内の別ビルドの混入はエラー。別プランや別ビルドの計測は別ディレクトリで管理する。
- 全体推論を `--reference-image`、`--check-ops`、`--rounds 3` 以上で計測する。コアの設定も統一する。集計は既定で 2 コア。1 コアの記録があれば `matrix --cores 1` で集計できる。
- 入力の種別はモデルとテンソルの SHA-256 から特定する。写真と WAV は固定の入出力に照合し、合成入力の `fixed`、`random`、`edges`、`zeros` は入力を再生成して確かめる。`fixed` の出力は固定カタログにも照合する。
- 推論の中央値から ESP-DL の時間を Nomi の時間で割る。実入力について各モデル内で幾何平均を取り、さらにチップごとにモデルの幾何平均を取る。WAV が 3 本あるモデルも写真 1 枚のモデルも同じ重み。1 倍を超えたモデルだけを勝ちとする。合成入力の集計は別に表示する。
- `--min-speedup 1.20 --min-win-rate 0.90` を付けると、どちらかを下回るチップがあれば失敗する。両方とも実入力の推論区間が対象。入力転送込みの比率も別に表示する。検証済みで速度目標だけが未達なら、原因を調べられるように CSV を残す。既存 CSV は上書きしない。

CSV の `delta_vs_fixed_us` は同一モデルの固定入力に対する推論時間の差。正なら遅くなった。`hot_op` はその入力で最も時間がかかった演算、`moved_op` は固定入力から中央値の変化が最も大きい演算。変化がなければ空欄。`moved_ranges_overlap` が真なら両者の標本範囲が重なる。演算別の値は計測付き実行で得た調査用の値なので、採否は計測用フックを外した全体時間で決める。

### 実入力で改善の効果を見積もる

次の例では、演算の種類ごとに、その種類だけが 2 倍速くなったときの全体の速度比と勝数を試算する。

```sh
python3 "$v" matrix "$b/speaker-runs" --filter sv_tdnn_tiny \
  --estimate-op-speedup 2 --estimates-csv "$b/estimates.csv" --top 3
```

各実入力で、計測付き推論の総時間が中央値に最も近い回を 1 回選ぶ。その回で対象の演算が占める比率を `p`、指定した倍率を `f` とし、通常推論の実測速度比を `1 − p + p / f` で割る。残りの処理やメモリ転送の費用が変わらないと仮定した概算になる。実測と同じくモデル内、チップ内の順に幾何平均を取る。対象の演算がないモデルも、比率を 0 として集計に残す。

試算用 CSV は予想される全体の速度比 `estimated_speedup` の順に並ぶ。`example_directory` はその種類で単独の演算が最も大きな時間比率を占めた記録。`example_op` を `--op` に渡すと同じ演算を調べられる。試算は実測 CSV、速度目標や回帰の判定に影響しない。採用前には変更したファームで再計測する。

### 一括で変更前後を比べる

例えば P4 の顔検出 MSR で、ファームの更新によって時間が延びた入力がないかを調べる。

```sh
python3 "$v" matrix "$b/after" --baseline "$b/before" \
  --chip p4 --filter human_face_detect_msr --require-new-firmware \
  --max-regression-pct 2 --csv "$b/msr-change.csv"
```

両方の計測を独立に検証してから、モデルと入力の SHA-256 で対応づける。ESP-DL のファーム、シミュレータ、対象チップ、クロック、コア数、反復数、出力が一致することを確認する。`--require-new-firmware` は、古い Nomi ファームを両方に指定するミスを検出する。

通常は推論時間を比較する。パックやプランの変更を許す場合は `--allow-plan-change` を付ける。いずれかが変わったチップでは、全件とも入力の読み込みを含む時間で比較する。パックが変わった行では、演算番号を対応づけず、種類別の時間差を表示する。

上の例では合成入力を含む 1 件でも中央値が 2% を超えて延びると、CSV を保存してエラー終了する。2% は指定例。CSV の `change_us` は変更後から変更前を引いた値で、負の値が短縮を示す。`ranges_overlap` は反復の最小値から最大値までの範囲が重なることを表す。原因を調べるときは `changed_category` と `changed_op` で差の大きい種類と演算を特定し、`baseline_directory` と `directory` を `compare` に渡す。演算別の時間は別の計測回から取得するため、差の合計と通常推論の差は一致しない場合がある。

### 入力を作って同じ条件で測り直す

[一括実行スクリプト](../tools/run_profile_matrix.py) はチップごとに使う。上の共通ファームを S3 と P4 の両方で用意し、P4 では話者照合の前処理ファームもビルドする。画像の再作成には NumPy と Pillow が必要。入力は NumPy 2.4.2 と Pillow 12.1.1 で確認した。

```sh
bus="$PWD/target/bus.jpg"
curl -fL https://raw.githubusercontent.com/ultralytics/assets/f87be446817321d32d1b6c0d4fec6d0ae1792f71/im/bus.jpg -o "$bus"
echo "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63  $bus" | sha256sum -c -

for chip in s3 p4
do
  b="$PWD/target/profile-$chip"
  python3 tools/run_profile_matrix.py "$chip" "$espdl" "$b/runs" \
    --image "$b/nomi/merged-binary.bin" --reference-image "$b/espdl/merged-binary.bin" \
    --bus "$bus" --audio-image "$b/wav/merged-binary.bin" --jobs 2 || exit 1
done
python3 tools/verify_profile.py matrix target/profile-{s3,p4}/runs \
  --csv target/matrix.csv --shapes-csv target/shapes.csv --html target/matrix.html \
  --min-speedup 1.2 --min-win-rate 0.9
```

`shapes.csv` でチップを選び、`mean_share_pct` の大きい行から調べる。たとえば `56x56x32->32 s1x1` は 56×56、入力 32 チャンネル、出力 32 チャンネル、縦横ストライド 1 を表す。同じ形でも ReLU、活性化なし、コンパクトな表、4 列の共有表は別々の行になる。形状を復元できない演算では出力バイト数など、記録にある範囲の情報を表示する。

- `mean_share_pct` は実入力を使った計測のうち、演算別タイマーを有効にした代表フレームに占める割合。各モデル内で入力を平均し、その形が現れないモデルも 0 として全モデルを等しく重み付けする。推論の速度判定には引き続きタイマーを外した計測を使う。
- `calls` と `total_us` は代表フレームに含まれる呼び出しの単純合計。`macs_per_cycle` は畳み込みと Attention の論理積和数を、合計時間とゲスト CPU 周波数の積で割る。2 コア時は両コアの合計処理量を表す。タイマーで 0 µs となった呼び出しがあれば、件数を `zero_us_calls` に残して処理量の欄を空にする。
- `example_directory` には、その形を 1 回実行したときのフレーム内の割合が最も大きい入力の記録がある。`example_op` と `example_trial` から該当箇所を確認し、変更後に同じ入力で測り直す。

`matrix` はチップごとに全入力から最大のアリーナ、最大のパック、2 コア時の最小の空きスタックを探す。HTML 上部の各数値から該当モデルの入力を開ける。合成入力でのみスタックが減る場合も調べられる。

たとえば上のコマンドに `--min-worker-stack-bytes 512` を加えると、ワーカーの空きが 512 B 未満の入力が 1 件でもあれば、検査済みのデータと診断用のレポートを残してエラー終了する。`--max-arena-bytes` と `--max-pack-bytes` は個別の上限で、アプリ全体の RAM や Flash 使用量は含まない。これらの制約は比較時も変更版に適用する。モデルごとに上限を変えるには `--chip` と `--filter` で対象を絞る。

まず `--filter human_face_detect_msr` で 1 件を試せる。話者照合を含まない場合は `--audio-image` を省略できる。`--prepare-only` で推論の比較を始める前にモデルと入力を確認できる。話者照合の前処理だけはこの段階でも ESP-EMU で実行する。音声の特徴量は ESP-DL の公式 WAV から、画像は固定した bus.jpg または ESP-DL のサンプルから [変換手順](../tools/prepare_profile_photo.py) に沿って作る。画像は一部に切り出しを含む。同じテンソルを使う速度比較であり、検出精度や話者の識別率は評価しない。

すべての出力先に新しいディレクトリを指定する。中断した場合は新しい出力先で同じコマンドに `--reuse-from "$b/runs"` を追加する。完了している計測はバイナリ、入力、出力と UART ログを照合してコピーし、未完了の分を実行する。ファームなどが変わったときは再利用を外して再測定する。全件では時間がかかるので `--jobs` で同時実行数を調整する。表示する時間はシミュレータ内の経過時間で、並列実行の待ち時間を含まない。

ESP-DL と対にした計測で、Nomi の検証後にプロセスが中断すると `nomi.checkpoint` と `nomi.log` が残る。`run_profile_matrix.py` と `catalog` の `--reuse-from` はこの場合も使える。単体の `run` では出力先を変え、`--resume-from 中断した計測ディレクトリ` を付ける。ホストで再コンパイル・再推論し、入力や出力、ファーム、UART ログなどが一致した場合に ESP-DL だけを再実行する。途中の記録は集計に含めず、`failure.json` がある計測からは再開しない。

### モデルごとにプランとコア数を選ぶ

`--tune` では、各モデルの `full`、`small` と対応している場合の `stream` をコンパイルし、同じバイト列のパックをまとめる。既定では 1 コアと 2 コアを両方測る。`--cores 2` で絞り込める。`--plan` とは併用できない。

次の例は P4 の 6 秒の話者照合を対象に、作業領域を 2,000,000 バイトに制限する。2 コアのときはワーカーのスタックに最低 512 バイトの空きが必要になる。パック自体のサイズも制限する場合は `--max-pack-bytes` を追加する。これらは選択時の制約なので、比較のために上限を超える候補も測定する。

```sh
b="$PWD/target/profile-p4"
python3 tools/run_profile_matrix.py p4 "$espdl" "$b/plans" \
  --image "$b/nomi/merged-binary.bin" --reference-image "$b/espdl/merged-binary.bin" \
  --audio-image "$b/wav/merged-binary.bin" --filter sv_tdnn_tiny_6s --tune \
  --max-arena-bytes 2000000 --min-worker-stack-bytes 512 --max-regret-pct 5
```

固定した合成入力で、入力コピー込みの中央値が最小の候補を選ぶ。その後、選択に使わなかった写真または各 WAV 由来のテンソルで、同じ制約を満たす最速候補に対する遅れを調べる。音声から特徴量を作る時間は含まない。この例では、1 件でも遅れが 5% を超えたり、選択した候補が制約を外れたりすると、そのモデルを出力しない。全モデルで試すときは、新しい出力先を指定し、`--filter` と `--max-arena-bytes` を外して `--bus "$bus"` を追加する。前回の計測は `--reuse-from "$b/plans"` で照合して再利用できる。

同じビルドで `full` の一括計測を終えていれば、上のコマンドの出力先を変え、`--cores 2 --reuse-full-from "$b/runs"` を追加する。各モデルの固定入力と全実入力をハッシュで探し、UART ログと実行条件を検証する。これで追加計測は `full` とパックが異なる候補だけになる。複数のディレクトリを指定できる。入力の重複や欠落、コア数の違い、失敗記録があれば中止する。

- モデルごとに検証を通過すると `<チップ>-<モデル名>/selected/` に `model.q8`、`arena.json`、`selection.json` を保存する。候補を除外した理由や同じパックになったプランは `selection.json` で確認できる。
- 全件が成功すると `choices.csv` に採点用入力ごとの結果が残る。`selected_us` と `best_us` は選んだ候補と採点時の最速候補の時間、`regret_pct` はその差を最速候補の時間で割った百分率。`full_us` と `arena_saved_bytes` は選んだ候補と同じコア数での `full` の時間と、そこから削減できた作業領域を示す。`full_eligible` が偽なら、その `full` は指定条件では使えない。
