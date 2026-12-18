# ESP-EMU で出力を検証して遅い演算を探す

[verify_profile.py](../tools/verify_profile.py) は単一入力の量子化 `.espdl` を S3 または P4 向けに変換し、ESP-EMU 上の Nomi を検証する。比較用の ESP-DL ファームも指定すれば、同じ入力を両方に渡して全出力を照合し、時間を比較できる。実機は不要。

まず顔検出を 1 件測り、遅い演算を絞り込む。カーネルの変更は、同じ入力で全体を測り直して判断する。
ここで示すのはシミュレータ内の時間。実機のレイテンシや消費電力、モデルの検出精度は別途評価する。

| 目的 | 使う手順 |
| --- | --- |
| 初めて計測する | [共通ファーム](#共通ファームを作る) → [顔検出を実行](#1-件を実行する) → [時間の読み方](#時間の読み方) |
| カーネルを改善する | [単体再生](#遅い演算を再生する) → [変更前後の比較](#変更前後を比べる) → [全体への効果](#単体再生の短縮が推論全体に何-ms-効くか) |
| P4 の INT8 Attention で省ける内積を調べる | [上界判定の採算](#上界判定の採算) |
| ESP-DL と差がある | [出力の不一致を調べる](#出力が合わないとき) · [同じ区間の時間を比べる](#esp-dl-のどの層で差がつくか) |
| 作業領域に収める | [上限の指定、行分割のコスト、プラン選択と書き出し](profile-memory.ja.md) |
| 複数モデルの改善候補や回帰を探す | [カタログと実入力の一括計測](profile-matrix.ja.md) · [カタログ外のモデル](espdl-holdout.ja.md) |
| 演算の境界値、丸め、書き込み範囲を確かめる | [整数カーネル、PIE、FP32 の検査](profile-kernels.ja.md) |
| 音声や時系列を扱う | [話者照合と連続入力](profile-audio.ja.md) |
| 重みを SD から読む | [工程別の時間と画像の再利用](profile-sd.ja.md) · [言語モデルの生成と全ロジットの照合](llm-profile.ja.md) |

## 共通ファームを作る

`tests/catalog` の新規構成では両チップで `CONFIG_NOMI_ESPDL_TRANSFORMER=y` を有効にする。
この設定には注意機構に加え、画像の双線形補間などのテンソル演算も含む。
既存の `sdkconfig` とアプリ用コンポーネントでは、変換時にこの設定を要求された場合に有効にして再ビルドする。

リポジトリ直下から Bash で実行する。Python 3.10 以降、ESP-IDF 5.5.2、ESP-EMU 1.5.0、Rust を使用。S3 には Espressif の Rust ツールチェーン `esp` と rust-src、P4 には `riscv32imafc-unknown-none-elf` を用意する。対象チップを変えるときはこの節からやり直す。後続の例では、この節で設定したシェル変数を使う。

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

顔検出の固定入力を Nomi と ESP-DL に渡し、全出力と Nomi の各演算を検証する。既定は 1 コア・2 コアの両方で各 3 回。`--cores 2` に絞る場合は、後の単体再生と変更後の計測にも同じ指定を加える。

出力先には新しいパスを指定する。`$b/before.html` を開いて時間の内訳を確認し、再検証に使う `$b/before/` はログごと残す。実行開始時にファームのバイト列をハッシュし、モデルと入力は一時コピーだけに書き込む。モデル領域は 16 MiB（Nomi はヘッダー 16 バイト込み）、入力領域は 12 MiB（ヘッダー 32 バイト込み）。

| 出力 | 判断に使う情報 |
| --- | --- |
| `before.html` | ブラウザで開く。演算別の時間割合、個別の形状と所要時間、指定した倍率で高速化できた場合の短縮幅。外部通信は不要 |
| `report.json` | 全サンプル、グラフ、各バイナリ・入出力の SHA-256、照合先、周波数、メモリ構成、モデル全体の配置表 |
| `nomi.log`、`espdl.log` | UART 原文。`show DIR` は JSON とログを再照合する。`show DIR/report.json` は JSON 内の整合性のみ検査する |
| `operators.csv` | 演算番号、形状、出力位置、各回の範囲、中央値、代表回の時間と割合、積和数とその算出方法、1 コアと 2 コアの差 |
| `reference.csv` | `--reference-ops` 指定時の ESP-DL の各層、出力長・ハッシュ、一致した Nomi の演算候補、代表回の時間差 |
| `reference-ranges.csv` | `--reference-ops` 指定時に、順序の対応が取れた出力を境界にして集計した区間ごとの時間差 |
| `trace-1c.json`、`trace-2c.json` | Perfetto または `esp-profile wall` で見る演算順と時間の内訳。両コアの作業が合流した 1 本の時系列 |

P4 の一部の INT16 畳み込みと全結合は `Wide.PackedConv`、パディング付きの 3×3 畳み込みは条件が合えば `Wide.PackedConv3x3` になる。入力が INT16、重みが INT8 の場合は `Wide.PackedConvW8` で重みを 1 バイトのまま読み込める。これらを使う場合、ホストとファームを同じ版からビルドすること。既存パックは引き続き読み込める。古いファームは追加された演算を解釈できない。

## 時間の読み方

まず `show` の `1c` または `2c` 行で全体時間を見る。`ESP-DL/Nomi` は ESP-DL の時間を Nomi の時間で割った値で、1 を超えるほど Nomi が速い。

| 表示 | 測り方 | 用途 |
| --- | --- | --- |
| `clean` | 1 回のウォームアップ後、演算ごとのタイマーを外して測った推論の中央値。角括弧に最小値と最大値を示す | 同じ入力方式での速度比較 |
| `incl. input` | 各回の推論と入力コピーを合計してから取った中央値。行入力では読み込み時間が推論に含まれる | 常駐入力と行入力の比較 |
| `instrumented` | 別に同じ回数を計測し、総時間が中央値に最も近い実際の 1 回を使う | 遅い演算の特定 |

初期化、画像変換、後処理、出力ハッシュ、UART は計測外。演算別の時間には演算間の処理やコールバック費用も含み、最初の区間には呼び出し開始時の処理も入る。

積和数は画像の境界とグループ数を考慮し、埋め草の計算を除く。`MAC/guest cycle` は積和数をゲスト時間と設定周波数から求めたサイクル数で割った参考値。2 コア時には両コアの合計になる。実機の使用率や消費電力はここから推定できない。

`mac_basis` は畳み込みで `valid_convolution`、自己 Attention で `dense_attention` になる。後者は Q と K の積、重みと V の積の合計を `2 × ヘッド数 × トークン数² × ヘッド幅` で数える。ゼロの重みを省略しても分子は固定し、分母には softmax の時間も含める。パックが変わった比較では、同じ演算の配置違いをまとめて増減を表示する。INT8 と INT16 の Attention は別々に集計する。

`--cores both` では、HTML の「2 コアで時間が増えた順」で、並列化の見直し候補を絞れる。CSV の `one_core_over_two_cores` は記録付き実行での演算ごとの中央値の比、`two_minus_one_core_us` は 2 コア側で増えた時間。計時や同期の費用を含み、2 コア設定でも実際に分割しない演算がある。小さな差の場合は `--op N` で再現し、採否は全体の通常実行で判断する。

## 遅い演算を再生する

`show` 末尾の `#N` はコンパイル後の 0 始まりの演算番号。まず `operators.csv` の `trial_share_pct` が大きい演算とその入力形状を見る。
この顔検出の例では、最初の RGB 畳み込みと次の深さ方向の畳み込みを選ぶ。対象の番号は変換結果に合わせる。
変更後に全体への効果も調べる場合は、**再ビルドの前**に次を実行する。

```sh
for i in 0 1; do
  python3 "$v" run "$chip" "$model" "$nomi" "$b/old-$i" --op "$i" --check-ops
done
```

`--op` はホストで直前まで実行し、アリーナを復元して指定の演算を同じ配置で実行する。元の演算の書き込み結果とも照合する。入力の準備時間にはアリーナ全体の復元が入る。単体時間には呼び出しや同期も含む。前後の演算によるキャッシュ状態は再現しない。`ReadInput` 自体の単独実行と、モデル全体用の `--reference-image`、`--expected` の併用には対応しない。

## 変更前後を比べる

カーネルを変更したらホストと Nomi ファームを再ビルドし、`$b/before` と同じ条件で計測する。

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

`impact` は単体再生の前後と、変更前の通し測定を結び付ける。例では同一モデルの演算 0 と 1 を調べる。[変更前の単体再生](#遅い演算を再生する)と上の通し測定を済ませておく。通し測定と同じ入力、コア構成、回数、プランを使う。

```sh
for i in 0 1; do
  python3 "$v" run "$chip" "$model" "$nomi" "$b/new-$i" --op "$i" --check-ops
done
python3 "$v" impact "$b/before" --cores 2 \
  --pair "$b/old-0" "$b/new-0" --pair "$b/old-1" "$b/new-1" \
  --candidate "$b/after" --csv "$b/impact.csv"
```

各演算の短縮見込みは、変更前の推論時間の中央値に「計測フレーム内での時間の割合」と「単体再生での短縮率」を掛けた値。たとえば 100 ms のうち 2% を占める演算を 10 倍に高速化すると、全体で見込める短縮は 1.8 ms。遅くなった演算も含め、指定した番号だけを合算する。同じ形の別の演算へは外挿しない。未測定の欄は CSV で空欄になる。

変更後の通し測定がまだなければ `--candidate` を省くと、未測定で時間を使っている層が分かる。指定すると通しの実測と予測の差、単体再生していない層で増減の大きかった時間を表示する。単体再生には呼び出しの費用も含まれる。採用の判断には通しの実測を使う。

すべて `--check-ops` 付きで計測し、UART ログを含むディレクトリを指定する。元のパック、元の入力、演算番号と属性、出力ハッシュ、変更前後それぞれのファームを照合する。重複した番号、別の試作ファームとの混在、演算順が変わるプラン、協調実行や入力ストリーミングは対象外。

### 上界判定の採算

P4 の LT-DETRv2 で、各ヘッドの Q と K をホストで再生する。共通ファームの節で `chip=p4` を指定し、[一括計測と同じ写真](profile-matrix.ja.md#入力を作って同じ条件で測り直す)を `target/bus.jpg` に用意する。ESP-DL 付属の同名画像はバイト列が異なる。Pillow と NumPy を使用する。すでに同じ入力を `--check-ops` 付きで計測してあれば `bounds` だけを実行できる。

```sh
lt="$espdl/models/ltdetrv2/models/p4/ltdetrv2_s_512.espdl"
echo "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63  target/bus.jpg" | sha256sum -c -
python3 tools/prepare_profile_photo.py "$lt" target/bus.jpg "$b/bus.i8"
python3 "$v" run p4 "$lt" "$nomi" "$b/lt" --input "$b/bus.i8" \
  --cores 2 --check-ops --timeout 43200
python3 "$v" bounds "$b/lt" "$lt" --input "$b/bus.i8" --csv "$b/heads.csv"
```

`bounds` は UART、ホスト実行ファイル、モデル、入力、再構築したパック、各対象演算の出力を照合する。合成入力なら `--input` を省く。特定の演算だけなら `--op 25` のように指定する。対象はヘッド幅 64 の `BlockedKeyValueAttention`。Q と K のスナップショットは一時ディレクトリにだけ作る。

各チャネルで Q が正なら K の最大値、負なら最小値を掛けて足す。この上界が、直前の 64 キーまでの最大内積から `gap` 以上離れると、そのブロックの重みはすべて 0 になる。`gap` は LUT の末尾まで 0 が続く最初の距離。16・32 キーの比較でも最大値を更新する位置は 64 キーごとに固定する。

- `skip` は上界で省略を証明できた割合。`oracle` は内積をすべて求めてから同じ条件を満たすと分かった割合。分母には最初のパネルを含め、64 キー未満の端数を除く。
- `cost limit` は省ける内積数を判定回数で割った値。たとえば 2.98 なら、上界の準備と判定が平均で内積 2.98 本分の時間に達すると利益が消える。演算時間は単体再生で確認する。
- `P4 candidate` は LUT と形状による候補。実行時には作業領域を確認し、最初の 16 クエリで省略率が 1/8 に届かなかった区間では判定を打ち切る。CSV にヘッドごとの件数を残す。

写真 `bus.jpg` の 512 版では、全 36 ヘッドの 64 キー単位の `skip` は 4.37% だった。一方、演算 25 は 11.17%、125 は 41.27% で、判定の費用を掛けられる余地が大きい。640 版では全体が 4.86%、演算 25 が 13.25%、129 が 45.01% だった。演算番号は `266e643` の `full` プランに対応する。

### Nomi の変更を繰り返し試す

`--reference-image` を指定すると既定では毎回両方のファームを実行する。ESP-DL のファームと入力を固定したまま Nomi を改良する間は、前回の ESP-DL の計測だけを再利用できる。`$b/before` の取得後、Nomi とホストを再ビルドし、次のように実行する。

```sh
python3 "$v" run "$chip" "$model" "$nomi" "$b/candidate" \
  --reference-image "$ref" --check-ops --reuse-reference "$b/before"
python3 "$v" compare "$b/before" "$b/candidate"
```

前回の `report.json` と両方の UART ログを照合し、モデル、入出力、チップ、ESP-EMU、ESP-DL ファーム、コア、反復数、演算数、モジュール計測の指定が同じ場合に限って使う。照合に失敗したら実行を止める。条件を変えるときは `--reuse-reference` を外して両方を計測する。Nomi とホストの出力は今回も検証する。

新しい計測先には ESP-DL のログのコピーと、元のレポート、ログ、ファームの SHA-256 が残る。`show` と HTML にも再利用の有無を表示する。`catalog`、`tune`、`run_profile_matrix.py` では前回の同じコマンドの出力ディレクトリを指定する。`--reuse-from` も指定したときは、検証済みで条件の合う完了分を丸ごと引き継ぎ、未完了分に `--reuse-reference` を使う。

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

## 写真と合成入力で時間の差を見る

次の例では、MobileNetV2 で入力による時間の差を調べ、52 番の演算を再生する。写真の準備には Pillow と NumPy が必要。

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

## 検証範囲を確認する

- ホストで得た連結出力のバイト数と SHA-256 をウォームアップも含めて毎回照合する。既定入力の既知モデルではカタログ、既知のモデルと写真入力の組では [写真の固定値](../tests/fixtures/int8_photos.json) も検査する。元の `.espdl` と量子化後の入力で識別するので、パックの形式を変えても検査できる。手元に正解の連結バイト列があれば `--expected OUTPUT.bin` で追加できる。
- `--reference-image` で ESP-DL を実行し、同じモデル、入力、出力、デバイス設定を照合する。モデルや入力が未知で参照も指定しない場合、確認できる範囲は Nomi のホストとファームの一致まで。
- `--check-ops` は別の実行で Nomi の各演算が書き終えた直後の領域をホストと照合する。最初の不一致を番号・種類・形状・位置で報告する。
- `--reference-ops` は `--reference-image` と組み合わせて使用し、`--check-ops` も有効にする。ESP-DL の各層の出力について、バイト数と SHA-256 が等しい Nomi の演算候補を列挙する。複数出力はグラフの出力順に連結する。両コア設定の検査では、ESP-DL 同士でも層ごとに一致を確認する。
- `--require-match NOMI_OP ESPDL_MODULE` は指定した 2 つの出力の一致を必須にする。番号はそれぞれ 0 始まり。複数指定できる。`run` では `--reference-ops` を有効にして判定条件も保存する。`show` では収集済みの両側の記録を再検査できる。
- `.espdl` の変換後に [配置検査](../tools/verify_arena.py) で領域の衝突、共有範囲、寿命、同時に必要な予約量のピークを確認する。HTML の「メモリ配置」にはピーク時のバッファが並ぶ。配置表はコンパイラのステップを使うため、実行時の演算番号と区別する。`--op` の単体再生では元モデルの配置を検査してから単体用のスナップショットを作り、配置表は記録しない。配置表を含まない旧形式の記録も読める。

## 出力が合わないとき

`--check-ops` 付きで計時中にエラーが返った単発入力でも、デュアルコア対応ファームは作業領域を初期化して同じ入力を再実行する。
`failure.json` の `error` で、モデル・入力のハッシュ、演算順、各出力の長さとハッシュを照合できた範囲を確認できる。
例えば `matched 37/202` と `First incomplete operator #37 Tensor.Bilinear` は、先頭 37 演算が一致し、次の出力を取得できなかったという意味。
この場合はファームの `CONFIG_NOMI_ESPDL_TRANSFORMER` も確認する。再実行に成功しても元の計測は失敗として残す。連続入力、リセット、タイムアウトにはこの再実行を行わない。

- リセット、未完の試行、照合失敗、ウォッチドッグ警告のある計測は採用しない。ESP-DL が演算をスキップしても後段が同じ出力を返すことがあるため、最終ハッシュが一致しても ESP-IDF のエラーログがあれば失敗とする。ファームの失敗時にはログと `failure.json` を確認する。参照照合や時間の検査だけで失敗した場合、既に得た Nomi の内訳を `diagnostic.csv` と `diagnostic-*c.json` に残す。これらは原因調査専用。
- ウォッチドッグ警告で失敗したディレクトリを `show` に渡すと、UART ログを再照合し、警告の直後に記録された試行をエンジン、コア数、種類別に数える。`3 before 1c clean` は 1 コアの通常計測の結果が出る前に警告が計 3 回あったという意味。警告の発生箇所を絞る手掛かりとして使う。両コア数をまとめて測った場合は全体を無効とし、必要なコア数を `--cores 2` などで指定して新しいディレクトリで取り直す。
- ESP-DL との照合で失敗し、両方の中間出力がそろっていれば、`diagnostic-reference.csv` にも候補を残す。`show` は最初に候補が消えた ESP-DL の層と、その前に候補を一つに絞れた位置を示す。融合や分割があっても候補は消えるので、境界を確かめてから原因を特定する。たとえば文字認識の出力が合わなければ、直前の乗算の入力、繰り返すチャネルの長さ、丸めの順を確認できる。

### 正常な入力を使って差が出た層を探す

同じビルドで入力によって成否が変わる場合は、両方を `--reference-ops` 付きで記録する。次は[写真の準備](#写真と合成入力で時間の差を見る)で作った MobileNetV2 用の `cat.i8` を使い、写真で対応が取れた層に絞って、極端な値を交互に入れたときの差を探す例。

```sh
dir="$b/boundaries"
mkdir -p "$dir"
python3 "$v" run "$chip" "$mobile" "$nomi" "$dir/photo" \
  --reference-image "$ref" --reference-ops --input "$b/cat.i8" --cores 2
python3 "$v" run "$chip" "$mobile" "$nomi" "$dir/edges" \
  --reference-image "$ref" --reference-ops --pattern edges --cores 2
python3 "$v" locate "$dir/edges" --control "$dir/photo" \
  --csv "$dir/boundaries.csv"
```

`--control` には検証済みのディレクトリを渡す。両方の UART ログを再解析し、モデル、パック、実行ファイル、ターゲット、コア設定と ESP-DL の層の並びを確認する。入力は異なる必要がある。出力の対応だけを調べるので計測回数は異なってもよい。

正常時に出力の長さと SHA-256 が両側で一意に対応した組だけを比較する。CSV の `equal` は今回も一致、`different` は今回不一致、`unknown` は対応を絞れなかった層を示す。最初に差が出た候補と直前の一致位置の間にある `unknown` も調査対象に含める。入力によって偶然同じ値になる場合もあるので、候補が分かったら `--require-match` や単独演算の再生で確認する。

失敗した記録の診断は CSV を書いた後も非ゼロで終了する。速度集計には使えない。途中で切れたログや、同じ入力で参照の最終出力が揺れた記録からは対応を推定しない。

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

## ESP-DL のどの層で差がつくか

`--reference-ops` の場合も、通常実行には ESP-DL の `model.run(runtime)` を使う。内訳を取るときだけ 1 層ずつ同じコア設定でステージ実行する。ハッシュ用にもう 1 回実行し、メモリを再利用する前に各出力を読む。各層の時間にはステージ呼び出しや時計の費用が入る。通常実行の差を内訳の合計で置き換えない。

HTML の「ESP-DL の層と照合」または `reference.csv` を見る。`unique` は両側で一致候補が 1 件ずつのとき。正の `nomi_minus_espdl_us` が大きいほど Nomi 側で時間が増えている。`ambiguous` は同じ値が複数ある場合で、候補の番号をすべて残す。`unmatched` には演算の結合・分割やデータ配置の違いも含む。ゼロ入力などでは無関係な出力が一致することもある。別の入力でも調べ、形状や前後の演算から処理範囲を確認した上で `--require-match` に指定する。

### 結合された演算の所要時間を比べる

Nomi の畳み込みが活性化関数も処理する場合、出力が一致する ESP-DL の層は活性化関数だけになりうる。HTML の「ESP-DL の層と照合」で「一致した出力までの区間」に切り替え、畳み込みを含む範囲で比べる。以下は顔検出で `--reference-ops` を有効にし、区間を取り出す例。既にこのオプション付きの記録があれば `show` だけでよい。

```sh
python3 "$v" run "$chip" "$model" "$nomi" "$b/layers" \
  --reference-image "$ref" --reference-ops
python3 "$v" show "$b/layers" --ranges-csv "$b/ranges.csv"
```

両側で出力が一意に一致し、ほかの一意の候補と実行順が逆転しない位置で区切る。連続する活性化関数はまとめる。たとえば ESP-DL が 2 本の畳み込みに続けて 2 本の Swish を実行した場合、その 4 層をまとめて Nomi の 2 演算と比べる。最後に残った処理はモデルの最終出力までの 1 区間に含める。

`first` と `last` は両端を含む。両側とも代表回の演算ごとの時間を一度ずつ集計し、演算の外側の時間は除く。区間は時間差の調査候補で、同じ計算範囲である保証はない。分岐やデータの再配置がある場合は、前後の区間や元の `reference.csv` も確認する。

[ESP-EMU の計測手順に戻る](#esp-emu-で出力を検証して遅い演算を探す)
