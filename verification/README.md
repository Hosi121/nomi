# 推論プランの検証

検証時は Java 21 と Quint 0.35.0 を使用した。Node.js 環境では `npm exec --yes --package=@informalsystems/quint@0.35.0 -- quint --version` で固定版を呼び出せる。以下の `quint` は同じ版の CLI を指す。

## テンソルの共有と寿命

FP32 コンパイラは、連続する Split の部分領域と Reshape を、元のテンソルの開始位置・オフセット・長さで表せる。元の領域が大きく、その一部だけが長く生存するとピークが増える。そこで元のコピー版の arena を上限に候補を選ぶ。読み取りと書き込みが同じ演算に属する場合は、その演算の終了まで入力を生存させる。グラフ出力は最後まで保持する。

`arena_views.qnt` は 3 セルの所有領域、二段の部分ビュー、最後の読み取り、その前後の再割当をモデル化する。各選択肢を TLC で全探索した。Quint 0.35.0 / Apalache 0.62.4 同梱 TLC で、到達可能な 208 状態に境界・読み取り値の違反はなかった。所有領域を最後の消費より一手早く再利用する `brokenStep` では、セル 0 を 10 から 99 に上書きしてから 99 を読む反例が得られる。

```sh
quint verify verification/arena_views.qnt --backend tlc --invariants bounded correctRead
# この変種では correctRead の反例が出る
quint verify verification/arena_views.qnt --backend tlc --step brokenStep --invariant correctRead
```

`--arena-report` は、実際に配置した各テンソルの所有者・位置・寿命・作業領域込みの予約長を出力する。`verify_arena.py` はこの報告を Quint に渡す。独立した仕様がすべての予約の組を調べ、同時に生存する領域の非重複、ビューの境界と所有者の寿命、演算ごとの同時予約量から得た下限を検査する。単位は FP32 要素。検査範囲はコンパイラが報告したスケジュールと寿命であり、カーネルの数値検証は参照実装との全出力比較で行う。

```sh
nomi-host compile-small model.onnx model.nomi --arena-report placement.json
python3 tools/verify_arena.py placement.json --quint quint
```

YOLO11n 320 と 640 の通常・省メモリの 4 プラン（各 149 テンソル）が合格した。4 件とも arena の大きさが、そのスケジュールで同時に必要な領域の下限と一致した。640 の省メモリ版のピークは最初の畳み込みペアで、FP32 入力 4,915,200 バイトと出力・作業領域 3,319,040 バイト。ここからさらにピークを減らすには入力の渡し方か演算のスケジュールを変える必要がある。

## S3 の 20 ビット積和

S3 の出力 16 レーンごとに、連続する 16 入力の重みの絶対値和を求め、その最大値を使って安全に連結できるタイル数を決める。入力の絶対値は最大 128。どの途中和も符号付き 20 ビットに収まる範囲で積和を続け、レジスタの退避と復元をまとめる。`qacc.qnt` は 1～2,048 のすべての絶対値和についてこの上限と端数タイルを検査する。無条件で 32 入力を連結すると、すべてが −128 同士の場合に正の限界を 1 超える。Rust の回帰テストは、実際の重み配列をずらしたすべての開始位置でも上限を検査する。

```sh
quint test verification/qacc.qnt --backend typescript
cargo test --workspace
```

Quint と Java は開発時の検証ツールとして使う。ファームウェアへの追加依存はない。

同じ証明書形式を INT8 の ESP-DL インポーターからも出力できる。

```sh
nomi-host compile-espdl s3 detector.espdl detector.q8 --arena-report placement.json
python3 tools/verify_arena.py placement.json
```

S3 / P4 の実モデルは各 202 テンソル。どちらも同時に必要な 716,800 B と実際の arena が一致した。証明書が表す寿命を変えれば下限も変わる。

## SD とストリームの読み取り

`check_sd_parts.c` は SD サンプルと同じ C のコードを使い、4 GiB 境界をまたぐ読み取り、手前のファイルへのシーク、終端を検査する。ホストのスパースファイルを使うのでディスクへの書き込みは数ページで済む。P4 エミュレーターでは TinyStories 15M W4 を 9 個に分けた FAT カードから読み、32,000 logits が単一ファイルのホスト参照と完全一致した。

```sh
cc -std=c11 -Wall -Wextra -Werror -Iexamples/llm-sd/main \
  verification/check_sd_parts.c examples/llm-sd/main/model_file.c -o /tmp/check-nomi-sd
/tmp/check-nomi-sd
```

## 比較条件と再現

モデル・arena・予測対象の数、ゲストサイクル、評価したデータ範囲は [results.json](results.json) に保存している。FP32 の 640×640 は固定版 320 の学習済み重みを維持し、サイズと注意層の空間形状を変換したもの。比較用ファイルの内容は SHA-256 で識別する。ホストでは同じ入力と二つのプランで検出行を比較し、COCO 全 5,000 枚のクラス・スコア・座標・順序が一致した。対象のファームはモデルの 6 個の出力テンソルも独立の参照と比較する。

```sh
python3 tools/resize_yolo.py yolo11n_320.onnx 640 yolo640.onnx
nomi-host compile-small yolo640.onnx yolo640.nomi --arena-report placement.json
python3 tools/verify_arena.py placement.json
python3 tools/verify_yolo.py yolo640.onnx --compact
python3 tools/evaluate_coco.py yolo640.onnx yolo640.nomi /data/instances_val2017.json /data/val2017.zip target/coco640-rerun
```

WikiText の比較は保存済みスコアのうち全方式に共通の区間だけを使用した。窓は 0～163、1192～1354（両端を含む）。評価のコマンドは `tools/score_wikitext.py --help` を参照。perplexity は全対象トークンの負の対数尤度の和をトークン数で割って指数化する。

## 次の速度改善で測る箇所

INT8 全体の演算別計測では、通常の 3×3 畳み込みとチャネル結合を融合した 1×1 畳み込みが、S3 で 28.38% と 25.97%、P4 で 26.12% と 24.68% を占めた。次の比較候補は、この二種類で隣接する出力画素をまとめて処理し、同じフィルタを読み出す回数を減らす実装。効果は両ターゲットの全モデルサイクル、丸め後の全出力バイト、必要な一時領域で評価する。
