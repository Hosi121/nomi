# 推論プランの検証

S3・P4 で画像モデルを動かす手順と、同じ入力で比較した推論時間・メモリ使用量を掲載している。[MobileNetV2・YOLO11n のモデル全体での比較](#mobilenetv2-benchmark) · [1コアと2コアの比較](#dual-core-benchmark) · [INT8 行入力の計測](#int8-stream)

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

<a id="llm-sd-profile"></a>

### SD からの言語モデル生成

`examples/llm-sd` を ESP-IDF 5.5.2 と ESP-EMU 1.4.0 で実行する。Rust は release、生成は1コア、KV は FP32、DMA バッファは 8,192 B。各起動で空のキャッシュから開始し、最初のトークンと以降の各トークンについて、SD 読み取り・明示的なタスク待機・残りの処理を計時する。時刻はゲストの `esp_timer`。各ステップの内訳とモデルのハッシュは [数値記録](llm_sd_profile.json) にある。

`heap since boot` は、起動後の PSRAM と内部8ビット RAM のヒープ総量・最小空きをバイト単位で記録する。ESP-IDF は同じ種類のヒープが複数あると各領域の最小空きを合算するため、総量との差は使用量の上界になる。SD のマウント、FAT、辞書、推論・検証に伴うヒープ使用を含む。

チェックポイントの末尾には最終層の重み、または入力埋め込みと共有していない語彙射影があり、毎トークン使う重みを連続領域として PSRAM に置ける。下表の初回はキャッシュの読み込みを含む生成開始から最初のコールバックまで。2トークン目以降は各起動内で中央値を取り、さらに3回の起動の中央値を使う。P4 の比較アプリは変更前の 367,408 B、計測付き・キャッシュ無効で 368,272 B、16 MiB 設定で 369,072 B。モデルは SD に別置きする。

| ESP-EMU | 常駐重み | 初回 | 2トークン目以降 | デコード時のモデル読取 B/token | PSRAM 使用上界 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S3・8 MiB | 0 | 66.97 s | 33.64 s | 143,026,020 | 0.61 MiB |
| S3・8 MiB | 4 MiB | 66.89 s | 32.96 s | 138,831,716 | 4.61 MiB |
| P4 rev3・32 MiB | 0 | 28.91 s | 16.29 s | 143,026,020 | 0.74 MiB |
| P4 rev3・32 MiB | 16 MiB | 28.71 s | 14.85 s | 126,248,804 | 16.74 MiB |

P4 の逐次生成では、キャッシュ無効時の約16.29秒のうち12.58秒が SD 読み取り。16 MiB を常駐させると読み取り量が11.7%減り、生成時間は8.8%短くなった。S3 の4 MiB 設定では生成時間が2.0%短くなった。全ロジットは両設定でホストとビット一致した。16 MiB を指定して空き PSRAM が不足した P4 も、通常の SD 読み取りで全245,760値が一致した。285,216 B の TinyStories チェックポイントが全量収まる場合、初期読み込み後のモデルファイルアクセスは0回だった。

Qwen2.5-0.5B-Instruct W4 も P4 rev3・32 MiB で計測した。16 MiB の重みを常駐させた1回のコールド起動で、35トークンの日本語プロンプトから最初のトークンを出すまで301.81秒かかった。このうち SD 読み取りが37.63秒、明示的なタスク待機が1.64秒、残りの処理が262.54秒だった。以降11トークンの中央値は36.57秒で、各トークンに261,362,680 Bの重みを読み、読み取り時間の中央値は25.39秒だった。PSRAM の使用上界は19.56 MiB。キャッシュ有効・無効の両方で生成した12個の ID はホストと一致し、各実行の全1,823,232 logits が独立に量子化した PyTorch の許容誤差内に収まった（絶対許容誤差0.001、相対許容誤差0.00005、最大絶対誤差0.0000865）。9個目が終了記号で、そこまでの返答は「日本の首都は、東京です。」だった。

SmolLM2 の入力は `The capital of France is` の5トークン。重みは W8、prefill のタイル幅は5。P4 の5生成ステップと S3 の2ステップでは、同じホストの FP32 logits を参照する。P4 用の参照を再現するには、下の手順をリポジトリのルートから実行する。モデルの取得には Hugging Face CLI を使う。

```sh
out="$PWD/target/llm-sd-check"
mkdir -p "$out"
cargo build --locked --release -p nomi-host
hf download HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --local-dir "$out/smol"
target/release/nomi-host pack-llm "$out/smol" "$out/MODEL.LM" w8
target/release/nomi-host stream-logits "$out/MODEL.LM" 504,3575,282,4649,314,7042,30,7042,314 "$out/sequence.f32"
tail -c 983040 "$out/sequence.f32" > "$out/LOGITS.F32"
truncate -s 160M "$out/smol.img"
mkfs.fat -F 16 "$out/smol.img"
mcopy -i "$out/smol.img" "$out/MODEL.LM" "$out/LOGITS.F32" ::
```

Qwen2.5-0.5B-Instruct は W4、UTF-8 の質問を公式チャットテンプレートに渡す。辞書、入力テキスト、PyTorch で作った参照 ID と各ステップの全 logits を同じカードに置く。35入力を1タイルにまとめ、EOS を含む固定12ステップを照合する。

```sh
mkdir -p "$out/jp"
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir "$out/qwen"
target/release/nomi-host pack-llm "$out/qwen" "$out/jp/MODEL.LM" w4
target/release/nomi-host pack-tokenizer "$out/qwen" "$out/jp/TOKEN.TOK"
python3 - "$out" <<'PY'
from pathlib import Path
from sys import argv
from transformers import AutoTokenizer
root = Path(argv[1])
t = AutoTokenizer.from_pretrained(root / "qwen", local_files_only=True)
prompt = t.apply_chat_template([{"role": "user", "content": "日本の首都はどこですか？"}],
                               tokenize=False, add_generation_prompt=True)
(root / "jp/PROMPT.TXT").write_bytes(prompt.encode("utf-8"))
PY
python3 tools/verify_stream_llm.py "$out/qwen" "$out/jp/MODEL.LM" --quant w4 --prefill-batch 64 --new-tokens 12 \
    --prompt-file "$out/jp/PROMPT.TXT" --emit-reference "$out/jp/LOGITS.F32" --emit-tokens "$out/jp/TOKENS.U32"
truncate -s 320M "$out/jp.img"
mkfs.fat -F 16 "$out/jp.img"
mcopy -i "$out/jp.img" "$out/jp/"* ::
```

P4 rev3 の Qwen を実行する例。SmolLM2 の P4 比較では `CONFIG_NOMI_GENERATE_TOKENS=5`、`CONFIG_NOMI_PREFILL_BATCH=5`、キャッシュを 0 または 16 MiB にして `smol.img` を使う。条件ごとに別のビルドディレクトリと sdkconfig を指定する。S3 では rev3 用の設定を外し、8 MiB の Octal PSRAM、生成2ステップ、キャッシュ 0 または 4 MiB にする。S3 用カードには SmolLM2 参照の先頭 393,216 B を置く。

```sh
cat examples/llm-sd/sdkconfig.defaults verification/catalog/sdkconfig.defaults.esp32p4 > "$out/jp.defaults"
cat >> "$out/jp.defaults" <<'CONFIG'
CONFIG_NOMI_GENERATE_TOKENS=12
CONFIG_NOMI_PREFILL_BATCH=64
CONFIG_NOMI_SD_WEIGHT_CACHE_MIB=16
CONFIG
idf.py -C examples/llm-sd -B "$out/p4-jp" -D IDF_TARGET=esp32p4 \
    -D SDKCONFIG="$out/p4-jp/sdkconfig" -D SDKCONFIG_DEFAULTS="$out/jp.defaults" build merge-bin
python3 tools/check_qemu.py "$out/p4-jp" --esp-emu esp-emu --chip esp32p4 --psram-mib 32 \
    --sd "$out/jp.img" --timeout 14400 --marker 'nomi: LLM PASS'
```

`quint test verification/weight_cache.qnt --backend typescript` は、0～12バイトの全ファイル長・キャッシュ容量・読み取り範囲について、元の順序で各バイトを取り出し、常駐済みのバイトをストレージに要求しないことを検査する。4 GiB 境界をまたぐ例も検査し、常駐部分を1バイト余分に読む変種を棄却する。Rust の境界テストは同じ分割と実際の読み取り回数を照合する。

<a id="qwen-qa"></a>

### Qwen W4 が日本語の質問に答え終わるまで

ESP32-P4 rev3 エミュレータで、プロンプトの行列射影において展開した重みを4トークンで共有した。各トークンの積和順序と32要素ごとのスケール適用位置を維持する。通常の1トークン生成は従来の経路を通る。

Qwen2.5-0.5B-Instruct W4、FP32 KV、32 MiB PSRAM、16 MiB の重みキャッシュ、8 KiB の I/O バッファで比較した。両版とも同じ SD イメージを使い、各質問で1回ずつコールド起動した。ゲストの `request_us` は SD マウント直後から各トークンが生成コールバックに届くまでの時間で、辞書の読み込み、UTF-8 のトークン化、重みの初期読み込み、途中のコールバックを含む。回答完了は最初の EOS が届いた時点とした。ファームは共通の上限16トークンまで走らせ、ヒープはその全区間で計測した。タイミング計測用カードのファイルは `MODEL.LM`、`TOKEN.TOK`、`PROMPT.TXT` の3つ。

| 質問 | 入力 / EOS までの生成数 | 初回（従来 → 今回） | 回答完了（従来 → 今回） | 完了時間の短縮 |
| --- | ---: | ---: | ---: | ---: |
| 日本の首都はどこですか？ | 35 / 9 | 302.16 → 228.36 秒 | 594.71 → 520.91 秒 | 12.4% |
| 2+3はいくつですか？数字だけで答えてください。 | 43 / 8 | 362.37 → 271.77 秒 | 618.42 → 527.82 秒 | 14.7% |
| 「白、赤、青」の2番目の色は？一語で答えてください。 | 50 / 16 | 414.88 → 312.21 秒 | 963.53 → 860.86 秒 | 10.7% |

全3問で EOS までの生成 ID は独立に W4 化した PyTorch と一致し、変更前後の P4 ファームは EOS の後を含む16ステップでも同じ ID を返した。ホストでは3問の生成33位置・全5,013,888 logits が、逐次 prefill と新しい batched prefill でビット一致した。2問目の返答は `2 + 3 = 5` で「数字だけ」という指定を外し、3問目では「緑」と誤答した。回答内容と EOS までの各ステップの時間は [比較データ](qwen_qa.json) にある。

初回以降の30ステップでは、1トークンの中央値は 36.58 秒、うち SD 読み取りの中央値は 25.40 秒だった。読み取りはこの区間の合計時間の 69.4% を占める。測定したファイル読み取り時間を固定すると、残りの時間をすべて除けてもデコードの速度比は最大 1.44 倍となる。

3問のうち最大の PSRAM 使用上界は 20.78 → 20.78 MiB、内部8ビット RAM の使用上界は 65,608 → 65,608 B だった。各質問で推論 arena、prefill の作業領域、推論中のモデル読み取り量は同じ。検証アプリは 369,152 → 370,608 B。

首都の質問を使った別ビルドで、最初の Transformer 層とその中の7つの行列射影を計時した。層全体は11.91 → 8.83秒、射影は11.60 → 8.53秒で、射影中の SD 読み取りは両方とも0.80秒だった。別案では同じ8 KiBを4 KiBのパック読み取り領域と4 KiBの DMA アライン済み stdio バッファに分けた。語彙行列の先頭4,096行（2,064,384 B）の読み取りが0.193 → 7.559秒に悪化し、16 MiBの重みの常駐にも時間がかかったため採用を見送った。

再現には上記の SD カード作成手順で [比較データ](qwen_qa.json) の `questions[].question` を一問ずつチャットテンプレートに渡し、対応する `prompt_sha256` を確認する。`CONFIG_NOMI_GENERATE_TOKENS=16`、`CONFIG_NOMI_PREFILL_BATCH=64`、`CONFIG_NOMI_SD_WEIGHT_CACHE_MIB=16` で、基準の `4be5eb1` とカーネルを含む `5f7e558` をそれぞれビルドする。各起動で最初の EOS（151645）までの UART の `token` 列を `expected_ids` と照合し、先頭と EOS の `request_us` を読む。`heap since boot` の総量と最小空きの差が表の条件でのヒープ使用上界になる。

2つのファームと3枚のカードを用意したら、次のコマンドで各質問の変更前後を並列実行できる。開始時にファームを1回ずつ保存するので、計測中にビルドディレクトリを更新できる。SD イメージは各ペアで読み取り専用として共有し、UART ログと比較結果を指定の新規ディレクトリに保存する。

```sh
python3 tools/bench_llm_qa.py --baseline baseline/merged-binary.bin --candidate candidate/merged-binary.bin \
    --cards q1.img q2.img q3.img --jobs 6 --out target/qwen-qa-comparison
```

各生成位置のホスト logits は全5,013,888値が W4 の PyTorch 参照との許容誤差内（絶対 0.001、相対 0.00005、最大絶対誤差 8.77e-05）。SmolLM2-135M W8 でも5生成位置の245,760値が逐次 prefill とビット一致した。首都の質問で照合を再現するには次を使う。

```sh
python3 tools/verify_stream_llm.py "$out/qwen" "$out/jp/MODEL.LM" --quant w4 --prefill-batch 64 \
    --prompt-file "$out/jp/PROMPT.TXT" --new-tokens 9 --check-prefill-bits
```

同じ首都の質問を `CONFIG_NOMI_STREAM_RESPONSE=y` で実行すると、最初の回答バイトを UART に flush するまで 228.35 秒、回答「日本の首都は、東京です。」の最終改行まで 520.87 秒。上限16のうち9トークン目の EOS で終了した。語彙を256行ずつ評価するため、推論 arena は 1,890,248 → 1,283,528 B、PSRAM 使用上界は 19.65 → 19.09 MiB。同じ設定で最終的にリンクしたアプリは、通常の検証用が370,896 B、UART ストリーミング有効で372,192 B（+1,296 B）。[UART の使い方](../docs/guide.ja.md)

[prefill の Quint モデル](llm_prefill.qnt) は、各トークンに使う入力要素の順序と、32列単位のスケール適用位置を逐次計算と照合する。1〜9トークンと列幅31/32/33・63/64/65の境界、実プロンプトの35・43・50トークンを含む。再実行は `quint test verification/llm_prefill.qnt --backend typescript`。

<a id="llm-prompt-lookup"></a>

### プロンプトの繰り返しを使う投機的デコード

入力と生成済みの履歴から直近の一致箇所の続きを提案し、Qwen が候補列を因果マスク付きの1タイルで評価する。各層の重みを共有し、語彙射影は最初に候補が外れた位置まで順に行う。採用した入力の分だけ KV カーソルを進め、次の呼び出しで棄却した行を上書きする。ホストの `--prompt-lookup 3` で有効になる。[Prompt lookup decoding の提案](https://github.com/apoorvumang/prompt-lookup-decoding)

上の P4 計測と同じ W4 パック・3問・FP32 KV を使い、x86-64 ホスト上の通常の greedy 生成と比較した。各質問で1トークン生成してファイルキャッシュを温め、単一 CPU 上で実行順を入れ替えて各4回計測した。全問とも上限16・EOS ID 151645を指定し、EOS を含む全33個の出力 ID が既存の PyTorch 参照と一致した。

| 質問 | 一致した候補 / 提案数 | 初回以降のモデル読取量（greedy → lookup） | 初回 ID → EOS（中央値） | 起動 → EOS（中央値） |
| --- | ---: | ---: | ---: | ---: |
| 日本の首都はどこですか？ | 2 / 3 | 2.225 → 1.823 GB | 1.883 → 1.687 秒 | 3.946 → 3.758 秒 |
| 2+3はいくつですか？数字だけで答えてください。 | 0 / 9 | 1.947 → 1.949 GB | 1.661 → 2.066 秒 | 4.232 → 4.657 秒 |
| 「白、赤、青」の2番目の色は？一語で答えてください。 | 6 / 14 | 4.172 → 2.965 GB | 3.558 → 3.199 秒 | 6.495 → 6.145 秒 |

読取量はモデルの読み取りコールバックに要求したバイト数で、各プロンプトの最初の ID までの読取量を差し引いた。ホストには重みの常駐キャッシュを設定していない。首都と色の質問で初回以降の読取量は18.1%と28.9%減った。足し算で提案した9トークンの採用数は0で、読取量が0.08%増え、同区間のホスト時間が24.4%増えた。ESP32 の SD を通した速度は未計測。

3問とも推論 arena、KV、prefill 作業領域、8 KiB の I/O バッファは同じ大きさだった。候補列と履歴が占める220〜280 Bは、デコード時に空いた prefill 作業領域に収まった。1トークン分の語彙領域を再利用する。実行ごとの時間・要求バイト数・メモリ内訳は [測定データ](qwen_lookup.json) にある。

```sh
cargo build --locked --release -p nomi-host
taskset -c 2 python3 tools/bench_llm_lookup.py "$out/jp/MODEL.LM" --binary target/release/nomi-host
quint test verification/llm_lookup.qnt --backend typescript
```

小さな因果モデルで KV の確定位置と棄却行の上書きを Quint で検査した。Rust のテストでは FP32/BF16 KV、語彙タイルをまたぐ同点、全候補一致・途中不一致、読み取りを1回ずつ失敗させた後の再試行を照合する。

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

## 初期の演算別プロファイル

INT8 全体の演算別計測では、通常の 3×3 畳み込みとチャネル結合を融合した 1×1 畳み込みが、S3 で 28.38% と 25.97%、P4 で 26.12% と 24.68% を占めた。現在は両方を PIE の横方向のループで実行する。

## 現行のカーネルとメモリ配置

`compile-espdl-small` は同時に必要な領域が大きい畳み込みの組を選ぶ。8 出力行から始め、推論全体のピークを増やさずに帯の数を減らせる範囲で幅を倍増する。YOLO11n 320 では最初の畳み込みペアは 32 行、結合を含むペアは 8 行になり、実行する演算数が 196 から 182 に減る。帯の境界に必要な入力行を再読し、画像外の中間値はゼロで埋める。カメラ画像の先頭に結果を上書きする場合は、完了した帯の書き込み終端が次の帯の最初の読み出しを越えないことをコンパイラが全境界で確かめる。二段の畳み込みはそれぞれ元の丸めと活性化を適用する。

YOLO11n 320 の INT8 証明書は 167 項目。行分割版は両機種とも 512,000 B、通常版は 716,800 B。FP32 の行入力版は 150 項目で、320 が 1,740,800 B、640 が 6,963,200 B。それぞれの配置が報告した寿命・予約の下限と一致した。演算順や入力の保持方法を変えると下限も変わる。

```sh
nomi-host compile-espdl-small s3 model.espdl compact.q8 --arena-report int8.json
nomi-host compile-stream model.onnx compact.nomi --arena-report fp32.json
python3 tools/verify_arena.py int8.json --quint quint
python3 tools/verify_arena.py fp32.json --quint quint
for spec in qacc signed_projection conv_strips nearest_projection input_rows lookup_columns; do
  quint test "verification/$spec.qnt" --backend typescript
done
```

`input_rows.qnt` は読み出し範囲、二段の halo と上書き済みの領域を調べる。`lookup_columns.qnt` は P4 の 4 列の表について全 256 入力のアドレスを検査する。Rust のテストと実行用 fixture では正負の入力、全列、16 レーンに満たない端数も照合する。ESP-IDF の 6 出力サンプルで `cargo run -p nomi-host --example requant_fixture -- p4 target/rounding` が生成する 4,357 出力を検証できる。

スカラ経路でも同じ入力を検証した。S3 の PIE 無効設定と P4 rev1.3 の rev0 ROM 設定で、現行の 512,000 B 行分割プランが全 302,400 出力を再現した。ホストでは、符号付き乱数、行ごとに異なる一定値、極値に少数の異なる画素を重ねた入力の計 32 枚について、各機種の行分割版と改善前の出力が全 9,676,800 B 一致した。

## 公式 ESP-DL を使った INT8 の照合

`verification/espdl` は Espressif の固定版 3.3.16 を単一コアで実行する独立の検証アプリ。Flash から元の `.espdl` を読み、6 ヘッドをモデル名で取り出して参照バイト列と照合する。順序は `box0, score0, box1, score1, box2, score2`。最初の入力を 3 回実行し、符号付き乱数、極値の帯、ゼロ入力を続ける。

```sh
chip=s3
out="$PWD/target/parity-$chip"
for pattern in 0 1 2 3; do
  python3 tools/verify_int8.py "$chip" "target/fixtures/$chip.espdl" "$out" --pattern "$pattern" --small
done
cat "$out/$chip-verified.i8" "$out/$chip-p1-verified.i8" "$out/$chip-p2-verified.i8" "$out/$chip-p3-verified.i8" > "$out/reference.bin"
idf.py -C verification/espdl -B "$out/build" -D IDF_TARGET="esp32$chip" \
  -D SDKCONFIG="$out/build/sdkconfig" -D EXTRA_COMPONENT_DIRS="/path/to/esp-dl/esp-dl" \
  -D MODEL_PACK="$PWD/target/fixtures/$chip.espdl" -D REF_PACK="$out/reference.bin" build merge-bin
python3 tools/check_qemu.py "$out/build" --esp-emu esp-emu --chip "esp32$chip" --psram-mib 8 --marker 'nomi: official PASS'
```

P4 rev3 は `chip=p4`、32 MiB PSRAM と `CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n` を使う。Espressif のソースは `1fedcc4a67ce1dcedb7132526df2e089d2d6f798`、検証時の依存は `dl_fft 0.8.0` と `esp_new_jpeg 1.0.2`。写真も含める場合、公式用の参照ファイルには第 5 の参照出力（302,400 B）と NHWC の写真入力（307,200 B）を順に追記する。nomi 側は第 5 の参照出力と写真入力だけを同じ順に連結して `CONFIG_NOMI_INT8_TEST_PATTERN=4` を使う。

検証アプリのサイズには ESP-IDF と比較コードを含む。モデルと参照は別パーティションに置く。`merged-binary.bin` はこれらに加え、ブートローダー、パーティション表、オフセット間の詰め物を含む。サイズやサイクルを再計測するときは、同じボードと設定で同じビルドディレクトリを使い、`nomi_inference.bin` とモデルを個別に比較する。測定結果にはメインタスクの最少空きスタックも記録した。[カーネル測定結果](kernel_results.json)

### 1コア版の Flash 使用量（09bff9e）

同じ ESP-IDF v5.5.2 の検証アプリでリンク後のサイズを比較した。単位はバイト。改善前は `b62690d`、改善後は `09bff9e`。通常版と行分割版は同じファームウェアを使える。

| 対象 | S3 | P4 rev3 |
|---|---:|---:|
| 改善前のアプリ本体 | 196,000 | 210,048 |
| 改善後のアプリ本体 | 216,064 | 227,536 |
| 改善後のアプリ本体、容量優先（固定入力） | 204,512 | 217,536 |
| 改善前のモデル | 2,681,760 | 2,681,760 |
| 改善後のモデル、通常版 | 2,656,608 | 2,661,776 |
| 改善後のモデル、行分割版 | 2,657,216 | 2,662,384 |

同じシフト列を複数の畳み込みが使うときは、モデル内に 1 コピーを置く。S3 のパラメータ領域で 5,168 B を節約し、端末は従来と同じ形式で参照する。モデルを含めた通常版の合計は改善前に比べて S3 が 5,088 B 減、P4 が 2,496 B 減。容量優先と行分割モデルを組み合わせると S3 が 16,032 B 減、P4 が 11,888 B 減になる。行分割の固定入力を容量優先で実行すると、速度優先に比べて S3 は 5.2%、P4 は 1.9% 多くゲストサイクルを使った。アプリとモデルは別パーティションに置くため、各パーティションに個別に収まる必要がある。同じ行分割モデルを Rust の最適化レベル `3`、`2`、`s`、`z` でリンクして比較した。両機種とも `s` が最小で、`z` より固定入力のサイクルも少なかった。リンク後の両 ELF の公開シンボルを調べると、nomi の C API は INT8 用の `nomi_i8_info`、`nomi_i8_run`、`nomi_i8_output` の 3 個のみだった。

### 写真を使った FP32 検証

バス写真とその左右反転を 320・640 に letterbox して比較した。行入力版と改善前の compact 版はホスト上で全 3,024,000 要素がビット単位で一致した。ONNX Runtime に対しては、320 の元写真と 640 の反転写真で、それぞれ 1 要素が既定の許容誤差を超えた。残りの 3,023,998 要素は許容誤差内。同じ画像を ONNX Runtime 1.24.2 の 4 つのグラフ最適化レベルで再計算したところ、超過は既定の `ORT_ENABLE_ALL` でのみ生じ、他の 3 レベルでは全要素が元の許容誤差内に収まった。640 の元写真は以前と同じ 5 件の検出枠とスコアを返した。`tools/verify_yolo.py MODEL.onnx --stream --input INPUT.f32` で任意の CHW 入力について 6 ヘッドを比較できる。個別の誤差、添字、参照値は測定結果に収録した。[測定値](kernel_results.json)

<a id="dual-core-benchmark"></a>

## 1コアと2コアの YOLO を比較する

ESP-IDF 5.5.2 と ESP-EMU 1.4.0 を使う。Nomi と公式 ESP-DL の両方で機種ごとの同じモデルと入力を使い、毎回6ヘッドを照合する。S3 は 160 MHz・8 MiB PSRAM、P4 は rev3・400 MHz・32 MiB PSRAM。Nomi は各入力で起動し直し、写真を各3回、合成入力4種類を各1回実行する。公式側は同じ起動内で入力を切り替え、写真と先頭の合成入力を各3回、他を各1回実行する。ゲストの `esp_timer` で推論呼び出しを囲み、前処理・NMS・照合を計測から外した。公式のパラメータ配置は既定値、Nomi の重みは Flash マップ。実機のキャッシュ・PSRAM 帯域・消費電力は今後の測定項目。[生データ](multicore_results.json)

5入力・2プラン・2機種の全組合せを `1ef8beb` で照合した。当時のカーネル `09dabab` では通常プランの写真を含む9組を再測定した。生データの各入力に、完走した版と各コア数の全測定値を記録している。

以下はリポジトリのルートで実行する。ESP-IDF の環境を有効化し、[機種別の Rust ツールチェーン](../docs/guide.ja.md) を用意する。写真の復元には Python の Pillow と NumPy を使う。

```sh
chip=s3
out="$PWD/target/bench-$chip"
mkdir -p "$out"
cargo build --release --locked -p nomi-host
curl -fL "https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798/models/coco_detect/models/$chip/coco_detect_yolo11n_320_s8_v1.espdl" -o "$out/model.espdl"
curl -fL https://raw.githubusercontent.com/ultralytics/assets/f87be446817321d32d1b6c0d4fec6d0ae1792f71/im/bus.jpg -o "$out/bus.jpg"
python3 tools/verify_int8.py "$chip" "$out/model.espdl" "$out" --bench-photo "$out/bus.jpg"
cp examples/esp-idf/sdkconfig.yolo-i8 "$out/defaults"
cat >> "$out/defaults" <<'CONFIG'
CONFIG_NOMI_DUAL_CORE=y
CONFIG_NOMI_BENCHMARK_FRAMES=3
CONFIG_NOMI_INT8_TEST_PATTERN=4
CONFIG
psram=8
if [ "$chip" = p4 ]; then
    echo 'CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n' >> "$out/defaults"
    psram=32
fi
idf.py -C examples/esp-idf -B "$out/build" -D IDF_TARGET="esp32$chip" \
  -D SDKCONFIG="$out/build/sdkconfig" -D SDKCONFIG_DEFAULTS="$out/defaults" \
  -D NOMI_YOLO_PACK="$out/$chip.q8" -D NOMI_YOLO_REFERENCE="$out/$chip-photo.bin" build merge-bin
python3 tools/check_qemu.py "$out/build" --esp-emu esp-emu --chip "esp32$chip" \
  --psram-mib "$psram" --marker 'nomi: YOLO PASS'
```

P4 は先頭を `chip=p4` にする。公式側は上の「公式 ESP-DL を使った INT8 の照合」のビルドで `-D NOMI_COMPARE_CORES=ON`、`-D MODEL_PACK="$out/model.espdl"`、`-D REF_PACK="$out/$chip-official.bin"` を指定する。どちらもシリアル・並列を同じファーム内で実行する。通常のアプリは `nomi_worker_create` を推論タスクから一度呼び、連続するフレームで使い回せる。コールバックは呼び出し側で実行される。同じ worker のコールバックからその worker を再取得すると相互待ちになる。[API の契約](../esp-idf/include/nomi.h)

`dual_rows.qnt` は2本のジョブが終了する前に入力領域を解放しないことを検査する。TLC は到達可能な5状態をすべて探索した。片方が終わっただけで解放する変種では古い入力を読む反例が出た。`projection_energy.qnt` は S3 の符号付き20ビット積和に使う上界、`output_filters.qnt` は出力チャネルの分割を検査する。数値の照合は実際の命令セットで行う。

```sh
quint verify verification/dual_rows.qnt --backend tlc --invariants exclusive fresh
quint test verification/projection_energy.qnt --backend typescript
quint test verification/output_filters.qnt --backend typescript
```

<a id="yolo-operator-profile"></a>

## YOLO の推論時間を演算と関数に分解する

YOLO11n 320 INT8 の通常プランを、上と同じ写真・同じ公式参照値で測った。2コアの計測付きフレームは S3 が313.667 ms、P4 が100.378 ms。下表の比率は呼び出し側が見た推論時間に対する割合で、各演算にワーカーの終了待ちを含む。右端はその演算群だけが2倍速くなり、ほかが同じだけかかる場合の全体速度比。全153演算・各フレームの時間と入力ハッシュを記録した。[生データ](yolo_profile_results.json)

| 演算群 | S3 時間・比率 | P4 rev3 時間・比率 | 局所2倍時の全体速度比（S3 / P4） |
| --- | ---: | ---: | ---: |
| 通常の密な3×3畳み込み | 133.637 ms・42.60% | 47.913 ms・47.73% | 1.271× / 1.313× |
| 結合する複数の入力を直接読む1×1畳み込み | 70.731 ms・22.55% | 21.447 ms・21.37% | 1.127× / 1.120× |
| 通常の密な1×1畳み込み | 45.914 ms・14.64% | 13.129 ms・13.08% | 1.079× / 1.070× |
| 入力を整列させる3×3畳み込み | 21.907 ms・6.98% | 6.774 ms・6.75% | 1.036× / 1.035× |
| 明示的なコピー | 3.624 ms・1.16% | 1.215 ms・1.21% | 1.006× / 1.006× |

最も長いのは両機種とも演算9（80×80×64、3×3、ストライド2、64出力チャネル）。次の2層は演算106・108（40×40×64、3×3、ストライド1、64出力チャネル）。入力を符号付き乱数に替えても、通常の密な3×3が S3 で44.33%、P4 で47.75%を占めた。計測の有無だけを変えた同一ファームの写真3回の中央値は、S3 が313.585 → 313.667 ms、P4 が100.348 → 100.378 ms。全フレームで302,400個の出力がバイト単位で公式値と一致した。

ELF を使って起動から照合完了までプログラムカウンタ（PC）をサンプリングすると、両機種で最も多く観測された Nomi 関数は `nomi_strip16` だった。4ティック周期でこの関数に帰属したサンプルの約87%が、積和と次のベクトルのロードをまとめる命令にあった。命令内のメモリ待ちと演算の内訳はこの観測では決まらない。この版は出力画素ごとにフィルタ先頭へ戻る。隣接する出力画素で重みを再利用した結果を次節に示す。対象3×3だけを仮に無コストにしても、写真全体の上限は S3 で1.74倍、P4 で1.91倍になる。[S3の内側ループ](../esp-idf/isa/s3.S) · [P4の内側ループ](../esp-idf/isa/p4.S)

再現には「1コアと2コアの YOLO を比較する」の設定に `CONFIG_NOMI_PROFILE_OPS=y` を追加し、新しいビルドディレクトリで `build merge-bin` する。最初の1回で演算数を数え、以降は計測なし・ありを交互に実行する。演算終了時に呼び出し側の時計をPSRAMに記録し、出力照合後にまとめて出力する。追加バッファは1演算4 B、153演算で612 B。プロファイルを有効にした検証アプリの増加は S3 が704 B、P4 が768 B。無効時は同じツールチェーンによる変更前のビルドと両機種とも同じバイト数だった。

```sh
cargo build --locked --release -p esp-profile -p nomi-host
target/release/esp-profile record "$out/cpu.json" --chip "esp32$chip" \
  --firmware "$out/build/merged-binary.bin" --elf "$out/build/nomi_inference.elf" \
  --psram-size "${psram}M" --trace-pc-period 4 --timeout 600s \
  --exit-on 'nomi: YOLO PASS' > "$out/uart.log"
target/release/esp-profile functions "$out/cpu.json"
target/release/esp-profile pcs "$out/cpu.json" nomi_strip16
python3 tools/profile_int8.py "$out/$chip.q8" "$out/uart.log" "$out/frame.json" --cores 2
target/release/esp-profile wall "$out/frame.json" 1 1 category
target/release/esp-profile wall "$out/frame.json" 1 1 name
```

PCの集計には起動・出力照合・アイドルも含む。アムダールの計算には、1回の推論に区間を限定した `frame.json` を使う。1コアを見る場合は `--cores 1` を選ぶ。PCトレースと演算トレースはそれぞれPerfettoでも開ける。汎用の収集・集計にはNomiのモデルも演算名も必要ない。[esp-profile の使い方と通常のCプログラムでの例](../tools/esp-profile/README.md)

<a id="conv-filter-reuse"></a>

## 密な畳み込みで隣接画素のフィルタ読み出しを減らす

同じフィルタを隣の画素に適用するとき、先頭の16バイトベクトル2本をPIEレジスタから再利用する。残りの重みは入力順に読み、途中の各行の最後の2積和で次の行の先頭を読み込む。最終行ではロードなしの積和で止める。入力・重みの行間隔は端でクリップされた幅から計算する。1行だけのストリップにも同じタイルループを使う。追加の作業バッファと重みの再パックは不要。

YOLO11n 320 INT8通常プランの写真1枚を、変更前 `af7cb29` と変更後 `8d5bae7` で比較した。上の2行は計測機能を無効にした各3回の中央値。下の2行は演算計測を有効にした2コアの同一フレーム内で、その種類の演算にかかった時間の合計。いずれもESP-EMUのゲスト時間。[入力別の比較・ファームサイズ・個別の試作](conv_filter_results.json)

| 区間 | S3 変更前 → 変更後 | P4 rev3 変更前 → 変更後 |
| --- | ---: | ---: |
| 推論全体・1コア | 591.759 → 581.879 ms | 194.531 → 190.633 ms |
| 推論全体・2コア | 313.577 → 308.633 ms | 100.341 → 98.391 ms |
| 密な3×3・32演算 | 133.637 → 129.751 ms | 47.913 → 46.361 ms |
| 密な1×1 | 45.913 → 44.956 ms | 13.129 → 12.764 ms |

2コアの計測付きフレームで、行アドレス計算とループ不変値の読み出しだけを変えると、S3は313.666 → 312.469 ms、P4は100.378 → 99.742 ms。複数行での重み再利用と行をまたぐロードを加えると309.888／98.819 ms、1行の経路にも適用すると308.718／98.429 msになった。最終版で最も重い演算は引き続きストライド2の演算9で、14.804／5.476 ms。演算9・106・108の3個で推論全体の14.2%／16.5%を占める。ストライド別に合計すると、密な3×3のうちストライド1の26層で76.026／26.805 ms、ストライド2の6層で53.725／19.556 ms。仮にストライド1の26層を2倍速くできれば、写真1枚の推論は1.14倍／1.16倍になる。

入力の受容野がバイト単位で同じ場合に隣接する出力を複製する案も調べた。連続する2・4・8・16画素をまとめ、各層で省ける画素の割合にその層の時間を掛けると、写真の推論全体で最大0.60%／0.63%相当だった。これは一致検出と複製のコストを除いた試算。符号付き乱数と交互の極値では再利用できる組がなかったため、実装には含めなかった。

量子化・積和順序は従来どおり。2機種、3プラン、5入力、1・2コアの全60条件で各302,400出力がESP-DL由来の参照値にバイト単位で一致した。2コアの所要時間の短縮幅は、15条件でS3が1.35～1.59%、P4が1.71～1.96%。写真は各3回の中央値、合成入力は各1回。2コア対応の通常版アプリはS3で232,896 → 232,928 B、P4で241,696 → 241,744 B。モデルと参照データは別パーティションに置いた。

境界を再現するには次を実行し、生成した `model.q8` と `reference.i8` を上のESP-IDF検証アプリに渡す。入力設定は `CONFIG_NOMI_INT8_TEST_PATTERN=0`。S3は `chip=s3` にする。高さ5・幅7・16入力チャネル・パディング2の3×3で、有効な行と列が1～3になる全組合せを照合する。既存の `requant_fixture` では丸めの境界と全256入力・全4列のルックアップ表を照合できる。

```sh
chip=p4
cargo run --locked --release -p nomi-host --example width_fixture -- "$chip" clipped3 "target/clipped-$chip"
cargo run --locked --release -p nomi-host --example requant_fixture -- "$chip" "target/rounding-$chip"
quint test verification/conv_strips.qnt --backend typescript
```

Quintの `filterPipelineTest` は1～4タイル、1～3行、1～3出力画素、0・16・32ベクトルの行間ギャップで、読み出した重みのアドレスと積和の順序を検査する。行間ギャップの加算を1積和遅らせた変種では検査が失敗する。実際の命令と融合した活性化の動作はエミュレーター上の数値照合で確認した。

<a id="conv-three-rows"></a>

## YOLO11n の直接 INT8 3×3で行ループと重みの配置を比較する

同じ `4149e45` から2案を個別に試した。1案目は有効な入力が3行で、重みの行間に隙間がないストリップを選ぶ。16出力を計算するたびに繰り返していた行数の判定と、値がゼロの行間隔の加算を省いた。例えば64入力から16出力を求める1画素には 3×3×64 = 576 命令分の16レーン積和がある。展開してもその本数と重みのアドレス列、量子化は同じ。入力の端で一部の列・行が欠ける場合は既存の汎用ループが処理する。2案目は64入力チャネルまでの3×3について、16出力分のフィルターを内部 RAM に一度コピーし、そのブロックが受け持つ全画素で使った。32演算中27個の形状がこの上限に収まる。両コアが同時に使えるよう、検証アプリに9,216 Bの領域を2個と、それぞれの使用中フラグを用意した。コピーと領域の取得・返却は計時に含めた。[行ループの実装](../esp-idf/isa/strip_rows.inc) · [Espressif のベクトル積和命令の説明](https://developer.espressif.com/blog/2024/12/pie-introduction/)

| バス写真1枚、モデル全体 | 基準 (ms) | 3行展開 (ms) | 内部 RAM へのコピー (ms) |
| --- | ---: | ---: | ---: |
| S3、1コア | 581.119 | **577.677** | 585.240 |
| S3、2コア | 307.025 | **305.258** | 310.427 |
| P4 rev3、1コア | 191.733 | **190.207** | 192.980 |
| P4 rev3、2コア | 98.889 | **98.120** | 100.080 |

3行展開を `771314c` でランタイムに採用した。2コアで密な3×3の32演算を合計すると、S3 は 130.178 → 128.416 ms、P4 は 46.551 → 45.766 ms。アリーナは 716,800 B、追加の作業バッファは 0 B。ワーカーの確保量は 4,748 B。写真で観測したワーカースタックの最小空きは S3 が 1,448 → 1,320 B、P4 が 2,264 B。計測付きアプリは S3 が 251,232 → 251,744 B、P4 が 254,256 → 254,784 B。内部 RAM へのコピーは同じ32演算で 133.349 / 47.680 ms を要した。実機でフラッシュのキャッシュミスにかかる時間は未計測。[各フレーム・演算・バイナリサイズ](conv_three_rows.json)

ESP-EMU 1.4.0、ESP-IDF 5.5.2、S3 は 160 MHz・8 MiB PSRAM、P4 rev3 は 400 MHz・32 MiB PSRAM。公式の量子化済みモデルと写真を両案に渡し、ウォームアップ後の通常フレーム3回の中央値を比較した。演算別時間は交互に取ったプロファイルフレームで集計した。採用版では写真と4種の合成入力を使い、1コア・2コアの各フレームで全302,400出力が ESP-DL の参照とバイト一致した。同じビルド条件で取り直した4種の合成入力でも、2コアの中央値は S3 で 0.54～0.57%、P4 で 0.77～0.79% 短くなった。パディング2の `clipped3` でも両機種の全2,016出力が独立した直接畳み込みの参照と一致した。MobileNetV2 の猫写真は2コアで 135.518 / 47.526 ms、各1,000出力が一致した。

再現には下のモデル全体の計測手順で YOLO11n の通常プラン、写真入力、3組の通常・演算別計測を選ぶ。内部 RAM の試作は `4149e45` の別のチェックアウトで `git apply /absolute/path/to/conv_filter_staging.patch` を実行して同じ手順でビルドする。Quint の `filterPipelineTest` では、3行・重みの行間隔ゼロの組を含め、次行の先頭から最終積和までのオペランドを確認できる。[試作用パッチ](conv_filter_staging.patch) · [モデル全体のビルド手順](#mobilenetv2-benchmark) · [境界入力と Quint の手順](#conv-filter-reuse)

<a id="conv-rgb-cursor"></a>

## YOLO11n の RGB 先頭層と密な3×3の入力アドレスを個別に測る

RGB の3×3では、16出力に対する重みベクトルは1行9本、合計27本ある。最初の2本を画素間で保持し、先頭2行は最後の2回の積和で次行の重みを読む。最終行は27本目で読み終える。密な畳み込みでは、各窓の最終ロードが進めた入力ポインタに、次の窓までの差分を加える。どちらも各出力の積和数・加算順・丸めを保ち、作業バッファを追加しない。[RGB の積和とロード](../esp-idf/isa/rgb_rows.inc) · [Espressif の PIE 命令解説](https://developer.espressif.com/blog/2024/12/pie-introduction/)

| YOLO11n 320・バス写真、全体 (ms) | 基準 | RGB のみ | 密な畳み込みのみ | 両方 |
| --- | ---: | ---: | ---: | ---: |
| S3・1コア | 577.677 | 574.539 | 576.811 | 573.673 |
| S3・2コア | 305.258 | 303.739 | 304.828 | 303.290 |
| P4 rev3・1コア | 190.207 | 189.013 | 189.850 | 188.656 |
| P4 rev3・2コア | 98.120 | 97.531 | 97.949 | 97.343 |

2コアの演算別計測では、先頭層が S3 で 12.562 → 10.990 ms、P4 で 3.523 → 2.927 ms。密な3×3の32演算合計はそれぞれ 128.414 → 127.943 ms、45.766 → 45.599 ms。MobileNetV2 224 の猫写真を同じランタイムで測ると、推論全体は S3 で 135.518 → 134.174 ms、P4 で 47.526 → 46.950 ms になった。

YOLO11n のアリーナは 716,800 B、MobileNetV2 は 1,505,280 B。ワーカー確保量は両方で 4,748 B。YOLO11n 写真でのワーカースタックの最小空きは S3 が 1,320 → 1,528 B、P4 が 2,264 → 2,264 B。計測付きアプリのサイズは S3 が 251,744 → 251,840 B、P4 が 254,784 → 254,880 B。モデルと参照値は別パーティションに置いた。

基準は `f4ea30f`、RGB のみは `7e129d9`、両方は `3aa26f9`。密な畳み込みのみの再現には、基準のチェックアウトに `git diff 7e129d9 3aa26f9 -- ffi/src/pie.rs esp-idf/isa | git apply` を適用する。全モデル計測は下記の通常プラン・速度優先ビルド・写真設定で、ウォームアップ後に1コア・2コアそれぞれ3組の通常フレームと計測フレームを実行した。合成入力では写真設定の参照パーティションを、その入力に対応する期待出力と入力バイト列に差し替える。最終版は両機種・5入力・両コア数で、YOLO11n の302,400出力と MobileNetV2 の1,000出力が ESP-DL の記録とそれぞれ完全一致した。時間はすべて ESP-EMU 1.4.0 のゲスト時間。[全サンプルとメモリ](conv_rgb_cursor.json) · [ESP-DL 側の同条件の記録](mobilenetv2_kernel_results.json) · [全モデルの再現手順](#mobilenetv2-benchmark)

最終版の入力別の2コア速度比は次のとおり。各値は同じ入力に対する ESP-DL 時間 ÷ Nomi 時間。ESP-DL 側は上記の保存済みサンプルを使用した。

| 2コア | 固定パターン | 符号付き乱数 | 交互の極値 | 全ゼロ | 写真 |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11n・S3 | 1.238× | 1.199× | 1.216× | 1.238× | 1.236× |
| YOLO11n・P4 rev3 | 1.243× | 1.243× | 1.243× | 1.243× | 1.243× |
| MobileNetV2・S3 | 1.054× | 1.074× | 1.072× | 0.956× | 1.072× |
| MobileNetV2・P4 rev3 | 1.076× | 1.076× | 1.076× | 1.076× | 1.076× |

境界ケースは `width_fixture` で `rgb3` と `clipped3` をそれぞれ作成し、入力設定0で照合できる。`rgb3` は幅19・3入力・32出力で、入力の行ストライドは57 B。出力では1画素に16チャネルを書き、続く16 Bを飛ばして次の画素の同じチャネルに進む。両機種で RGB の12,096出力と密な畳み込みの2,016出力が、スカラー参照実装と一致した。`quint test verification/conv_strips.qnt --backend typescript` の `rgbRowsTest` は各行のバイト回転と27本の重みの順序を、`denseCursorTest` はクリップを含む走査後のカーソルを検査する。末尾で重みを余分に1本読む変種と、消費量に行ピッチを1回余分に足す変種はそれぞれ対応する検査に失敗した。

<a id="dense-filter-certificate"></a>

## S3 の累積器に収まるフィルターをコンパイル時に判定する

S3 の INT8 畳み込みでは、16出力のどれかが20ビット累積器からあふれる可能性があれば、入力範囲の検査や途中和の分割が必要になる。量子化後の重みはコンパイル時に既知なので、ホストで各出力について `abs(丸め込み済みのバイアス) + 128 × Σ abs(重み) ≤ 524287` を調べられる。16出力すべてで成立すれば、入力が −128 の場合も、画像端でタップを省いた場合も、すべての途中和が収まる。ホストは既存の3×3用エネルギー上限欄に `u32::MAX` を書き、S3 はこのブロックの入力・重みの走査を省く。1×1の符号別上限には従来の判定を使う。[ホストの判定](../host/src/espdl/energy.rs) · [Quint の境界検査](projection_energy.qnt) · [Espressif の累積器仕様](https://developer.espressif.com/blog/2024/12/pie-introduction/)

YOLO11n の密な3×3は32層・124ブロックで、うち47ブロックを事前判定できた。時間の長い演算9・106・108では各4ブロックすべてが該当する。別案として、16レーンの重みがすべてゼロのベクトルを数えた。ゼロは S3 で91,296組中3組、P4 で0組。パディングを考慮した S3 の削減可能量は、密な3×3のベクトル積和29,179,936回中523回（0.0018%）なので、スキップの実装は見送った。[ベクトル数を再計算するスクリプト](mac_trials/dense_filters.py)

| 写真、変更前 → 変更後 | 1コア (ms) | 2コア (ms) | 2コア ESP-DL / Nomi |
| --- | ---: | ---: | ---: |
| YOLO11n 320・S3 | 573.674 → 571.871 | 303.290 → 301.517 | 1.243× |
| YOLO11n 320・P4 rev3 | 188.656 → 188.656 | 97.343 → 97.343 | 1.243× |
| MobileNetV2 224・S3 | 236.410 → 236.166 | 134.174 → 134.009 | 1.073× |
| MobileNetV2 224・P4 rev3 | 87.693 → 87.693 | 46.950 → 46.950 | 1.076× |

同じ入力を復元し、ESP-EMU 1.4.0 のゲスト時間で通常フレーム3回の中央値を取った。S3 の密な3×3の2コア合計は 127.947 → 126.215 ms、演算9は 14.558 → 14.385 ms。合成4入力での2コア検出時間の短縮幅は 1.746～1.780 ms。両機種とも5入力・1コア・2コアの全フレームで、検出器の302,400出力と分類器の1,000出力が ESP-DL の保存済み参照とバイト単位で一致した。比較表の ESP-DL 欄は同環境での保存済み計測を使った。[入力別の全サンプル](dense_certificate_results.json) · [ESP-DL の記録](mobilenetv2_kernel_results.json)

S3 の旧パックと新ランタイムは写真で 303.202 ms、新パックと旧ランタイムは 303.290 ms（2コア）。モデルの長さは2,657,344 Bで、47個の上限値欄の187 Bだけが変わった。アリーナは716,800 B、ワーカー確保量は4,748 B。今回同じ設定で再ビルドした S3 の計測付きアプリは 251,712 → 251,568 B、同じ写真でのワーカースタック最小空きは 1,528 → 1,420 B。P4 のパックはバイト単位で同一だった。

判定の分岐をストリップ走査と同じ関数に追加した最初の試作では、S3 の MobileNetV2 が 134.174 → 134.692 ms に悪化した。採用版はブロックごとの判定を独立した関数に置く。基準は `ec8b96b`、採用版は `23b0bd2`。両方を下記の通常プラン・速度優先設定でビルドして比較できる。ベクトル数の再計算には `python3 verification/mac_trials/dense_filters.py MODEL.q8 --binary target/release/nomi-host` を使う。[ビルドと写真入力の準備](#mobilenetv2-benchmark)

新コンパイラで ESP-DL カタログの52モデルを通常・省メモリの両プランに変換し、ホスト実行の出力ハッシュが全104条件で一致した。Rust のワークスペーステストは既定・全機能で各86件が通った。`quint test verification/projection_energy.qnt --backend typescript` の9件も通り、上界の128を127に置き換えた変種では `unrestrictedDenseTest` が失敗した。[カタログ照合の手順](#espdl-model-catalog)

<a id="mobilenetv2-benchmark"></a>

## MobileNetV2 と YOLO11n を ESP-DL とモデル全体で比較する

### 16入力の1×1＋ReLU と積和数削減の実験（b4d6fdd）

写真・2コアで MobileNetV2 は S3 が 138.010 → **135.519 ms**、P4 が 48.466 → **47.526 ms**。112×112 の16→96層で画素ループの制御とストライド計算を減らした。検証アプリは各144 B増えた。YOLO11n は S3 が 306.689 → 307.025 ms、P4 が 98.880 → 98.889 ms。別途、実際の中間活性でゼロスキップと整数 Winograd の2種類の配置を比較した。[形状別の採否・再現手順](mac_trials/README.md) · [入力別の計測値](mac_trials/results.json)

### MobileNetV2 の計測（5ac365c）

学習済み MobileNetV2 S8 の全層を、Nomi の変更前 `ecd937e`、変更後 `5ac365c`、公式 ESP-DL 3.3.16 で実行した。各機種で同じモデル・同じ入力を両ランタイムに渡し、全1,000出力をバイト単位で確認した。下表は2コアでのゲスト時間（ms）。Nomi は入力ごとに通常計測3回の中央値、ESP-DL は固定パターンと写真が各3回の中央値、残りの合成入力が各1回。ESP-IDF 5.5.2・ESP-EMU 1.4.0、S3 は160 MHz・8 MiB PSRAM、P4 rev3 は400 MHz・32 MiB PSRAM。[全サンプル・ハッシュ・演算別プロファイル](mobilenetv2_kernel_results.json)

| 入力 | Nomi S3 | ESP-DL S3 | Nomi P4 | ESP-DL P4 |
| --- | ---: | ---: | ---: | ---: |
| 固定パターン | 140.296 | 143.836 | 48.469 | 50.519 |
| 符号付き乱数 | 137.767 | 143.836 | 48.468 | 50.519 |
| 極値の帯 | 137.995 | 143.831 | 48.468 | 50.521 |
| 全ゼロ | 154.313 | 143.840 | 48.469 | 50.524 |
| 猫写真 | 138.010 | 143.837 | 48.466 | 50.524 |

猫写真での旧 Nomi 比は S3 が 256.433 → **138.010 ms**、P4 が 68.099 → **48.466 ms**。最初に計測した Nomi（`f06607c`）との速度比は S3 が13.04倍、P4 が12.81倍。ESP-DL との速度比は両機種で1.042倍だった。S3 では入力から決まる中間活性の範囲に応じて20ビット累積器を使える範囲が変わる。全ゼロ入力では ESP-DL が先行する。実機での順位、ImageNet 上の top-1 精度、消費電力は未計測。

| 2コア・写真、演算計測フレームの内訳 | S3 変更前 → 後 | P4 変更前 → 後 |
| --- | ---: | ---: |
| RGB の3×3先頭層 | 22.568 → 7.093 ms | 10.057 → 2.840 ms |
| 56×56、144→24の1×1 | 16.993 → 4.022 ms | 2.080 → 1.372 ms |
| depthwise 3×3 全層 | 61.733 → 34.252 ms | 21.088 → 12.669 ms |
| 7×7、960→320の1×1 | 32.943 → 3.690 ms | 1.377 → 1.381 ms |

変更後も1×1畳み込み（整列付きと分類層を含む）は S3 で94.051 ms（68.1%）、P4 で32.508 ms（67.0%）を占める。この部分だけを2倍速くし、残りの時間が一定なら、モデル全体の速度向上は S3 で1.52倍、P4 で1.50倍と見積もれる。

RGB の入口と24出力チャネルの1×1では、各16チャネルブロックが最終出力に直接書く。末尾が8チャネルなら8バイトだけ書く。depthwise 3×3 の内部画素では4本の重みをレジスタに保持し、現在の積和命令で次の画素または重みも読み込む。GlobalAverage は16チャネルの和をまとめて求め、従来の倍率と丸めを適用する。[カーネル](../esp-idf/isa) · [出力範囲のテスト](../src/qgraph/block.rs)

S3 の広い1×1では、コンパイラが出力レーンごとに重みの正成分と負成分の二乗和を求める。入力の符号が揃っていれば、どの途中和も一方の符号の重みだけで上側または下側から抑えられる。符号が混在すれば、全重みの二乗和は大きい方の2倍以下になる。この条件と入力画素の二乗和から、丸め用バイアスを含めて20ビット以内に収まるかを判定する。収まらないブロックには既存の範囲検査と分割積和を使う。短いフィルターは `タップ数 × 128²` で安全を証明できれば重みの走査を省く。[ホスト側](../host/src/espdl/energy.rs) · [S3 の判定](../ffi/src/pie/s3.rs) · [Quint の数値境界検査](projection_energy.qnt)

アリーナは S3・P4 とも **1,505,280 B**、ワーカーの内部ヒープは **4,748 B**。S3 モデルは安全判定用の値で 1,472 B増え、P4 モデルのサイズと SHA-256 は前回と一致した。計測付き検証アプリは S3 が 247,136 → 251,136 B、P4 が 251,296 → 254,112 B。S3 の旧パックでも新しいランタイムで全出力が一致した。新しい安全判定を利用するには元のモデルを再コンパイルする。再現には下の同じビルド手順を使える。[モデル全体の1・2コア比較](../README.md#nomi-and-esp-dl-on-two-int8-models)

Rust のテストは既定構成と全機能構成で各85件が通った。Quint の3仕様で、チャネル境界・入力の二乗和・累積器に関する17件の検査が通った。ホスト側でも ESP-DL の52モデルすべてで、通常プラン・省メモリプランともに基準出力と一致した。[ホストでの再現手順](#espdl-model-catalog)

合成入力を同じ計測用ファームで再現する場合は、下の手順で作成した `official.bin` から対象出力を取り出し、同じ入力生成器で作ったバイト列を後ろに付ける。例は全ゼロ入力（番号3）。`NOMI_YOLO_REFERENCE` を `"$out/control.bin"` に替えて Nomi をビルドする。

```sh
PYTHONPATH=tools python3 - "$out" 3 <<'PYCONTROL'
from pathlib import Path
import sys
from int8_inputs import input_bytes
directory, pattern = Path(sys.argv[1]), int(sys.argv[2])
bank = (directory / "official.bin").read_bytes()
expected = bank[1000 * pattern : 1000 * (pattern + 1)]
(directory / "control.bin").write_bytes(expected + input_bytes(pattern, 224 * 224 * 3))
PYCONTROL
```

### 初回の全モデル比較（8e11d22）

対象は ESP-DL 3.3.16 の ImageNet MobileNetV2 S8（224×224）と COCO YOLO11n S8（320×320）。以下は同じ機種の同じモデルと量子化済み写真を Nomi `8e11d22` と ESP-DL で実行した結果。ESP-EMU 1.4.0、ESP-IDF 5.5.2、速度優先ビルド、32 MiB Flash。S3 は 160 MHz・8 MiB PSRAM、P4 rev3 は 400 MHz・32 MiB PSRAM。Nomi は通常の常駐入力プランと Flash マップの重み、ESP-DL は既定のパラメータ配置を使用した。[全サンプル・照合ハッシュ・演算別時間](mobilenetv2_results.json)

| モデル | 機種 | ESP-DL 2コア | Nomi 2コア | ESP-DL 時間 ÷ Nomi 時間 | ESP-DL 比10倍に必要な時間 |
| --- | --- | ---: | ---: | ---: | ---: |
| YOLO11n | S3 | 374.840 ms | 310.237 ms | 1.21× | 37.484 ms |
| YOLO11n | P4 | 120.997 ms | 99.065 ms | 1.22× | 12.100 ms |
| MobileNetV2 | S3 | 143.837 ms | 256.433 ms | 0.56× | 14.384 ms |
| MobileNetV2 | P4 | 50.524 ms | 68.099 ms | 0.74× | 5.052 ms |

表は前処理済み写真の推論呼び出しを `esp_timer` で計った各3回の中央値。Nomi はウォームアップ後、各コア数で通常計測と演算別計測を3組交互に行い、通常計測だけを採用した。ESP-DL は同じ起動内で各コア数について4種類の合成入力を試したあと、写真を3回実行した。入力準備・モデル構築・出力照合・top-k・NMS は計時外。分類器は公式サンプルの猫写真を Pillow 12.1.1 で RGB・224×224 に bilinear resize し、各色の平均と標準偏差、入力指数 −6 で量子化した。検出器は既存のバス写真の letterbox。写真に加え、固定パターン・符号付き乱数・極値・全ゼロの4入力でも、両ランタイム・両コア数で分類器の全1,000バイトと検出器の6ヘッド全302,400バイトを照合した。これらは固定入力での数値一致の検査で、データセット上の top-1 精度や mAP は測っていない。Espressif の実機表では MobileNetV2 の2コア推論は S3 が389.7 ms（240 MHz）、P4 が125.1 ms（400 MHz）。上表の倍率はすべて同じエミュレーター内の計測から求めた。[公式実機表](https://github.com/espressif/esp-dl/blob/1fedcc4a67ce1dcedb7132526df2e089d2d6f798/models/imagenet_cls/README.md#model-latency)

### 初回の MobileNetV2 で何が効いたか

変更前の Nomi `f06607c` では、RGB の入口と 56×56×24 → 144 の1×1畳み込み2層だけで、2コア時間の S3 67.2%、P4 75.8% を占めていた。24入力チャネルの端数8チャネルを PIE 命令で積和し、RGB と端数出力チャネルの重みをホストでブロック化した。S3 では全結合に相当する1画素の畳み込みで、符号付き20ビット累積の安全範囲判定を出力フィルター間で再利用する。さらに、256入力すべてで表が `max(x, 0)` と一致する場合に限り、丸めた出力にベクトル最大値命令を適用する。[重みの配置](../host/src/espdl/mod.rs) · [S3・P4 の命令列](../esp-idf/isa) · [20ビット累積の境界検査](qacc.qnt)

| 累積した変更、写真の2コア中央値 | S3 | P4 |
| --- | ---: | ---: |
| 変更前の Nomi | 1,799.244 ms | 620.652 ms |
| 端数8チャネルの SIMD と端数ブロックのスカラー処理 | 764.977 ms | 190.931 ms |
| RGB の入口もパック | 526.760 ms | 112.356 ms |
| 端数出力のパックと1画素の累積範囲判定 | 339.435 ms | 78.182 ms |
| ReLU のベクトル化まで | **256.433 ms** | **68.099 ms** |

同じ写真・同じ出力で、旧 Nomi 比は S3 **7.02×**、P4 **9.11×**。アリーナは両機種とも 1,505,280 B、2コア用ワーカーは内部ヒープ 4,748 B。パックの増分は S3 が1,744 B、P4 が2,016 B。計測付き検証アプリの増分は S3 が1,936 B、P4 が1,792 B。新しい重み配置と ReLU 表現を使うには、ファームを更新し、元の `.espdl` を再コンパイルする。旧パックでも新ランタイムは同じ出力を返し、2コア時間は 684.487 / 192.087 ms だった。YOLO11n の今回の通常プランは 716,800 B。従来の検証では2コアで 308.6 / 98.4 ms を記録しており、今回の YOLO の値には MobileNetV2 と同程度の短縮は現れていない。[以前の YOLO 計測条件](#conv-filter-reuse)

### 初回計測で見えた10倍の目標までの距離

`8e11d22` の MobileNetV2 は2コアの1×1畳み込み（整列付きと分類層を含む）に S3 が164.925 ms、P4 が33.910 ms を使う。depthwise 3×3 はそれぞれ61.736 / 21.088 ms。1×1だけを2倍速くしても、他が一定なら全体は S3 が約1.47倍、P4 が約1.33倍になる。YOLO11n では通常の密な3×3だけで130.084 / 46.564 msを使う。こちらは重みの再利用とメモリからの読み出しを調べる対象になる。[演算群ごとの内訳](mobilenetv2_results.json)

MobileNetV2 の空間方向の1×1畳み込みは34層で、`高さ × 幅 × 入力チャネル × 出力チャネル` の合計は **267,939,840 MAC**。これだけを上表の10倍の時間内に収めるには、2コアが均等に働いても、1コア・1サイクルあたり S3 で約58、P4 で約66 MAC を要する。仮に各コアが毎サイクル16要素の積和を1命令実行でき、ロード・保存・丸め・他の全層にかかる時間をゼロとしても、この直接畳み込みには52.33 / 20.93 ms かかる。これは指定した命令スループットでの試算。10倍を狙うには、実機の命令スループットとメモリ待ちを確認しながら、同じ出力で省略できる積和の数も評価する必要がある。

### 同じ比較を再現する

リポジトリのルートから実行する。ESP-IDF 5.5.2 の環境、機種別 Rust ツールチェーン、ESP-EMU 1.4.0、Pillow 12.1.1 を用意する。以下の `espdl` を ESP-DL のチェックアウトの絶対パスに設定する。YOLO11n には[検出器の入力生成手順](#dual-core-benchmark)を使い、下の2つのビルドに対応するモデル・参照ファイルを渡す。

```sh
chip=s3                            # P4 は chip=p4
espdl=/absolute/path/to/esp-dl
test "$(git -C "$espdl" rev-parse HEAD)" = 1fedcc4a67ce1dcedb7132526df2e089d2d6f798 || exit 1
out="$PWD/target/mobilenet-$chip"
mkdir -p "$out"
cargo build --release --locked -p nomi-host
python3 tools/prepare_mobilenet_bench.py "$chip" "$espdl" "$out"
cp examples/esp-idf/sdkconfig.yolo32 "$out/nomi.defaults"
cat >> "$out/nomi.defaults" <<'CONFIG'
CONFIG_ESP_MAIN_TASK_STACK_SIZE=8192
CONFIG_NOMI_DUAL_CORE=y
CONFIG_NOMI_PROFILE_OPS=y
CONFIG_NOMI_INT8_TEST_PATTERN=4
CONFIG_NOMI_BENCHMARK_FRAMES=3
CONFIG
sed -e 's/0x380000/6M/' -e 's/0x270000/2M/' verification/espdl/partitions.csv > "$out/benchmark.csv"
sed -e 's/8MB/32MB/' -e "s@partitions.csv@$out/benchmark.csv@" verification/espdl/sdkconfig.defaults > "$out/official.defaults"
psram=8
if [ "$chip" = p4 ]; then psram=32; fi
for cfg in "$out/nomi.defaults" "$out/official.defaults"; do
    echo 'CONFIG_COMPILER_OPTIMIZATION_PERF=y' >> "$cfg"
    if [ "$chip" = p4 ]; then echo 'CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n' >> "$cfg"; fi
done
idf.py -C examples/esp-idf -B "$out/nomi" -D IDF_TARGET="esp32$chip" \
  -D SDKCONFIG="$out/nomi/sdkconfig" -D SDKCONFIG_DEFAULTS="$out/nomi.defaults" \
  -D NOMI_YOLO_PACK="$out/model.q8" -D NOMI_YOLO_REFERENCE="$out/photo.bin" build merge-bin
idf.py -C verification/espdl -B "$out/official" -D IDF_TARGET="esp32$chip" \
  -D SDKCONFIG="$out/official/sdkconfig" -D SDKCONFIG_DEFAULTS="$out/official.defaults" \
  -D EXTRA_COMPONENT_DIRS="$espdl/esp-dl" -D NOMI_COMPARE_CORES=ON \
  -D MODEL_PACK="$espdl/models/imagenet_cls/models/$chip/imagenet_cls_mobilenetv2_s8_v1.espdl" \
  -D REF_PACK="$out/official.bin" build merge-bin
python3 tools/check_qemu.py "$out/nomi" --esp-emu esp-emu --chip "esp32$chip" \
  --psram-mib "$psram" --marker 'nomi: YOLO PASS' > "$out/nomi.log"
python3 tools/check_qemu.py "$out/official" --esp-emu esp-emu --chip "esp32$chip" \
  --psram-mib "$psram" --marker 'nomi: official PASS' > "$out/official.log"
python3 tools/profile_int8.py "$out/model.q8" "$out/nomi.log" "$out/profile.json" --cores 2
```

<a id="int8-column-benchmark"></a>

## 1行の畳み込みと7×7の点ごとの畳み込みを2コアで測る

従来の行分割では、高さ1の畳み込みは片方のコアだけで実行される。幅方向に分けると、2コアが入力の境界付近を読み、出力の別々の位置に書ける。パディングのない1×1・ストライド1の密な畳み込みは各画素が独立なので、画像の行をまたいで分割できる。7×7なら21対28画素だった分担が24対25画素になる。どちらもテンソルのコピーや追加の作業領域を必要としない。この比較のきっかけは、P4実機で幅分割とフィルタ再利用の寄与を個別に測ったHosi121のPRだった。[ESP-DL #333](https://github.com/espressif/esp-dl/pull/333)

以下は変更前 `f396ff4` と変更後 `db7a687` に同じモデルファイルと入力を渡した2コアのゲスト時間。上記と同じエミュレーター設定で各3回の中央値を使った。TDNNは公式3秒モデルにある dilation 1 の3層の形状を取り出し、生成した重みで測った。MobileNetV2は両機種の公式モデルから該当する8層すべてを抽出し、学習済みの重み、バイアス、指数、ReLUを保存した。8層の合計は各層を個別実行した中央値の和。どちらの層テストも固定入力を使う。YOLOのみモデル全体を実行した。[各フレームの時間・モデルと参照出力のSHA-256](conv_width_results.json)

| 対象 | S3 変更前 → 変更後 | P4 rev3 変更前 → 変更後 |
| --- | ---: | ---: |
| TDNN 300位置、幅5、80→256チャネル | 14.078 → 7.464 ms | 5.345 → 2.708 ms |
| TDNN 286位置、幅1、256→256 | 9.132 → 4.912 ms | 3.412 → 1.739 ms |
| TDNN 286位置、幅1、256→800 | 28.494 → 15.287 ms | 10.650 → 5.401 ms |
| MobileNetV2 7×7の8層合計 | 69.399 → 65.494 ms | 9.617 → 8.494 ms |
| YOLO11n 320、通常プラン、写真 | 315.029 → 314.308 ms | 100.609 → 100.341 ms |

公式YOLO11n 320の通常・省メモリ・ストリームの各プランで `Conv` と `AlignedConv` を列挙すると、対象候補は順に74・82・91個あり、今回の分割条件を満たすものは各0個だった。通常プランの写真のジョブ数も変わらなかった。リンク後の検証アプリは2コア対応でS3が832 B増、P4が544 B増。1コア専用では両方544 B増。3種のYOLOプランのモデルサイズとアリーナサイズは従来どおり。ワーカーは両機種とも内部ヒープを4,748 B使用した。3プラン×5入力で302,400個の出力が各フレームとも公式値にバイト単位で一致した。メインタスクのスタック空きは最小でS3が324 B、P4が1,320 Bだった。[従来のプランと照合結果](int8_stream_results.json) · [今回のサイズと入力別の照合](conv_width_results.json)

幅の下限は小さな層で決めた。128→256チャネルで2・3画素だけを2コアに配ると、同じ試作ファーム内の1コア実行よりS3で10・11 µs、P4で各5 µs遅かった。4・8画素では両機種で短くなった。高さ1では出力幅4以上かつ既存の仕事量しきい値65,536積和相当を満たすときに分ける。直列でも入力の縦横を入れ替えて既存の行分割を使う案は、P4の幅5の層の1コア時間が5.343 msから8.378 msに延びたため見送った。

再現にはリポジトリのルートで以下を実行する。公式層の抽出には `flatc`（計測時は2.0.8）とNumPyが必要。期待値は64ビット整数で計算し、S3とP4それぞれの丸めを適用する。公式モデルのダウンロードとビルド結果は `target/` に置く。

```sh
chip=p4
out="$PWD/target/width-$chip"
upstream=https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798
mkdir -p "$out"
cargo build --locked --release -p nomi-host
cargo run --locked --release -p nomi-host --example width_fixture -- "$chip" tdnn5 "$out/tdnn5"
curl -fL "$upstream/esp-dl/fbs_loader/espdl.fbs" -o "$out/espdl.fbs"
curl -fL "$upstream/models/imagenet_cls/models/$chip/imagenet_cls_mobilenetv2_s8_v1.espdl" -o "$out/mobile.espdl"
python3 verification/mobile_pointwise.py "$chip" "$out/mobile.espdl" "$out/espdl.fbs" "$out/mobile"
quint test verification/dual_rows.qnt --backend typescript
```

上の「1コアと2コアの YOLO を比較する」と同じ検証アプリで、新しいビルド先を使う。設定は `CONFIG_NOMI_INT8_TEST_PATTERN=0`、`CONFIG_NOMI_DUAL_CORE=y`、`CONFIG_NOMI_BENCHMARK_FRAMES=3`。測る層のディレクトリ（例 `$out/mobile/0` や `$out/tdnn5`）の `model.q8` を `NOMI_YOLO_PACK` に、`reference.i8` を `NOMI_YOLO_REFERENCE` に渡す。MobileNetV2の検証用モデルは1回の畳み込みの結果を6つの出力記述子で参照する。Quintは幅1〜24、収まるすべてのカーネル幅、ストライド1〜4で、分割後に各出力が元の入力要素を読み、両コアの書き込み先が重ならないことを検査する。さらに高さ3〜13の奇数、幅2〜16の1×1畳み込みで、各画素が元の座標を保ち、コア間の画素数の差が1以下になることを調べる。

### 容量優先ビルドの効果（マルチコア導入時の計測）

同じ INT8 フルプランと写真で、1コア専用にビルドしたアプリの Rust 最適化だけを変えた。アプリ欄は ESP-IDF と照合コード込みの `nomi_inference.bin`、時間は3回の中央値。モデルは別パーティションに置く。[全フレームとバイト数](multicore_results.json)

| ターゲット | 通常ビルド | `CONFIG_NOMI_SIZE_OPT=y` | 推論時間（通常 → 容量優先） |
| --- | ---: | ---: | ---: |
| S3 | 226,384 B | 210,448 B | 600.9 → 612.3 ms |
| P4 rev3 | 235,904 B | 222,352 B | 194.7 → 197.8 ms |

<a id="int8-stream"></a>

### INT8 の画像を順に読み、475 KiB の arena で照合する

YOLO11n 320 の `compile-espdl-stream` は、入口の2層を行単位で合成する。入力は量子化済みの NHWC。隣接する帯がともに参照する最大3行は作業領域内で移動する。320×320 RGB では61,440 Bずつ5回読み出し、合計は画像1枚分の307,200 Bになる。検証用ファームのリーダーは次に読むオフセットを記録し、戻り読み・飛び越し・読み残しがあれば失敗する。戻り値が非ゼロなら推論を中断し、入力の先頭から再試行できる。stride 2 の 3×3 畳み込みが連続する対応グラフを対象にしている。

上のベンチマークと同じ入力を使い、以下をリポジトリのルートで実行する。P4 は `chip=p4` にする。

```sh
chip=s3
out="$PWD/target/bench-$chip"
cargo build --release --locked -p nomi-host
python3 tools/verify_int8.py "$chip" "$out/model.espdl" "$out" --stream --bench-photo "$out/bus.jpg"
target/release/nomi-host compile-espdl-stream "$chip" "$out/model.espdl" "$out/$chip-stream.q8" \
  --arena-report "$out/stream-placement.json"
python3 tools/verify_arena.py "$out/stream-placement.json" --quint quint
```

ESP-IDF の比較手順で `NOMI_YOLO_PACK="$out/$chip-stream.q8"` を指定する。同じファームで1コア・2コアを実行する。写真の参照ファイルは同じものを使う。行入力の時間には Flash に置いた入力のコピーが含まれ、常駐入力のコピーは従来どおり計測前に行う。両者とも letterbox と NMS は区間外である。

Quint は S3・P4 それぞれ167項目の配置を検査した。割り当てた 486,400 B に対し、同時に必要な予約の最大は 460,800 B。写真も含む5入力の全6ヘッドを照合した。S3 の 3×3 畳み込みでは重みの二乗和とバイアスから20ビット積和の許容入力エネルギーをホストで計算する。旧形式のモデルは従来の実行時計算を使う。[全フレームの所要時間・モデルサイズ・判定条件](int8_stream_results.json)

S3 の通常プランで固定重みの境界値を保存すると、モデルは 592 B 大きくなる。推論プランの読み取りを常駐入力・行入力で共有したところ、写真を2コアで処理した際のメインタスクの最小空きスタックは 68 B から 356 B になった。予約はどちらも 3,584 B。P4 の 1×1 畳み込みでも32入力チャネル専用に重みをレジスタに残す実装を試した。写真1枚で 100.603 ms から 100.537 ms、アプリは 208 B 増えたため、既存カーネルを採用した。[個別の実験結果](int8_stream_results.json)

<a id="fp32-budget-test"></a>

## FP32 の704×704を S3 の8 MiB PSRAMに収める

固定版の 320 ONNX を使用し、学習済み重みを保って入力と注意層の形状を変更する。8 MiB PSRAM の S3 エミュレーターで `heap_caps_get_largest_free_block` が返した最大連続領域は 8,257,536 B。行入力だけで必要な 8,425,472 B、出力順の変更だけで必要な 8,332,544 B はどちらも収まらなかった。予算を指定したプランは 7,953,088 B。使用期限を迎えた3個のテンソルの記憶領域を次の畳み込みに渡す。depthwise は上書きする1チャネルを、1×1 は同じ空間位置の32画素以下を全チャネルから先に保存する。各出力の FP32 積和順序を保つ。

```sh
mkdir -p target/yolo704
python3 tools/resize_yolo.py target/fixtures/yolo11n_320.onnx 704 target/yolo704/model.onnx
target/release/nomi-host compile-stream-budget target/yolo704/model.onnx target/yolo704/model.nomi \
  8200000 --arena-report target/yolo704/placement.json
python3 tools/verify_arena.py target/yolo704/placement.json --quint quint
python3 tools/yolo_reference.py target/yolo704/model.onnx target/yolo704/ort.f32 --input-out target/yolo704/input.f32
target/release/nomi-host run target/yolo704/model.nomi target/yolo704/input.f32 target/yolo704/ordered.f32
```

以下で1コア・2コアを各1回実行できる。参照を `ordered.f32` に変えて再ビルドすると、各モードの `fp32_reference_bit_differences=0` も確認できる。

```sh
out="$PWD/target/yolo704"
cp examples/esp-idf/sdkconfig.yolo32 "$out/defaults"
cat >> "$out/defaults" <<'CONFIG'
CONFIG_NOMI_DUAL_CORE=y
CONFIG_NOMI_BENCHMARK_FRAMES=1
CONFIG
idf.py -C examples/esp-idf -B "$out/build" -D IDF_TARGET=esp32s3 \
  -D SDKCONFIG="$out/build/sdkconfig" -D SDKCONFIG_DEFAULTS="$out/defaults" \
  -D NOMI_YOLO_PACK="$out/model.nomi" -D NOMI_YOLO_REFERENCE="$out/ort.f32" build merge-bin
python3 tools/check_qemu.py "$out/build" --esp-emu esp-emu --chip esp32s3 --psram-mib 8 \
  --timeout 2400 --marker 'nomi: YOLO PASS'
```

32 MiB Flash はモデルと独立した全出力の参照データを別パーティションに置く検証構成。1コア 145.61 秒、2コア 81.96 秒で、全 1,463,616 値は ONNX Runtime との許容誤差内、最大絶対誤差は 0.0000896。時間にはウォッチドッグ用の定期的な yield を含む。Quint は実プランの150項目と、上書き前の最終読み取り・作業領域・生存する別ビューを検査する。作業領域を入力に重ねた証明書は同じ検査で失敗する。[数値記録](multicore_results.json)

P4 rev3 の 1280×1280 では、行入力版に 27,852,800 B を確保できた。1コアで全 4,838,400 値が同じ演算順のホスト出力にビット一致した。ONNX Runtime 1.24.2 の既定設定に対しては2値が既定の許容誤差を超えた。ホスト上で `tools/yolo_reference.py --disable-optimizations` を使った参照では全値が許容誤差内だった。P4 の2コア照合は未完了。[1280 の誤差と該当添字](multicore_results.json)

<a id="yolo11n-seg"></a>

## YOLO11n-seg のマスク生成

Espressif の COCO YOLO11n-seg S8（640×640）は、マスクの基底を作る枝で 80×80×64 の入力にゼロを挿入し、159×159×64 の中間テンソルに対して 2×2、パディング 1 の畳み込みを行う。コンパイラは各出力画素に寄与する1画素を求め、左右2画素分のフィルターを連結する。1行ごとに既存の1×1カーネルが最終位置へ直接書き込む。挿入結果を別の枝やグラフ出力が読む場合は、ゼロ埋めとストライド付きコピーで実体化する。[実装と回帰テスト](../host/src/espdl/insert_zeros.rs) · [境界と出力座標の Quint 検査](subpixel_conv.qnt)

通常プランの arena は 5,201,984 B から 4,710,400 B に減った。削除した中間テンソルは 1,617,984 B。最適化後のピークでは、次の3×3畳み込みの入力・出力が各 1,638,400 B を同時に占める。Quint で実際の予約と寿命を検査し、現在のスケジュールで同時に必要なバイト数が arena サイズと一致することを確認した。行ごとの命令と量子化パラメータでモデルファイルは S3 で 6,192 B、P4 で 6,272 B 増えた。リンク後の検証アプリは比較の両側とも S3 が 232,848 B、P4 が 241,664 B。

標準入力パターンの10出力（ボックス・スコア・マスク係数・マスク基底、計 2,297,600 B）は両チップとも ESP-DL 3.3.16 とバイト一致した。出力順は各エクスポートの宣言順。ホストでは通常・省メモリ・行入力の3プランで同じ入力と符号付き乱数入力を基準実装と照合した。

ESP-EMU 1.4.0 / ESP-IDF 5.5.2 で、ゼロを実体化する基準版（`6909fce`）と行投影版（`8b78761`）を比較した。各条件3回のゲスト推論時間の中央値。入力準備・出力照合・マスクの後処理は時間に含めない。

| 対象 | 1コアのモデル全体 | 2コアのモデル全体 |
| --- | ---: | ---: |
| S3 | 3,777.4 → 3,672.9 ms（2.8%短縮） | 1,932.6 → 1,902.1 ms（1.6%短縮） |
| P4 rev3 | 1,144.4 → 1,090.3 ms（4.7%短縮） | 580.7 → 556.0 ms（4.3%短縮） |

P4・2コアで演算ごとに時間を記録すると、ゼロ挿入と2×2畳み込みの合計 41.67 ms が行投影の合計 16.86 ms になった。最適化後は通常の3×3畳み込みが全時間の 57.2% を占める。中でもマスク枝の `proto/cv2`（160×160、64入力・64出力）が単独で 86.2 ms、全体の 15.5% を使う。S3 の行投影版では、2コア検証時のメインタスクの最少空きスタックは 276 B（タスクの設定は 3,584 B）。[全サンプル・モデルとアプリのサイズ・測定条件](yolo11n_seg_results.json)

**再現手順**　リポジトリのルートで実行する。

```sh
chip=s3  # p4 も同じ手順
out="$PWD/target/yolo11n-seg/$chip"
mkdir -p "$out"
cargo build --release --locked -p nomi-host
rev=1fedcc4a67ce1dcedb7132526df2e089d2d6f798
curl -fL "https://raw.githubusercontent.com/espressif/esp-dl/$rev/models/coco_seg/models/$chip/coco_seg_yolo11n_seg_s8_v1.espdl" -o "$out/model.espdl"
target/release/nomi-host compile-espdl "$chip" "$out/model.espdl" "$out/model.q8" --arena-report "$out/arena.json"
python3 -c 'import sys; sys.stdout.buffer.write(bytes(i*37 % 65 for i in range(640*640*3)))' > "$out/input.i8"
target/release/nomi-host run-i8 "$out/model.q8" "$out/input.i8" "$out/heads.i8"
sha256sum "$out/heads.i8"
python3 tools/verify_arena.py "$out/arena.json"
quint test verification/subpixel_conv.qnt --backend typescript
```

10出力の SHA-256 は S3 が `6f6c45f41292eb092407e0ccd39bca162357326c02fff1a9d5dbdcf261c6ef3b`、P4 が `d0e1dd6ff830b36586d84437559a03a5495a3b6bd626cfdaf532cb4444c17063`。公式実装で再照合するには、上記の ESP-DL 検証アプリに `-D MODEL_PACK="$out/model.espdl" -D REF_PACK="$out/heads.i8"` を渡す。S3 の 8 MiB PSRAM 構成では `-D NOMI_PARITY_FLASH_WEIGHTS=ON` で重みを flash に置く。P4 rev3 の 32 MiB PSRAM では既定の配置を使った。

Nomi の計時には `examples/esp-idf/sdkconfig.yolo32` に `CONFIG_NOMI_DUAL_CORE=y` と `CONFIG_NOMI_BENCHMARK_FRAMES=3` を追加する。P4 は `CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n`。ビルドには `-D NOMI_YOLO_PACK="$out/model.q8" -D NOMI_YOLO_REFERENCE="$out/heads.i8"` を指定する。演算別の比較はフレーム数を1にして `CONFIG_NOMI_PROFILE_OPS=y` を追加し、[INT8 プロファイルの手順](#yolo-operator-profile)でトレースを読み出す。

<a id="espdl-model-catalog"></a>
## ESP-DL 配布モデルの照合

対象は ESP-DL 3.3.16 の `models/*/models/{s3,p4}/*.espdl` 全52ファイル。同一モデルのチップ別・解像度別の配布物も1ファイルずつ数える。変更前の Nomi（`0a33904`）は21件を変換でき、固定入力に対する全出力が18件で一致した。現在の通常プランはホストとターゲット向けファームの両方で S3 の22件、P4 rev3 の30件がすべて一致する。モデルごとの入力型、arena とパックのバイト数、入力ファイルと出力の SHA-256 を記録した。[モデル別の結果](espdl_catalog.json) · [公式の配布ファイル](https://github.com/espressif/esp-dl/tree/1fedcc4a67ce1dcedb7132526df2e089d2d6f798/models)

入力の第 `i` 要素は `(37 * i) % 65`。INT16 はリトルエンディアンで格納する。出力は宣言順に全テンソルを連結する。従来の6ヘッド検出器は公開 API の順序（box0、score0、box1、score1、box2、score2）を使う。参照値は各モデルを公式ランタイムで単一コア実行して採取した。ターゲットは ESP-EMU 1.4.0、ESP-IDF 5.5.2、S3 は PSRAM 8 MiB、P4 rev3 は32 MiB。この試験が確認するのは固定入力での数値互換性で、検出 AP、実機速度、消費電力には別の計測が必要になる。

```sh
git clone https://github.com/espressif/esp-dl /tmp/esp-dl-catalog
git -C /tmp/esp-dl-catalog checkout 1fedcc4a67ce1dcedb7132526df2e089d2d6f798
cargo build --locked --release -p nomi-host
python3 tools/verify_espdl_catalog.py /tmp/esp-dl-catalog
```

ターゲットで再照合する場合は ESP-IDF の環境を読み込み、同じチップ用に2つのファームをビルドする。Nomi 用の Rust ツールチェーンは [ESP-IDF の手順](../docs/guide.ja.md) に従う。モデルは検証ごとに一時ファイルのパーティションへ書き込む。以下の例は P4 の話者照合モデルを検証する。`--filter` を省略すると指定チップの全件を検査する。`--try-pending` を加えると選択したプランを使えないモデルについても成功を要求する。

```sh
idf.py -C verification/catalog -B /tmp/nomi-p4 -D SDKCONFIG=/tmp/nomi-p4.cfg -D IDF_TARGET=esp32p4 build merge-bin
idf.py -C verification/catalog -B /tmp/ref-p4 -D SDKCONFIG=/tmp/ref-p4.cfg -D IDF_TARGET=esp32p4 \
  -D NOMI_CATALOG_ESPDL=/tmp/esp-dl-catalog build merge-bin
python3 tools/verify_espdl_catalog.py /tmp/esp-dl-catalog --chip p4 --filter sv_tdnn_tiny_3s \
  --nomi-image /tmp/nomi-p4/merged-binary.bin --reference-image /tmp/ref-p4/merged-binary.bin
```

ホストでは `--plan small` でも52件すべてが一致した。`--plan stream` は入力を行単位で読むプランを生成できた30件で一致する。残る22件には通常・省メモリのプランを使える。ターゲット用カタログ検証ファームは入力を arena に置く。既存の6ヘッド YOLO 用ストリーム検証は別のファームで実行する。[行入力の検証](#int8-stream)

P4 で LTDETRv2 を使う場合は、公式ファイルから次のようにパックを生成する。`inspect` で入出力の要素幅、各出力のバイト数と量子化指数を確認できる。バイナリ入力でホスト推論するコマンドは `run-quant PACK INPUT OUTPUT`。符号付き INT16 の要素はリトルエンディアンで渡す。

```sh
target/release/nomi-host compile-espdl p4 /tmp/esp-dl-catalog/models/ltdetrv2/models/p4/ltdetrv2_s_512.espdl /tmp/ltdetrv2.q8
target/release/nomi-host inspect /tmp/ltdetrv2.q8
```

Flash に置くパックと推論用 arena のサイズは次のとおり。Quint で全予約とビューの寿命・重なりを検査した。

| モデル | パック | arena | 同じ実行順で同時に必要な容量 | 検査した配置・参照 |
| --- | ---: | ---: | ---: | ---: |
| LTDETRv2-S 512 | 14,065,993 B | 3,391,488 B | 3,391,488 B | 1,038 |
| LTDETRv2-S 640 | 15,891,625 B | 5,299,200 B | 5,299,200 B | 1,041 |
| YOLO26n 512 | 2,831,856 B | 1,835,008 B | 1,835,008 B | 237 |

通常の P4 検証アプリは 285,056 B。`CONFIG_NOMI_ESPDL_TRANSFORMER=y` で LTDETRv2 の Attention とデコーダを含めると 316,704 B（+31,648 B）。同じ ESP-IDF 設定で両者のリンク済み `nomi_catalog.bin` を比較した。S3 の通常ビルドは 272,224 B。モデルは別パーティションに置く。配置を再検査するには `compile-espdl` に `--arena-report placement.json` を加え、`python3 tools/verify_arena.py placement.json` を実行する。

<a id="yowo-video-stem"></a>

## YOWOv2-Nano の時空間畳み込み

UCF101-24 用の16フレーム版から、3D経路の先頭の Conv3d・BatchNorm・ReLU・MaxPool3d を取り出した。入力は FP32 の `[1,3,16,224,224]`。エクスポート時に推論用 BatchNorm を畳み込みの重みとバイアスに畳み込む。独立した PyTorch 参照では元の4演算を実行する。固定の合成クリップで、602,112 出力の最大絶対誤差は 8.35×10⁻⁷ 未満。ホストの3プラン、P4 の全試行、S3 のストリーム実行は相互にビット一致した。[公式チェックポイント](https://github.com/yjh0410/YOWOv2#experiment) · [測定値とハッシュ](yowo_stem_results.json)

| ターゲットとプラン | FP32 アリーナ | 1コア | 2コア |
| --- | ---: | ---: | ---: |
| P4 通常 | 28,901,376 B | 6.174 s | 3.077 s |
| P4 融合・入力常駐 | 12,042,240 B | 5.802 s | 2.902 s |
| P4 融合・3フレーム入力 | 4,214,784 B | 5.951 s | 3.051 s |
| S3 融合・3フレーム入力 | 4,214,784 B | 18.336 s | 9.640 s |

ESP-EMU 1.4.0 のゲスト時間。P4 rev3 は 400 MHz・32 MiB PSRAM で各3回の中央値、S3 は 160 MHz・8 MiB PSRAM で各1回。入力常駐版は値の用意を計測前に行い、ストリーム版はコールバック内で同じ値を生成する時間も含む。計測区間には RTOS への yield が含まれる。P4 の同じ検証アプリは動画カーネル無効時 241,584 B、有効時 256,800 B。ストリーム版のモデルパックは別途 7,936 B。

P4 の1コアでは、畳み込みの1行を PSRAM に置く試作の融合版は 6.301 s で、同じ試作の一括版 6.112 s を上回った。表の実装は行片を各コアのスタックに置き、3×3 の空間フィルターを加算してから部分和を書き戻す。学習済みの重み、積和の順序、出力はどの試作でも同じ。

通常プランでも畳み込みと ReLU は1演算にする。融合版では、畳み込みの結果を最大64個のプーリング出力に対応する行片ごとに計算し、その場で出力に最大値を書き込む。行片の左端が前の行片と共有する1値を引き継ぐ。各コアの一時配列は512 B。両コアは別々の出力チャネルを担当する。途中のテンソルをグラフ出力などが参照する場合はその値を保持する。入力をストリームにすると、各フレームの各チャネル面を1回ずつ読み、3フレーム分の入力 1,806,336 B とプーリング出力 2,408,448 B で実行できる。このアリーナ容量はタスクのスタック、ワーカー、カメラ用バッファを含まない。

```sh
out="$PWD/target/yowo-stem"
mkdir -p "$out"
curl -fL https://github.com/yjh0410/YOWOv2/releases/download/yowo_v2_weight/yowo_v2_nano_ucf24.pth -o "$out/trained.pth"
python3 verification/yowo_stem.py "$out/trained.pth" "$out"
cargo build --locked --release -p nomi-host
for mode in compile compile-small compile-stream; do
  target/release/nomi-host "$mode" "$out/stem.onnx" "$out/$mode.nomi" --arena-report "$out/$mode.json"
  target/release/nomi-host run "$out/$mode.nomi" "$out/clip.f32" "$out/$mode.f32"
  python3 tools/verify_arena.py "$out/$mode.json" --quint quint
done
cmp "$out/compile.f32" "$out/compile-small.f32"
cmp "$out/compile.f32" "$out/compile-stream.f32"
python3 -c 'import numpy as n,sys; a,b=(n.fromfile(f,"<f4") for f in sys.argv[1:]); n.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-4)' "$out/compile.f32" "$out/pytorch.f32"
quint test verification/video_pool.qnt --backend typescript
```

ESP-IDF では同梱の FP32 検証アプリを使う。P4 用の例を示す。S3 の上記の計測ではチップを `esp32s3` にし、ESP32-P4 のリビジョン指定を外し、PSRAM を 8 MiB、`CONFIG_NOMI_BENCHMARK_FRAMES=1`、`CONFIG_ESP_MAIN_TASK_STACK_SIZE=6144` に設定した。

```sh
cp examples/esp-idf/sdkconfig.yolo32 "$out/defaults"
cat >> "$out/defaults" <<'CONFIG'
CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n
CONFIG_NOMI_VIDEO=y
CONFIG_NOMI_DUAL_CORE=y
CONFIG_NOMI_BENCHMARK_FRAMES=3
CONFIG
idf.py -C examples/esp-idf -B "$out/p4" -D IDF_TARGET=esp32p4 \
  -D SDKCONFIG="$out/p4/sdkconfig" -D SDKCONFIG_DEFAULTS="$out/defaults" \
  -D NOMI_YOLO_PACK="$out/compile-stream.nomi" -D NOMI_YOLO_REFERENCE="$out/compile.f32" build merge-bin
python3 tools/check_qemu.py "$out/p4" --chip esp32p4 --psram-mib 32 --esp-emu esp-emu --marker 'nomi: YOLO PASS'
```

この計測は学習済みの先頭ブロックを扱う。3D 経路の最終段は[後段ブロックの計測](#yowo-shuffle)に掲載した。

<a id="yowo-shuffle"></a>

## YOWOv2-Nano の最終 ShuffleNet ブロック

16フレームの YOWOv2-Nano で、3D バックボーンの最終ブロック `features.15` を単体で計測した。入力・出力は FP32 の `[1,464,1,7,7]`。半分の232チャネルを素通しし、残りに点別畳み込み、depthwise 畳み込み、点別畳み込みを施す。両分岐を結合してからチャネルを交互に並べる。時間軸が1なので、コンパイラは3×3×3重みのうち入力と重なる中央の3×3だけをパックする。[上流実装](https://github.com/yjh0410/YOWOv2/blob/9e8d23c11ad26ef5e6cfc01e3f4f1112dee634bf/models/backbone/backbone_3d/cnn_3d/shufflnetv2.py) · [入力・FP32参照の生成](yowo_shuffle.py)

P4 rev3、400 MHz、PSRAM 32 MiB、esp-emu 1.4.0、ESP-IDF 5.5.2。全体時間は1回のウォームアップ後、演算別計時を外した3回の中央値。演算別の時間は同じコア数で交互に実行した別の3回の中央値。基準と変更後でパック、重み、入力、照合用の出力は同一。下の数値はエミュレータのゲスト時刻で、実機のレイテンシーと検出器全体の精度は未測定。[全サンプル・各演算・リビジョン・ハッシュ](yowo_shuffle_results.json)

| 測定項目 | 基準 | 7画素ずつ累積 |
| --- | ---: | ---: |
| ブロック全体、1コア | 70.924 ms | 50.352 ms |
| ブロック全体、2コア | 35.893 ms | 25.610 ms |
| 1つ目の点別畳み込み、2コア | 17.106 ms | 11.959 ms |
| 2つ目の点別畳み込み、2コア | 17.107 ms | 11.964 ms |
| Depthwise 畳み込み、2コア | 0.841 ms | 0.841 ms |
| 活性値のピーク | 181,888 B | 181,888 B |
| プロファイル対応の検証アプリ | 242,384 B | 242,576 B |

基準の2コアでは点別畳み込みが全体の95.3%を占めた。4入力チャネルごとに部分和を出力へ書くと、232入力では1画素を58回書き戻す。新しい Rust カーネルは隣接7画素を入力チャネルの順にレジスタで累積し、各画素に1回書き戻す。ブロック全体の短縮は28.6%。追加の中間バッファや融合命令は使わない。異なるチャネル数でも同じ7×7の経路を通る。空間ストライドを可変にした試作は同じ2コアで26.569 msだった。今回は RISC-V の49要素の面に適用を限定した。

アリーナは12個の束縛からなり、結合結果とシャッフル出力が同時に生存する箇所で各90,944 Bを使う。Quint で配置の安全性と、このプランのピークがアリーナ容量と一致することを検証した。アリーナ以外に、モデルはフラッシュ上に441,988 B、ワーカーは内部ヒープに4,748 B、計測バッファは PSRAM に44 Bを占める。メイン・ワーカースタックの最小空きはそれぞれ1,264 B・3,592 Bだった。

学習済み UCF24 重みを使い、ブロック入力に固定パターンを与える。公式 PyTorch ブロックと照合用スクリプトの22,736出力はビット一致した。BatchNorm を畳み込んだ Nomi と公式 PyTorch の最大絶対誤差は `1.91e-6`。エミュレータでは両リビジョンの各13回で Nomi ホスト参照に対するビット差が0だった。改善版 P4 を PyTorch の参照ファイルに直接照合した13回も、全出力が絶対許容誤差 1e-4、相対許容誤差 1e-5 に収まった。追加のホスト照合では、同じパターンの16フレーム映像を公式バックボーンの前段に通し、その特徴量をこのブロックに与えた。公式出力との最大絶対誤差は `5.67e-7` 以下だった。

### 再現手順

基準は `b20359c`、改善版は `08a7cb1`。各リビジョンのチェックアウトで次を実行する。`out` は作業ツリー外の書き込み可能な絶対パスとする。ESP-IDF 5.5.2、対応する Rust ターゲット、esp-emu 1.4.0 の環境を使用する。

```sh
out=$(mktemp -d)
curl -fL https://github.com/yjh0410/YOWOv2/releases/download/yowo_v2_weight/yowo_v2_nano_ucf24.pth -o "$out/trained.pth"
python3 verification/yowo_shuffle.py "$out/trained.pth" "$out"
cargo build --locked --release -p nomi-host --target-dir "$out/cargo"
host="$out/cargo/release/nomi-host"
"$host" compile-small "$out/block.onnx" "$out/block.nomi" --arena-report "$out/arena.json"
"$host" run "$out/block.nomi" "$out/input.f32" "$out/ordered.f32"
python3 -c 'import numpy as n,sys; a,b=(n.fromfile(f,"<f4") for f in sys.argv[1:]); n.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-4)' "$out/ordered.f32" "$out/pytorch.f32"
python3 tools/verify_arena.py "$out/arena.json" --quint quint

cp examples/esp-idf/sdkconfig.yolo32 "$out/defaults"
cat >> "$out/defaults" <<'CONFIG'
CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n
CONFIG_NOMI_DUAL_CORE=y
CONFIG_NOMI_PROFILE_OPS=y
CONFIG_NOMI_BENCHMARK_FRAMES=3
CONFIG
idf.py -C examples/esp-idf -B "$out/p4" -D IDF_TARGET=esp32p4 \
  -D SDKCONFIG="$out/p4/sdkconfig" -D SDKCONFIG_DEFAULTS="$out/defaults" \
  -D NOMI_YOLO_PACK="$out/block.nomi" -D NOMI_YOLO_REFERENCE="$out/ordered.f32" build merge-bin
python3 tools/check_qemu.py "$out/p4" --chip esp32p4 --psram-mib 32 --esp-emu esp-emu --marker 'nomi: YOLO PASS'
python3 tools/profile_int8.py "$out/block.nomi" "$out/p4/verification.log" "$out/trace.json" --binary "$host" --cores 2
```

<a id="yowo-stage"></a>

## YOWOv2-Nano の最終段を通して測る

公式の学習済み3Dバックボーンから `features[12:16]` を直接 ONNX opset 13 に書き出した。入力は `[1,232,2,14,14]`。先頭のブロックが時間と空間を半分にし、残り3ブロックが `[1,464,1,7,7]` を保つ。コンパイラは PyTorch が出力する2つの固定 Slice を Split として扱う。時間を2から1に減らす畳み込みでは、入力に重なる2フレーム分の係数を使い、既存のグループ畳み込みを呼ぶ。[上流実装](https://github.com/yjh0410/YOWOv2/blob/9e8d23c11ad26ef5e6cfc01e3f4f1112dee634bf/models/backbone/backbone_3d/cnn_3d/shufflnetv2.py) · [エクスポート](yowo_stage.py)

| 最終段4ブロックの条件 | FP32アリーナ | パック | P4 1コア / 2コア | S3 1コア / 2コア |
|---|---:|---:|---:|---:|
| 通常配置・従来カーネル | 773,024 B | 2,010,008 B | 505.989 / 260.931 ms | 1,568.108 / 801.718 ms |
| 32チャネルずつ・従来カーネル | 555,072 B | 2,010,512 B | 506.916 / 260.930 ms | 1,573.471 / 791.717 ms |
| 通常配置・新カーネル | 773,024 B | 2,010,008 B | 405.938 / 201.911 ms | 1,230.523 / 622.738 ms |
| `compile-small`・新カーネル | 555,072 B | 2,010,512 B | 406.453 / 201.266 ms | 1,233.914 / 622.737 ms |
| `compile-budget 480000`・新カーネル | 479,808 B | 2,012,048 B | 406.969 / 200.128 ms | 未計測 |
| `compile-budget 460000`・新カーネル | 457,856 B | 2,026,400 B | 408.514 / 298.882 ms | 未計測 |

時間は esp-emu 1.4.0・ESP-IDF 5.5.2 のゲスト時刻。P4 rev3 は400 MHz・PSRAM 32 MiB・各3試行の中央値、S3 は160 MHz・PSRAM 8 MiB・各1試行。ウォームアップ後に計時のみの推論と演算別計測を交互に実行した。RTOS の yield を含む。入力は学習済みの段に与える固定の合成特徴量。4ブロックの全22,736出力は各フレームで最適化前のホスト出力とビット一致し、ホストと公式 PyTorch の最大絶対誤差は5.49×10⁻⁶未満だった。実機、検出器全体のレイテンシー、検出精度はこの比較の対象外。[パックと参照のハッシュ、各試行、主要演算の時間](yowo_stage_results.json)

**メモリ**　最終段の入口では、1×1畳み込みの出力と ReLU の出力がそれぞれ363,776 Bを占める。後続の depthwise 畳み込みはチャネルごとに独立なので、両者の中間値を32チャネル分だけ確保し、depthwise の結果を最終位置に直接書ける。重みの複製はない。480,000 B の予算では8チャネルずつに分ける。460,000 B では1チャネルずつになり、2コアで分担できる仕事が減る。Quint は各プランの同時予約量・非重複を検査した。別の有限検査で、端数を含むタイルが元のチャネルと係数を読むことを確かめた。[メモリ配置の仕様](arena_certificate.qnt) · [タイル境界の検査](depthwise_tiles.qnt)

ダウンサンプリング後の `features[13:16]` だけを同じ境界で測ると、シャッフル時に捨てる入力への上書きで通常配置の227,360 Bが136,416 Bになる（40%減）。最終ブロック単体は181,888 Bから136,416 B（25%減）。この改善だけでは4ブロック全体のピークは下がらない。[上書き順序の検査](channel_shuffle.qnt) · [単体・連結時の比較](yowo_stage_results.json)

**時間**　通常配置のP4・2コアで、段の入口にある1×1畳み込みが147.273 msを占めた。14画素の部分和をレジスタに保ち、232入力チャネルを読み終えた時点で書き戻すと、同じパックのこの演算は100.8 msになった。FP32の積和順序を維持する。検証アプリは P4 が242,576 Bから242,944 B（+368 B）、S3 が229,392 Bから229,872 B（+480 B）。モデルパックは別パーティションに置く。

### 最終段の再現手順

PyTorch 2.10.0、ONNX 1.20.1、NumPy 2.4.2 を使った。基準カーネルは `91b47b8`、両機種の改善版は `c556d5f`。同じモデルパックを両方のファームに渡す。`--first 13` で後段3ブロック、`--first 15` で最終ブロックだけを書き出せる。

```sh
out=$(mktemp -d)
curl -fL https://raw.githubusercontent.com/yjh0410/YOWOv2/9e8d23c11ad26ef5e6cfc01e3f4f1112dee634bf/models/backbone/backbone_3d/cnn_3d/shufflnetv2.py -o "$out/shufflnetv2.py"
curl -fL https://github.com/yjh0410/YOWOv2/releases/download/yowo_v2_weight/yowo_v2_nano_ucf24.pth -o "$out/trained.pth"
python3 verification/yowo_stage.py "$out/shufflnetv2.py" "$out/trained.pth" "$out" --first 12
cargo build --locked --release -p nomi-host --target-dir "$out/cargo"
host="$out/cargo/release/nomi-host"
"$host" compile "$out/block.onnx" "$out/regular.nomi"
"$host" run "$out/regular.nomi" "$out/input.f32" "$out/ordered.f32"
"$host" compile-small "$out/block.onnx" "$out/block.nomi" --arena-report "$out/arena.json"
"$host" run "$out/block.nomi" "$out/input.f32" "$out/compact.f32"
cmp "$out/ordered.f32" "$out/compact.f32"
python3 -c 'import numpy as n,sys; a,b=(n.fromfile(f,"<f4") for f in sys.argv[1:]); n.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-4)' "$out/ordered.f32" "$out/pytorch.f32"
python3 tools/verify_arena.py "$out/arena.json" --quint quint
quint test verification/channel_shuffle.qnt --backend typescript
quint test verification/depthwise_tiles.qnt --backend typescript
```

ESP-IDF での計測は直前の単体ブロックと同じ手順で、`block.nomi` と `ordered.f32` を使う。S3 はチップ指定を `esp32s3` にし、P4 のリビジョン指定を外す。メインスタックを6,144 B、ベンチマーク回数を1、エミュレータの PSRAM を8 MiBに設定した。

<a id="yowo-backbone"></a>

## YOWOv2-Nano の3Dバックボーン全体

UCF101-24用16フレーム版の公式 PyTorch `ShuffleNetV2.forward` をそのままエクスポートした。RGB 入力 `[1,3,16,224,224]` から先頭の Conv・ReLU・MaxPool、16個の ShuffleNet ブロック、最後の Squeeze を経て `[1,464,7,7]` の特徴マップを得る。2D経路や検出ヘッドを含めた検出器全体の評価は別途必要になる。[エクスポート](yowo_stage.py) · [重量・入力のハッシュと全試行](yowo_backbone_results.json)

| プラン | FP32アリーナ | 入力の渡し方 |
|---|---:|---|
| `compile` | 28,901,376 B | 16フレームを常駐 |
| `compile-small` | 12,042,240 B | 入力を常駐し、先頭の畳み込みとプーリングをまとめて実行 |
| `compile-stream` | 9,683,968 B | 必要なフレームを読み込み、中間チャネルをタイル化 |
| `compile-stream-budget … 4214784` | 4,214,784 B | 3フレームの履歴を保持し、後段にも同じ上限を適用 |

入力全体は9,633,792 Bある。上限付きプランのピークは最初のプーリングで、入力履歴の1,806,336 Bと出力の2,408,448 Bが同時に生存する。4,214,783 Bを指定するとコンパイラが見つけた候補は収まらない。Quintで、このスケジュールの同時生存量がアリーナ容量に一致することを確認した。フラッシュ上のパックは3,200,180 Bで、うち3,192,904 BがFP32重み。後段の3×3×3 depthwise 畳み込みは出力チャネルとフレーム単位で仕事を分け、各時刻に重なるタップだけを既存の空間カーネルで積和する。[メモリ配置の検査](arena_certificate.qnt) · [端の時刻とジョブ担当範囲の有限検査](video_depthwise.qnt)

上限付きパックを実行できる基準 `a0f6d91` と改善版 `4095af6` に、同じパックを渡して測った。先頭の畳み込み・プーリングが変更前の2コア推論時間の約60%を占めた。隣接する4出力で入力サンプルを再利用し、入力常駐とリングバッファで空間ループを共有する。下表の変更後には、後段の1×1畳み込みの14画素処理も含む。

| エミュレータ | 1コア 基準 → 改善 | 2コア 基準 → 改善 | 2コア時間の短縮 | 検証アプリ 基準 → 改善 |
|---|---:|---:|---:|---:|
| P4 | 9.3425 → 7.8557 s | 5.0935 → 4.3430 s | 14.7% | 261,504 → 258,720 B |
| S3 | 28.5367 → 23.5740 s | 15.6989 → 13.1789 s | 16.1% | 250,368 → 246,912 B |

S3は160 MHz・PSRAM 8 MiB、P4 rev3は400 MHz・PSRAM 32 MiB、esp-emu 1.4.0。表にはウォームアップ後、演算別計測を外した3フレームの中央値を示した。重みと入力は両機種で同一。各条件で全22,736出力を最適化前の通常配置ホスト参照とビット照合した。固定クリップで公式 PyTorch との最大絶対誤差は2.21×10⁻⁶以下。追加のホスト照合ではゼロ入力、先頭と最終フレームの対角の隅に信号を置いた入力、一様乱数の入力を使い、どれも3.97×10⁻⁶以下だった。計時には推論中の入力コールバックと RTOS の yield を含む。実機のカメラやSD読み出しの時間は含まない。

再現には最終段と同じ上流ソース、チェックポイント、ツールチェーンを使う。ESP-IDF のビルドでは `CONFIG_NOMI_VIDEO=y`、`CONFIG_NOMI_DUAL_CORE=y`、`CONFIG_NOMI_PROFILE_OPS=y`、`CONFIG_NOMI_BENCHMARK_FRAMES=3` を設定する。S3のメインスタックは6,144 B。次の `backbone.nomi` と `ordered.f32` を `NOMI_YOLO_PACK` と `NOMI_YOLO_REFERENCE` に渡す。

```sh
python3 verification/yowo_stage.py "$out/shufflnetv2.py" "$out/trained.pth" "$out/full" --backbone
"$host" compile "$out/full/block.onnx" "$out/full/regular.nomi"
"$host" run "$out/full/regular.nomi" "$out/full/input.f32" "$out/full/ordered.f32"
"$host" compile-stream-budget "$out/full/block.onnx" "$out/full/backbone.nomi" 4214784 --arena-report "$out/full/arena.json"
"$host" run "$out/full/backbone.nomi" "$out/full/input.f32" "$out/full/stream.f32"
cmp "$out/full/ordered.f32" "$out/full/stream.f32"
python3 tools/verify_arena.py "$out/full/arena.json" --quint quint
quint test verification/video_depthwise.qnt --backend typescript
```

<a id="yowo-windows"></a>

## YOWOv2-Nano の連続する16フレーム窓

学習済みの3Dバックボーンに、224×224のRGB888画像を1枚ずつ追加して16枚の窓をずらした。各窓を独立に計算する経路と、前の窓の先頭畳み込みを再利用する経路を、同じ入力リング、同じFP32重み、同じ2コアで比較した。窓ごとに実行順を入れ替えた。各窓の22,736出力は両経路ともホスト参照とビット一致し、4窓を通じたホストと公式PyTorchの最大絶対誤差は3.16×10⁻⁶、ONNX Runtimeとは3.79×10⁻⁶だった。[全サンプル・ハッシュ・演算別計時](yowo_windows_results.json)

| エミュレータ | 窓ごとの再計算 | 連続窓 | キャッシュ | アリーナ・キャッシュ・入力リングの合計 |
|---|---:|---:|---:|---:|
| P4、5枚保持 | 3.942 s | 3.238 s | 1,505,280 B | 8,128,512 B |
| P4、13枚保持 | 3.940 s | 2.079 s | 3,913,728 B | 10,536,960 B |
| S3、4枚保持 | 12.349 s | 10.524 s | 1,204,224 B | 7,827,456 B |
| S3、5枚保持 | 12.349 s | 10.044 s | 1,505,280 B | 8,128,512 B |

変更を分けて比較した。計測アプリを追加した時点（`7692ccb`）で窓ごとに再計算するとP4で4.191 s、S3で13.149 sだった。カーネル・プラン・窓の再利用を合わせると、連続窓の処理量はP4の13枚構成で2.02倍、S3の5枚構成で1.31倍になる。

esp-emu 1.4.0、P4 rev3は400 MHz・PSRAM 32 MiB、S3は160 MHz・PSRAM 8 MiB。表の時間はキャッシュ初期化後に異なる3窓を処理したときのゲスト時刻の中央値。初回はP4の13枚構成で4.006 s、S3の5枚構成で12.379 s。計時にはRGB888からFP32への変換、2コアの同期、RTOSのyieldを含む。合計には16枚分の入力リング2,408,448 Bを含む。ほかにセッション状態104 B、タスクとスタックが必要で、検証アプリは出力照合にも90,944 Bを使う。カメラ、2Dバックボーン、検出ヘッド、NMS、実機のレイテンシーは未計測。

先頭の3×3×3畳み込みのあとに空間方向の最大値までを保存する。時間方向の最大値は新しい窓のストライドに合わせて取り直す。両端ではゼロパディングの位置が変わるので、窓内の3枚の近傍が一致するときだけ保存値を使う。16枚の窓を1枚ずらすと、13枚キャッシュでは畳み込みが16時刻から3時刻に減り、RGB入力は5枚だけ読む。5枚キャッシュでは11時刻を計算して13枚を読む。残りのグラフは毎回実行する。30 fpsのカメラで処理終了時の最新16枚を選ぶと、今回の推論時間では前回の窓と重ならず、独立に計算する時間が目安になる。[Rustのウィンドウ実行](../src/graph/video_window.rs) · [キャッシュの有限検査](video_windows.qnt)

旧パックの1チャネル出力の1×1畳み込みは、画素範囲を2コアで分担すると、該当演算の合計がP4で375.5 msから181.3 ms、S3で1,015.0 msから498.0 msになった。コンパイラは、ほかから読まれないチャネルタイルのReLUを元の領域に書き戻せる。4,214,784 Bの上限でタイル幅が1から2へ、命令数が325から238へ、パックが3,200,180 Bから3,198,264 Bになった。この配置変更だけでのP4の連続窓中央値は2.138 sのまま、S3は10.804 sから10.734 s。3,136画素の1×1畳み込みに14画素単位の固定ストライドを使った結果が上表。Quintで新パックの182個の割り当てと同時生存量4,214,784 Bを検査した。[コンパイラ](../host/src/compile/channel_tiles.rs) · [カーネル](../src/conv.rs)

同じバッファの共有を学習済みの最初のShuffleNetブロック `features[0]` 単体で比較すると、`compile-small` のアリーナは9,683,968 Bから6,773,760 Bに減った（30.1%減）。363,776出力は全要素が変更前とビット一致した。バックボーン全体では最初のプーリングがピークなので、全体のアリーナは4,214,784 Bのまま。ブロックは `verification/yowo_stage.py … --first-block` で再現できる。

残る時間の内訳もチップで異なる。連続窓の追加計測でP4の13枚構成は1×1畳み込みが1.435 s（69%）、先頭畳み込みとプーリングが0.398 s（19%）。S3の5枚構成はそれぞれ4.069 s（41%）、5.270 s（52%）だった。14の倍数の画素数を一つのカーネルで処理する試作は、同じP4の連続窓が2.188 s、S3の4枚構成が10.874 sとなったため見送った。

動画・デュアルコア機能を無効にした標準サンプルも、基準 `1393cfa` と今回のランタイムでビルドし、それぞれエミュレータで実行した。アプリのフラッシュ使用量はP4で223,520 Bから224,736 B（+1,216 B）、S3で220,560 Bから221,520 B（+960 B）。動画キャッシュの確保は呼び出し側が選ぶ。

既存の動画パックをアプリから開いたら、必要な追加領域をRustの `Model::video_cache_elements` またはCの `nomi_video_sizes` で取得する。呼び出し側が領域を確保し、`VideoWindows::run` または `nomi_video_run_dual` に窓先頭の絶対サンプル番号を渡す。ホストでCの単コアAPIも4窓の参照出力、キャッシュ容量不足、読み取り失敗後の再試行、リセットを照合した。番号は前処理後の同じ画素を指し、読み取りコールバックのCTHWオフセットは窓先頭からの相対値。別動画・別の前処理へ切り替える際はリセットする。`nomi-host inspect` でも1枚あたりの追加バイト数を確認できる。[ESP-IDF API](../esp-idf/include/nomi.h) · [RGB888リングを使う例](../examples/esp-idf/main/video_windows.c)

再現には上の3Dバックボーンの手順でパックを作る。P4の例では `$out/defaults` に `sdkconfig.yolo32`、`CONFIG_NOMI_VIDEO=y`、`CONFIG_NOMI_DUAL_CORE=y`、`CONFIG_NOMI_PROFILE_OPS=y`、`CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n` を設定する。S3はターゲットを `esp32s3` にし、P4のリビジョン指定を外し、メインスタック6,144 BとPSRAM 8 MiBを使う。S3の5枚構成はビルドに `-D NOMI_VIDEO_CACHE_FRAMES=5` を追加する。

```sh
python3 verification/yowo_windows.py "$host" "$out/full/block.onnx" "$out/full/backbone.nomi" "$out/windows.f32"
idf.py -C examples/esp-idf -B "$out/window-p4" -D IDF_TARGET=esp32p4 \
  -D SDKCONFIG="$out/window-p4/sdkconfig" -D SDKCONFIG_DEFAULTS="$out/defaults" \
  -D NOMI_VIDEO_WINDOWS_BENCH=1 -D NOMI_YOLO_PACK="$out/full/backbone.nomi" \
  -D NOMI_YOLO_REFERENCE="$out/windows.f32" build merge-bin
python3 tools/check_qemu.py "$out/window-p4" --chip esp32p4 --psram-mib 32 --esp-emu esp-emu --marker 'nomi: WINDOW PASS'
quint test verification/video_windows.qnt --backend typescript
```

<a id="fp32-pointwise-fma"></a>

## YOWO の先頭畳み込みと FP32 1×1 の高速化

上の連続窓と同じ学習済み3Dバックボーン、入力、パック、2コア設定で `eaeda7c` と `8900478` を比較した。4窓を実行し、初回を除く3窓のゲスト時間の中央値を示す。「独立窓」は16枚を再計算し、「連続窓」は1枚ずらす。S3 は5枚、P4 は13枚をキャッシュする。計時には RGB888 の正規化と RTOS の yield を含む。[全試行、参照ハッシュ、精度、ファームウェアサイズ](fp32_pointwise_results.json)

| ターゲットと演算モード | 独立窓 | 連続窓 | 独立窓の先頭畳み込み・プーリング（入力読み出し込み） | 動画検証アプリ |
|---|---:|---:|---:|---:|
| P4 基準 | 3.940 s | 2.079 s | 2.260 s | 270,832 B |
| P4 既定 | 3.659 s | 2.028 s | 1.973 s | 270,368 B |
| P4 点別畳み込みで FMA | 3.239 s | 1.608 s | 1.967 s | 270,016 B |
| S3 基準 | 12.349 s | 10.044 s | 7.574 s | 260,944 B |
| S3 既定 | 10.353 s | 8.244 s | 6.909 s | 262,064 B |
| S3 点別畳み込みで FMA | 9.399 s | 7.224 s | 6.904 s | 261,808 B |

先頭の3×3×3畳み込みでは、各時間スライスの重みを画素ループの前でローカル配列に読み込む。この変更だけで独立窓が P4 で 3.940 → 3.659 s、S3 で 12.349 → 12.249 s になった。検証アプリの S3 入力リーダーは RGB888 の256通りの商をフラッシュ上の1 KiBの表から読む。元の FP32 除算と256値すべてがビット一致し、S3 はさらに 11.700 s になった。P4 で表を使うと 3.679 s となったため、P4 は除算を使う。

S3 の点別畳み込みでは、16バイト境界にそろう入出力と4の倍数の入力面ストライドに対し、8画素を同時に積算する。各面から FP レジスタ4本ずつを2回ロードし、58など端数のある入力チャネルも元の順番で処理する。49画素面や非整列の範囲は Rust 経路を通る。Quint の `project8Test` で有限範囲のロード順・整列・読み取り終端を検査した。モデルのアリーナはどちらのモードも 4,214,784 B、パックは 3,198,264 B。動画・2コアを無効にした標準サンプルのフラッシュサイズは P4 が 224,736 → 224,576 B、S3 が 221,488 → 221,664 B だった。

既定モードは全窓で従来のホスト参照とビット一致した。FMA を選ぶと、4窓の90,944値中36,542値が既定とビット単位で異なり、差の最大絶対値は 1.02×10⁻⁶ 未満だった。両ターゲットで独立窓・連続窓とも全値が FMA 用ホスト参照に一致した。公式 PyTorch との最大絶対誤差は既定が 3.16×10⁻⁶、FMA が 3.22×10⁻⁶。ONNX Runtime との最大絶対誤差はそれぞれ 3.78×10⁻⁶、3.70×10⁻⁶ だった。検出 mAP は未計測。別の32出力の1×1モデルでは、打ち消し、非正規数、符号付きゼロ、無限大、NaN を含む入力を、16バイト整列と1要素ずらしたアリーナで検証した。P4 ではどちらのモードでもホストと異なる NaN のビット表現が5値あった。NaN 以外のビット差は両チップとも0だった。

FP32 の YOLO11n 320 でも、同じ `compile-small` パックと入力で6ヘッド・302,400値を検査した。2コア各1回のゲスト時間は、基準・既定・FMA の順に P4 が 5.329 / 5.329 / 4.915 s、S3 が 16.455 / 15.515 / 14.483 s。どの実行も対応するホスト参照とビット一致した。ONNX Runtime との最大絶対誤差は既定が 1.30×10⁻⁴、FMA が 2.33×10⁻⁴ で、どちらも従来の許容値（atol=1e-4、rtol=1e-5）を全要素で満たした。

`0873ab0` からの試作で、次の演算だけが読む点別畳み込みのタイルに ReLU をストア時に適用すると、独立窓が P4 で 3.659 → 3.609 s、S3 で 10.353 → 10.514 s となり、検証アプリもそれぞれ 2,688 B、2,368 B 増えたので見送った。P4 の別試作では、34個の点別畳み込みで4出力×6画素を計算し、4チャネル分の重みをホストで並べ替えた。同じ ReLU・FMA 条件で、元のカーネルの 3.239 s に対して 3.399 s、両者の出力はビット一致した。内部 RAM の行バッファ案は実機の PSRAM 帯域を含めて評価する必要がある。

再現には上の連続窓の手順を使う。FMA は ESP-IDF の `CONFIG_NOMI_POINTWISE_FMA=y` と下のホストビルドを組み合わせる。生成した `windows-fma.f32` を FMA ビルドの `NOMI_YOLO_REFERENCE` に指定する。既定と FMA の SDKCONFIG とビルド先は別々にする。

```sh
cargo build --locked --release -p nomi-host --features pointwise-fma --target-dir "$out/cargo-fma"
python3 verification/yowo_windows.py "$out/cargo-fma/release/nomi-host" \
  "$out/full/block.onnx" "$out/full/backbone.nomi" "$out/windows-fma.f32"
quint test verification/conv_strips.qnt --backend typescript
```

<a id="fp32-yolo-projections"></a>

## FP32のYOLO11nをモデル全体で測る

320×320 の公開 ONNX から `compile-small` で作った同一パックを、基準 `eb12d3c` と改善版 `0946ac5` で実行した。入力はFP32の `((37*i)%251)/250`。結合元の特徴マップを直接読む1×1畳み込みと通常の1×1畳み込みを合わせると、変更前のP4・1コア推論の約36%になる。この2経路の時間だけを半分にした場合、全体の速度比は約1.22倍になる。出力の隣接14画素を入力チャネル方向にまとめて積和し、残りの画素にも同じ順序で重みを適用する。[モデルの入手手順](../docs/guide.ja.md) · [演算群別の時間、各フレーム、サイズとハッシュ](yolo_fp32_projection_results.json)

| エミュレータ | 1コア 基準 → 改善 | 2コア 基準 → 改善 | 2コア時間の短縮 | 検証アプリの増加 |
|---|---:|---:|---:|---:|
| P4 | 10.5237 → 9.6767 s | 5.6948 → 5.3233 s | 6.5% | 736 B |
| S3 | 31.1160 → 29.7175 s | 17.1328 → 16.4844 s | 3.8% | 704 B |

検出ヘッド6個・計302,400値は、両リビジョンのS3とP4で毎回ホスト参照とビット一致した。アリーナは2,069,120 B、パックは10,468,836 B。ホストから ONNX Runtime への照合は絶対許容誤差1e-4・相対許容誤差1e-5で全要素が合格した。時間はウォームアップ後、演算別計測を外した3フレームの中央値。RTOSのyieldを含み、入力の準備、出力照合、UARTログは計時外。P4の比較で結合元を直接読む1×1畳み込みの時間には、最終部分で適用する活性化も含まれる。

再現には公開エクスポートを `compile-small` でパックし、上のESP-IDF計測手順を使う。検証アプリの固定入力と同じ参照ファイルを次のように作れる。

```sh
curl -fL https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798/models/coco_detect/models/yolo11n_320.onnx -o "$out/yolo.onnx"
"$host" compile-small "$out/yolo.onnx" "$out/yolo.nomi"
python3 -c 'import numpy as n,sys; ((n.arange(3*320*320)*37%251).astype("<f4")/250).tofile(sys.argv[1])' "$out/input.f32"
"$host" run "$out/yolo.nomi" "$out/input.f32" "$out/ordered.f32"
python3 tools/verify_yolo.py "$out/yolo.onnx" --compact --input "$out/input.f32" --binary "$host"
```

<a id="fp32-register-tiles"></a>

## FP32 投影のレジスタ割り当て

P4 のスカラ FPU では出力4チャネル×6画素の途中和をレジスタに保持する。入力1個を4出力で共有し、各画素は元と同じ順番で入力チャネルを加算する。連結元が別々のテンソルにある場合も、フィルターの行ストライドを指定できる。S3 では8画素の途中和を持ち、16バイト境界にそろった重み4個を一命令でロードする。出力の先頭と末尾に端数があるときも、整列した中央部分はこのカーネルで処理する。

同一の学習済み重みを使う投影を3回続け、SD読み込みを除く合計ゲスト時間を測った。形状は「出力チャネル数 × 入力チャネル数 × 空間位置数」。両コアを使い、3回加算した全要素をホストとビット照合した。[形状別の測定値・ファームウェアと出力のハッシュ](fp32_register_tiles.json)

| 形状 | S3 基準 → 更新後 | P4 基準 → 更新後 |
| --- | ---: | ---: |
| 64 × 256 × 256 | 98.833 → 90.299 ms | 59.795 → 45.419 ms |
| 32 × 256 × 1024 | 197.576 → 180.495 ms | 115.982 → 86.919 ms |

P4 の新カーネルは入力32チャネル・24位置以上で有効になる。単一コアでは出力4行、2コアで分担する場合は8行を単位に割り当てる。余った出力チャネルと右端の画素は従来の順序で計算する。既定の積と和はそれぞれFP32に丸める。FMAの参照を使う場合は上の手順でホストとターゲットの両方を切り替える。SDモデルのビルドでは `NOMI_MODEL_P4_FP` と `NOMI_MODEL_S3_FP` で対象カーネルを選べる。YOLO検証アプリのP4では `CONFIG_NOMI_P4_FP` を使う。`quint test verification/conv_strips.qnt --backend typescript` は、タイルと端数の分割、連結入力が参照する重み行の範囲を有界に検査する。

FastSAM-s の resident プランでは、隣り合う2入力を同じ出力4行へ順に積算できる。P4の320×320バス写真・2クリックでは、同じ重みで推論全体が26.518秒から25.865秒になった。ピークは両方とも8,060,764 Bで、204,800マスク画素が一致した。この比較ではカーネル本体のループ展開数を固定している。[FastSAMの試験条件](fp32_register_tiles.json)

<a id="sd-models"></a>
## SD から実行する学習済みモデル

写真・音声・質問を入力し、マスク、深度、文字列などの最終出力を SD カードから回収する。ESP-EMU 1.5.0 と ESP-IDF 5.5.2 を使い、S3 は 160 MHz・PSRAM 8 MiB、P4 rev3 は 400 MHz・PSRAM 32 MiB に設定した。タイマーにはモデル実行、重み読み込み、結果の書き込みが入る。ファイルのクローズとアンマウントは計測区間の後に実行する。[実行方法](../examples/model-sd/README.md)

同一ファームウェアでの 1 コアと 2 コアの比較では、起動ごとの経過時間、ワーカーへの分担回数、モデル読み込み時間、ピーク Rust ヒープを記録する。各実行の出力をホストで照合し、入力、モデル、ファームウェア、出力の SHA-256 を残した。[各実行の測定値](sd_model_performance.json) · [比較スクリプト](../tools/bench_model_sd.py)

EfficientSAM-Ti は、写真からの初回推論と、端末が保存した特徴を使う新しいプロンプトを別々に測った。512 の画像エンコーダは両機で最後まで検証した。1024 の P4 デコーダ測定にはホストで生成した画像特徴を使った。[入力別のマスク・スコア・時間](promptsam.json) · [再現方法](../models/promptsam/README.md)

FastSAM-s の 320×320 では、3×3 畳み込みが参照する3行を直接スライスし、全推論が S3 で 105.474 秒から 79.423 秒、P4 で 38.943 秒から 27.217 秒に短縮された。両機種とも 3 点分のマスクを全バイト照合した。640×640 では、S3 用の SD 配置で必要な作業領域を 35.23 MB から 17.20 MB に削減し、実行グラフから出力したテンソル寿命と割り当てを Quint で検証した。[カーネル別の比較値](sd_kernel_performance.json) · [領域計算と再現手順](../models/sam/README.md) · [両チップの画像モデル計測](sd_spatial_models.json)

EfficientSAM-S の 256×256・3 プロンプトでは両チップとも PyTorch と全 129,600 マスク画素が一致した。画像説明・質問応答と音声認識についても、入力、最終出力、比較条件をモデルごとに記録している。[EfficientSAM-S](promptsam_small.json) · [ViLT](vilt_batch.json) · [SmolVLM](smolvlm.json) · [Whisper](../models/whisper/results.json)


共通の FP32 畳み込みを使う YOLO11n 320 でも、シード 42 の同一入力から通常・省メモリ・入力ストリーミングの 3 通りを再実行した。6 個のヘッド・計 302,400 値はすべて ONNX Runtime との許容差内で、最大絶対誤差は 5.73×10⁻⁵ 未満だった。各経路は `tools/verify_yolo.py` の既定、`--compact`、`--stream` で再現できる。[照合スクリプト](../tools/verify_yolo.py)
