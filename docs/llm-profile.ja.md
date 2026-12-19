# SD からの生成を計測する

このページでは言語モデルの生成を扱う。Depth Anything や SmolVLM などの SD 版は [工程別の計測](profile-sd.ja.md)、量子化した `.espdl` の演算別比較は [ESP-EMU の計測手順](verify-profile.ja.md) を参照。

[profile_llm.py](../tools/profile_llm.py) は同じ読み取り専用 SD イメージで 2 つのビルドを交互に起動する。ホストの全ロジットと 1 ビットでも違う試行があれば、速度の集計を中止する。ESP-EMU のゲスト時間であり、実機の SD 転送速度や消費電力は測っていない。

## 重みを置く場所

[SD 版](../examples/llm-sd/main/main.c) では ESP-EMU がマウントした仮想 SD カードの `/sd/MODEL.LM` に重みを置く。[分割したモデル](../examples/llm-sd/main/model_file.c) は `MODEL.000`、`MODEL.001` の順に読む。内蔵 SRAM に 8 KiB の読み出しバッファを取り、PSRAM に KV キャッシュ、演算の作業領域、プロンプトの一括処理に使う領域を置く。

重みのキャッシュは `CONFIG_NOMI_SD_WEIGHT_CACHE_MIB` で設定する。既定値は 0。容量を指定すると、生成の開始時にファイルの末尾から指定量までを PSRAM に読み込み、以降のトークンで再利用する。確保できなければ SD から読み続ける。KV キャッシュには過去のトークンの Key と Value が入る。

2 コアの [`nomi_lm_generate_cached_dual`](../esp-idf/include/nomi.h) は、PSRAM 内に収まる射影行を両コアで直接計算する。SD と PSRAM にまたがる行は従来どおり 8 KiB のバッファでつなぐ。W4 と W8 の短いプロンプトでは、2〜5 トークン分の積和結果を同じバッファに一時的に置き、重みの展開を共有する。キャッシュ容量を増やすときは、コンテキスト長に応じて大きくなる KV とプロンプトの作業領域も見込む。

SmolLM2-135M は入力の埋め込みと出力の語彙射影で重みを共有する。重みキャッシュが 0 B のとき、入力トークンに対応する 1 行を読み、出力時には語彙全体の行を読む。そのため [1 トークンの読み出し量を計算する `Layout::decode_read_bytes`](../src/stream.rs#L268) はモデルのファイルサイズからヘッダーの 64 B を引き、埋め込み 1 行分を加えた値を返す。W4 なら `75,785,536 − 64 + 324 = 75,785,796 B`。

後述の `d4ee632` で、生成の 2〜5 トークン目について、各起動で求めた中央値をさらに 3 起動の中央値で集計した。読み出し量はアプリがファイルに要求したバイト数で、SD バス上の転送量は測っていない。

| 重み | 1 トークンの読み出し量 | S3 読み出し / 生成全体 | P4 読み出し / 生成全体 |
| --- | ---: | ---: | ---: |
| W4 | 75,785,796 B | 9.421 秒 / 9.905 秒 | 4.939 秒 / 5.582 秒 |
| W8 | 143,026,020 B | 17.530 秒 / 18.479 秒 | 8.528 秒 / 9.526 秒 |

読み出し中は別コアでも計算が進む。読み出し時間がすべて待ち時間になるわけではない。

[TinyStories のフラッシュ版](../examples/esp-idf/main/llm_flash.c) では `model` パーティションを `esp_partition_mmap` で直接参照する。[SmolVLM](../models/README.md#smolvlm-256m) は画像とテキストの重みを同じ `model.bin` に収める。

## 比較するもの

[llm-sd](../examples/llm-sd) で `CONFIG_NOMI_DUAL_CORE=y` を選ぶと、呼び出し側が次の重みを読みながら、もう片方のコアが直前のブロックを計算する。1 つの 8 KiB バッファを交互に使う。端数の重み、量子化スケール、出力の加算順はそのまま保つ。短い転送では呼び出し側だけで処理する。

| 指標 | 区間 |
| --- | --- |
| `first` | SD マウント直後から最初の生成コールバック開始まで。プロンプト読込、メモリ確保、重みキャッシュの初期化を含む |
| `decode` | 最初の生成を除く各ステップの `elapsed_us` の中央値 |
| `inference` | 初回を含む全ステップの `elapsed_us` の合計。初回の重みキャッシュ構築を含む。セットアップと各コールバック内の照合を除く |

表示は各起動で求めた値の中央値。CSV の `request_us` は累積時刻なので、2 回目以降には前のロジット照合時間も入る。`read_us` と `yield_us` は呼び出し側の内訳で、並列実行中には同じ時間に演算が進む。`other_us` は残り時間であり、演算の総時間としては使えない。読み出し回数は増えても、各ステップが要求した重みのバイト数は揃える。

## TinyStories 15M の短いプロンプト

ESP-EMU 1.5.0、ESP-IDF 5.5.2 で [`59ab880`](https://github.com/Hosi121/nomi/tree/59ab880ac46ab4c2d1ba0147cbf1f4132503b051) と [`d4ee632`](https://github.com/Hosi121/nomi/tree/d4ee632e1d505f5321752104b504ae49e9dab0c6) のコードを交互に各 3 回起動し、各指標の中央値を比較した。
両方とも 2 コア、FP32 KV、アプリ側の読み出しバッファ 8 KiB、重みキャッシュなし。入力 5 トークンを一括で処理し、5 トークン生成した。
全 24 起動で生成 ID と各回 160,000 個の FP32 ロジットがホストにビット単位で一致した。

| チップ | 重み | first 秒 | decode 秒 | inference 秒 |
| --- | --- | ---: | ---: | ---: |
| S3 | W4 | 2.668470 → 1.716377 | 1.503748 → 1.079941 | 8.673512 → 6.025491 |
| S3 | W8 | 3.596206 → 2.300327 | 2.769977 → 1.968026 | 14.669691 → 10.167748 |
| P4 | W4 | 1.221089 → 0.755063 | 0.8477575 → 0.6130745 | 4.592219 → 3.197386 |
| P4 | W8 | 1.730439 → 1.147676 | 1.5365335 → 1.075515 | 7.871929 → 5.445354 |

TinyStories は Q と KV が各 6 ヘッドで、GQA のヘッド間共有は使わない。短い入力では SD の読み出しが大きく効いた。変更を分けた追加比較でも同じ SD イメージで各 3 回の中央値を取った。

- `90082e2` までの変更で、W4・W8 の重みを 2 個ずつ展開して複数の入力で共有した。各トークンの FP32 加算順と 32 重みごとのスケール適用位置を保ち、`inference` は 0.76〜7.49% 短縮した。S3 の `decode` は W4 で 22 µs、W8 で 19.5 µs 遅くなった。
- `36832a8` で重み用の stdio バッファを 512 B にすると、`90082e2` からさらに S3 で 24.90〜27.83%、P4 で 11.65〜19.66% 短縮した。
- P4 ではバッファを 4 KiB に広げると、512 B からさらに 13.24〜16.46% 短縮した。S3 は 512 B を維持した。

表の両端で、起動以降の内部 RAM 使用量の上限は S3 で 70,740 → 71,124 B、P4 で 70,356 → 74,316 B だった。最終構成でのワーカーの空きスタックはそれぞれ 3,064 B、3,560 B 以上。

再現には llama2.c 形式の `stories15M.bin` を `pack-v0` で変換する。以下は W4 の例。
両リビジョンのソースを別々に展開し、どちらも 2 コアの設定でビルドする。W8 を測るときは `pack-v0` の末尾を `w8` に変え、新しい作業ディレクトリで実行する。

```bash
set -e
cargo build --locked --release -p nomi-host
host="$PWD/target/release/nomi-host"
b=$(mktemp -d "$PWD/target/stories.XXXXXXXX")
"$host" pack-v0 "${STORIES_BIN:?}" "$b/MODEL.LM" w4
"$host" stream-generate "$b/MODEL.LM" 504,3575,282,4649,314 5 1 --logits-out "$b/LOGITS.F32"
(
  cd "$b"
  python3 -c 'import struct; open("PROMPT.U32", "xb").write(struct.pack("<5I", 504,3575,282,4649,314))'
  sha256sum MODEL.LM LOGITS.F32
  truncate -s 32M sd.img
  mkfs.fat -n NOMI sd.img
  mcopy -i sd.img MODEL.LM LOGITS.F32 PROMPT.U32 ::
)
```

| 重み | MODEL.LM SHA-256 | LOGITS.F32 SHA-256 |
| --- | --- | --- |
| W4 | `3564512a4ca12a99126e024e76c6dcffd50b6282a326cf2162f767525650e0c3` | `2676844f30d0638f10b363a6ff6675a0d9cd3ee983ff2bfce8848c974e28b992` |
| W8 | `82d658be2320d1058201751f8cec55d74391002f45c6f7cfbf05caa922a7573f` | `46a15da9f460c4262f4fa432b029cce69192918b80cf6de1e748b493045f134c` |

```bash
chip=esp32s3  # P4 rev3 では esp32p4
for rev in 59ab880 d4ee632; do
  src="$b/$chip-$rev-src"
  build="$b/$chip-$rev"
  mkdir "$src"
  git archive "$rev" | tar -x -C "$src"
  cp "$src/examples/llm-sd/sdkconfig.defaults" "$build.defaults"
  if [ "$chip" = esp32p4 ]; then
    echo 'CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n' >> "$build.defaults"
  fi
  printf '%s\n' CONFIG_NOMI_DUAL_CORE=y CONFIG_NOMI_PREFILL_BATCH=5 \
    CONFIG_NOMI_GENERATE_TOKENS=5 CONFIG_NOMI_SD_WEIGHT_CACHE_MIB=0 >> "$build.defaults"
  idf.py -C "$src/examples/llm-sd" -B "$build" -D IDF_TARGET="$chip" \
    -D SDKCONFIG="$build/sdkconfig" -D SDKCONFIG_DEFAULTS="$build.defaults" build merge-bin
done
python3 tools/profile_llm.py run "$b/$chip-59ab880" "$b/$chip-d4ee632" "$b/$chip-result" \
  --sd "$b/sd.img" --rounds 3 --timeout 43200 --csv "$b/$chip-steps.csv"
python3 tools/profile_llm.py recheck "$b/$chip-result" --breakdown --max-regression-pct 0
```

### 正規化の重みと作業領域を共有した結果

5 トークンで正規化の重みを共有し、Attention が使い終えた領域に FFN の 2 本の射影を書いた。`914652a` から `b2ff441` の間に、初回のモデル読み出しを 55,296 B 削減した。プロンプトの作業領域は 54,720 → 43,200 B、デコーダーのアリーナは 263,396 → 261,092 B に減った。

| チップ | 重み | first 秒 | decode 秒 | inference 秒 | 今回の短縮率 | `59ab880` からの短縮率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| S3 | W4 | 1.716382 → 1.610519 | 1.0798545 → 1.074949 | 6.025380 → 5.909598 | 1.92% | 31.87% |
| S3 | W8 | 2.300275 → 2.102822 | 1.968015 → 1.9677955 | 10.167848 → 9.970096 | 1.94% | 32.04% |
| P4 | W4 | 0.755063 → 0.741528 | 0.6130745 → 0.613062 | 3.197386 → 3.183922 | 0.42% | 30.67% |
| P4 | W8 | 1.147676 → 1.123645 | 1.075515 → 1.075350 | 5.445354 → 5.421176 | 0.44% | 31.13% |

上と同じ条件で各ビルド 3 起動、合計 24 起動。毎回 160,000 個のロジットがビット一致した。時間の矢印は `914652a` → `b2ff441`、短縮率はどちらも `inference`。右端は[別々の計測から両端を照合](#別々の計測から最初と最後のビルドを比べる)した。変更版は `e816b26` でビルドを始め、`src/llm.rs` の差分が `b2ff441` と一致することを確認した。

### PSRAM 上の射影行を直接使う

[`7947c43`](https://github.com/Hosi121/nomi/tree/7947c439a4423dd3bbb228ff3123614cbd6c1ab3) と [`1c3f57f`](https://github.com/Hosi121/nomi/tree/1c3f57f25e9dc3318969ab4567a2052c1700bd23) でキャッシュ容量をそろえ、同じ SD イメージから 3 回ずつ交互に起動した。TinyStories 15M、5 トークン入力、5 トークン生成、2 コア、FP32 KV、ESP-EMU 1.5.0 の中央値。全 24 起動で毎回 160,000 個のロジットがビット一致した。

| チップ | 重み | 常駐量 B | first 秒 | decode 秒 | inference 秒 | inference 短縮率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| S3 | W4 | 6,291,456 | 2.420535 → 1.740703 | 0.984787 → 0.566329 | 6.349697 → 4.005351 | 36.92% |
| S3 | W8 | 6,291,456 | 2.943019 → 2.468320 | 1.492795 → 1.321485 | 8.910417 → 7.744590 | 13.08% |
| P4 | W4 | 8,558,272 | 1.163466 → 0.880887 | 0.328680 → 0.170997 | 2.468171 → 1.548408 | 37.26% |
| P4 | W8 | 16,152,256 | 1.635464 → 1.373857 | 0.310070 → 0.167813 | 2.865644 → 2.025017 | 29.33% |

P4 では両形式の重みが全て PSRAM に入る。どちらのビルドも 2 トークン目以降の重み読み出しは SD から 0 B。S3 の W8 では毎回 9,861,042 B が残り、変更後の 1 トークン当たり平均 1.322 秒のうち 1.052 秒が読み出しコールバックだった。変更後の起動時からの PSRAM 使用量の上限は S3 で両形式とも 6,625,236 B、P4 で W4 が 8,984,796 B、W8 が 16,586,972 B。

`764873f` で PSRAM の行を両コアから直接使い、`1c3f57f` で W4 を 2 個ずつ FP32 に変換する 2 KiB の表を追加した。P4 のプロンプト処理は 1 回の変換を複数トークンで共有できる。ここにも表を使う試作では、キャッシュなしの `first` が 0.741528 秒から 0.761517 秒に延びたため、従来のシフトと変換を残した。

キャッシュを 0 MiB にした別の W4 比較でも、両チップで変更前後各 3 回の全ロジットが一致した。`inference` は S3 で 5.909842 → 5.858312 秒、P4 で 3.183922 → 3.183905 秒。P4 は実質同等だった。

SmolLM2-135M-Instruct W4 でも、同じ 2 ビルドを S3 は 6 MiB、P4 は 24 MiB の設定で各 3 回ずつ交互に起動した。入力は `The capital of France is` の 5 トークン、生成も 5 トークン。12 起動とも生成 ID と各 245,760 個のロジットがホストとビット一致した。

| チップ | 常駐量 B | first 秒 | decode 秒 | inference 秒 | inference 短縮率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S3 | 6,291,456 | 19.750611 → 18.325463 | 9.780159 → 9.361783 | 58.849715 → 55.756296 | 5.26% |
| P4 | 25,165,824 | 9.251301 → 8.010366 | 4.662127 → 4.222240 | 27.880528 → 24.881254 | 10.76% |

2 トークン目以降の SD 読み出しは変更前後とも 1 トークン当たり S3 で 69,494,340 B、P4 で 50,619,972 B。変更後の読み出しコールバックは各ステップの平均時間の 92.0% と 78.0% を占めた。ここにはワーカーが並行して計算した時間も含まれる。起動時からの PSRAM 使用量の上限はそれぞれ 7,068,628 B と 25,943,260 B で変わらなかった。

[上のビルド手順](#tinystories-15m-の短いプロンプト)で比較元を `7947c43`、比較先を `1c3f57f` に置き換える。`CONFIG_NOMI_SD_WEIGHT_CACHE_MIB` は両ビルドとも S3 で 6、P4 で 24 にする。チップ、重み形式、容量ごとに新しい作業ディレクトリを使う。

## W4 のプロンプト処理を分担する

[`1c3f57f`](https://github.com/Hosi121/nomi/tree/1c3f57f25e9dc3318969ab4567a2052c1700bd23) と [`84e96cc`](https://github.com/Hosi121/nomi/tree/84e96ccada60896bbb8c50c24508b5c453132639) を同じ SD イメージで各 3 回ずつ交互に起動した。両方とも 2 コア、FP32 KV、入力と生成は各 5 トークン。全 48 起動でホストの全ロジットが一致した。1 起動当たり SmolLM2-135M-Instruct は 245,760 個、TinyStories は 160,000 個を照合した。

| モデル | チップ | 重みキャッシュ上限 | first 秒 | decode 秒 | inference 秒 |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M | S3 | 0 MiB | 18.300341 → 14.357248 | 9.864910 → 9.8748305 | 57.758666 → 53.845372 |
| SmolLM2-135M | S3 | 6 MiB | 18.325463 → 14.785463 | 9.3617835 → 9.361784 | 55.756296 → 52.216298 |
| SmolLM2-135M | P4 | 0 MiB | 7.751292 → 6.779460 | 5.5921185 → 5.587221 | 30.100479 → 29.108363 |
| SmolLM2-135M | P4 | 24 MiB | 8.010366 → 7.510368 | 4.222240 → 4.2222395 | 24.881254 → 24.381254 |
| TinyStories 15M | S3 | 0 MiB | 1.570147 → 1.360147 | 1.074567 → 1.0745675 | 5.858312 → 5.648313 |
| TinyStories 15M | S3 | 6 MiB | 1.740703 → 1.740703 | 0.566329 → 0.5663295 | 4.005351 → 4.005352 |
| TinyStories 15M | P4 | 0 MiB | 0.741516 → 0.721516 | 0.613061 → 0.6130665 | 3.183905 → 3.163909 |
| TinyStories 15M | P4 | 24 MiB | 0.880887 → 0.880887 | 0.170997 → 0.170997 | 1.548408 → 1.548408 |

4〜5 トークンの入力で W4 の 32 要素ブロックが行内に収まる場合、8 KiB のバッファを重み 2 面と計算結果に分ける。ワーカーは直前のタイルの約 4 分の 3 を処理し、読み出し側も次の転送を終えると残りの行を計算する。短いタイルや作業領域が足りない場合は元の経路を使う。1 行内の積和順とスケールの適用位置は同じ。

SmolLM2 の初回はキャッシュなしで S3 が 21.55%、P4 が 12.54%、キャッシュありでそれぞれ 19.32%、6.24% 短縮した。生成中の 1 トークン当たりの読み出し量は同じ。キャッシュなしの S3 は `decode` が 0.10% 増え、キャッシュありの S3 も 0.5 µs 増えた。TinyStories はキャッシュありの初回が両チップとも変わらず、S3 の合計は 1 µs 増えた。`--max-regression-pct 0` はこの差も検出する。

[ビルド手順](#tinystories-15m-の短いプロンプト)の比較元と比較先を上の 2 つのコミットにし、`CONFIG_NOMI_SD_WEIGHT_CACHE_MIB` を両方とも表の値にする。SmolLM2 の重みとロジットは[次の節](#smollm2-135m-instruct-の短いプロンプト)の W4 と同じ。

## SmolLM2-135M-Instruct の短いプロンプト

`59ab880` と `d4ee632` の 2 コア版を、重みの形式ごとに同じ SD イメージで各 3 回ずつ交互に起動した。入力は `The capital of France is` の 5 トークン、生成も 5 トークン、FP32 KV、重みキャッシュなし。全 24 起動で生成 ID と各回 245,760 個のロジットがホストとビット単位で一致した。

| チップ | 重み | first 秒 | decode 秒 | inference 秒 | inference 短縮率 |
| --- | --- | ---: | ---: | ---: | ---: |
| S3 | W4 | 33.224154 → 20.446402 | 13.092777 → 9.9049705 | 85.570206 → 60.051113 | 29.82% |
| S3 | W8 | 38.009147 → 23.318576 | 24.4965385 → 18.479132 | 135.983539 → 97.224100 | 28.50% |
| P4 | W4 | 13.693239 → 7.604078 | 7.5030845 → 5.5824475 | 43.852523 → 29.916120 | 31.78% |
| P4 | W8 | 16.313128 → 9.652559 | 13.607387 → 9.5258325 | 70.732422 → 47.745343 | 32.50% |

この差は重み展開、Attention、SD バッファ変更を含む。W4 の初回の短縮率は S3 で 38.46%、P4 で 44.47% だった。W4 の内部 RAM の使用量の上限は S3 で 70,740 → 71,124 B、P4 で 70,356 → 74,316 B。変更後のワーカーの空きスタックはそれぞれ 3,064 B、3,560 B 以上だった。

W8 は[同じモデルと出力を用意する](#同じモデルと出力を用意する)の手順を使う。W4 は `pack-llm` の末尾を `w4` に変更し、SHA-256 の照合には下の値を使う。用意した `$b/sd.img` に対し、[TinyStories の比較](#tinystories-15m-の短いプロンプト)の `chip=esp32s3` で始まる手順を実行する。

```text
1a0dd8872ce7454e65ec36bc85c3febe84d1e18a46a2528faae58ff42d997554  MODEL.LM
6e7a1257eaa43dc2539324ecd0f3c5c72e35069869be63206932ef5045038e24  LOGITS.F32
```

## デコーダーの Attention だけを比較する

[`59ab880`](https://github.com/Hosi121/nomi/blob/59ab880/src/llm.rs) と [`53e663e`](https://github.com/Hosi121/nomi/blob/53e663e/src/llm.rs) の `attend_tile` を同じファームに入れ、各条件で旧→新、新→旧、旧→新の順に 3 回ずつ呼んだ。計測範囲は 1 層の Q の回転から重み付き V まで。重みの読み出し、QKV の生成、FFN、語彙への投影は含まない。

合成した Q・回転係数・KV を使い、14 通りの形状と FP32・BF16 KV の組み合わせを試した。各チップで 28 条件すべての中央値が短くなり、条件別の短縮率の中央値は S3 が **50.9%**、P4 が **60.4%**。毎回、旧版・新版・ホストの出力を照合した。28 条件を 1 巡したときの出力は合計 158,208 B。

例として SmolLM2 と同じ 9 Q ヘッド、3 KV ヘッド、幅 64 で 5 トークンを処理した時間を示す。隣接する Q ヘッドが KV の読み出しと展開を共有する。各ヘッドの内積、Softmax の和、V の加算は元の順序を保つ。

| 直前の履歴 | KV | S3、ms | P4、ms |
| ---: | --- | ---: | ---: |
| 0 | FP32 | 1.455 → 0.883 | 0.606 → 0.286 |
| 0 | BF16 | 1.671 → 0.956 | 0.735 → 0.323 |
| 511 | FP32 | 204.906 → 98.657 | 85.882 → 30.550 |
| 511 | BF16 | 241.933 → 110.952 | 108.094 → 36.837 |

## 同じモデルと出力を用意する

以下はリポジトリのルートから Bash で実行する。ESP-IDF 5.5.2、ESP-EMU 1.5.0、対象チップの Rust ツールチェーン、Python 3.11 以降、dosfstools と mtools を使う。`SMOLLM_DIR` に SmolLM2-135M-Instruct のローカルチェックポイント（リビジョン `12fd25f77366fa6b3b4b768ec3050bf629380bac`）を指定する。

```bash
set -e
cargo build --locked --release -p nomi-host
host="$PWD/target/release/nomi-host"
b=$(mktemp -d "$PWD/target/lm.XXXXXXXX")
"$host" pack-llm "${SMOLLM_DIR:?}" "$b/MODEL.LM" w8
"$host" stream-generate "$b/MODEL.LM" 504,3575,282,4649,314 5 1 --logits-out "$b/LOGITS.F32"
(
  cd "$b"
  sha256sum -c <<'HASH'
3090e3b189dd359c35e6ffb58ea87f0752cc3d64debb88db4476f12dfc53381f  MODEL.LM
61ef08fe063a63d0573098ba38294dd61ef787a82d6f16f29276a4f25589684b  LOGITS.F32
HASH
  truncate -s 256M sd.img
  mkfs.fat -n NOMI sd.img
  mcopy -i sd.img MODEL.LM LOGITS.F32 ::
)
```

初期プロンプトは `The capital of France is`。入力 5 トークン、生成 5 回、FP32 KV、キャッシュなし。出力は 49,152 語 × 5 回の FP32。独自のチェックポイントでは、同じ入力 ID をリトルエンディアンの `PROMPT.U32` としてカードにも置く。ホストとの一致はモデルの正答率を保証しない。

## 2 つのビルドと比較

```bash
chip=esp32s3  # P4 rev3 では esp32p4
for mode in serial pipeline; do
  d="$b/$chip-$mode"
  cp examples/llm-sd/sdkconfig.defaults "$d.defaults"
  if [ "$chip" = esp32p4 ]; then
    echo 'CONFIG_ESP32P4_SELECTS_REV_LESS_V3=n' >> "$d.defaults"
  fi
  if [ "$mode" = pipeline ]; then
    echo 'CONFIG_NOMI_DUAL_CORE=y' >> "$d.defaults"
  fi
  idf.py -C examples/llm-sd -B "$d" -D IDF_TARGET="$chip" \
    -D SDKCONFIG="$d/sdkconfig" -D SDKCONFIG_DEFAULTS="$d.defaults" build merge-bin
done
python3 tools/profile_llm.py run "$b/$chip-serial" "$b/$chip-pipeline" "$b/$chip-result" \
  --sd "$b/sd.img" --rounds 3 --timeout 43200 --csv "$b/$chip-steps.csv"
python3 tools/profile_llm.py recheck "$b/$chip-result" --breakdown --max-regression-pct 0
```

`run` は新しい出力先を使う。各起動の UART、ファーム、SDK 設定、比較条件のハッシュを残し、`summary.json` に全試行を保存する。`recheck` は保存したログから集計を再構築する。SD イメージやエミュレータ本体は保存しない。計測後に差し替わっていないか確認するときは、手元のファイルの SHA-256 を `manifest.json` と照合する。

計測中に `python3 tools/profile_llm.py progress "$b/$chip-result"` を実行すると、完了した起動の UART と保存済みの記録を照合し、起動数と各回の時間を表示する。
複数の計測先を並べて指定できる。実行中の起動は集計に含めない。中央値や回帰の判定には、全起動の完了後に `recheck` を使う。

途中で中断したときは、元の出力先を `--resume-from` で指定し、再開後の結果を別のディレクトリに保存する。

```bash
python3 tools/profile_llm.py run "$b/$chip-serial" "$b/$chip-pipeline" "$b/$chip-resumed" \
  --sd "$b/sd.img" --rounds 3 --timeout 43200 --resume-from "$b/$chip-result"
```

SD、エミュレータ、ファーム、SDK 設定、起動回数を照合し、先頭から連続して完了した起動の UART を再検査して取り込む。未完の起動は最初からやり直す。完了記録の欠落、出力不一致、ウォッチドッグの発火があれば中止する。元のディレクトリは変更しない。

比較で許す SDK 設定の差は `CONFIG_NOMI_DUAL_CORE` のみ。ワーカーの空きスタックの下限は既定で 512 B。`--max-regression-pct 0` は 3 指標のどれか 1 つでも遅くなれば失敗する。生成中にウォッチドッグが発火した試行、トークン列が違う試行は採用しない。既定では全起動でメモリの割り当て量とステップごとのモデル読み出し量も揃える。

### SD 読み出しの影響を調べる

`run` と `recheck` に `--breakdown` を付けると、初回の計算（`first step`）と後続の 1 トークン（`decode/token`）を分けて、SD から読んだ重みのバイト数、読み出し回数、時間の内訳を表示する。過去の記録にも使える。重みの常駐量と、起動後の PSRAM 使用量の上限も確認できる。

| 表示 | 集計範囲 |
| --- | --- |
| `read` | モデルファイルの読み出し中に経過した時間。別コアの計算と重なる部分を含む |
| `yield` | ウォッチドッグ対策で呼び出し側が待機した時間 |
| `other` | ステップの経過時間から上の 2 項目を引いた残り。計算やワーカーとの同期を含む |

各時間は該当する全ステップの算術平均で、`read` の割合は読み出し時間の合計をステップ時間の合計で割る。初回には重みキャッシュの準備を含め、推論開始前のセットアップと参照ロジットの検査は除く。回帰判定には従来どおり `first`（セットアップ込み）、`decode`、`inference` の起動ごとの値から求めた中央値を使う。

### 省いた読み出し量と作業領域を検証する

同じ SD イメージで実装が省くバイト数を計算できる場合は、`run`、`progress`、`recheck` に同じ `--expect-saved-bytes` を付ける。引数は順に、初回ステップのモデル読み出し、プロンプトの作業領域、デコーダーのアリーナの削減量を B で指定する。

たとえば TinyStories 15M の 5 トークンをまとめて処理するとき、各層で 2 本の FP32 正規化ベクトルを 1 回ずつ読めば、重複分は `(5 − 1) × 6 層 × 2 本 × 288 要素 × 4 B = 55,296 B` になる。読み出しだけを変えたビルドを比較する場合は `--expect-saved-bytes 55296 0 0` を指定する。

削減量は全起動で指定値と一致する必要がある。1 B でも多いか少ない場合、2 ステップ目以降の読み出し量、I/O バッファ、常駐させた重みの量が変わった場合は失敗する。全ロジットのビット一致も毎回検査する。指定した削減量は `summary.json` の `expected_savings_bytes` に残る。

### 別々の計測から最初と最後のビルドを比べる

`recheck` に `--baseline-from` を付けると、以前の計測の `baseline` と今回の `candidate` を比較できる。両方の記録の全起動と集計を再検証し、SD イメージ、ESP-EMU、起動回数と対象 2 ビルドの `sdkconfig` が一致する場合に限って、両端の中央値を表示する。両端で期待するバイト数の差を指定する。過去の記録は書き換えない。

```sh
python3 tools/profile_llm.py recheck "$latest" --baseline-from "$earlier" \
  --expect-saved-bytes 55296 11520 2304 --max-regression-pct 0 --csv endpoints.csv
```

同じ SD イメージを使って両端を新しくビルドする場合は、[TinyStories の手順](#tinystories-15m-の短いプロンプト) の 2 番目のリビジョンを `b2ff441` に変更する。`run` と `recheck` の両方に同じ `--expect-saved-bytes` を付ける。
