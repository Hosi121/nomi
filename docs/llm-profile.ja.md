# SD からの生成を計測する

このページでは言語モデルの生成を扱う。Depth Anything や SmolVLM などの SD 版は [工程別の計測](profile-sd.ja.md)、量子化した `.espdl` の演算別比較は [ESP-EMU の計測手順](verify-profile.ja.md) を参照。

[profile_llm.py](../tools/profile_llm.py) は同じ読み取り専用 SD イメージで 2 つのビルドを交互に起動する。ホストの全ロジットと 1 ビットでも違う試行があれば、速度の集計を中止する。ESP-EMU のゲスト時間であり、実機の SD 転送速度や消費電力は測っていない。

## 比較するもの

[llm-sd](../examples/llm-sd) で `CONFIG_NOMI_DUAL_CORE=y` を選ぶと、呼び出し側が次の重みを読みながら、もう片方のコアが直前のブロックを計算する。1 つの 8 KiB バッファを交互に使う。端数の重み、量子化スケール、出力の加算順はそのまま保つ。短い転送では呼び出し側だけで処理する。

| 指標 | 区間 |
| --- | --- |
| `first` | SD マウント直後から最初の生成コールバック開始まで。プロンプト読込、メモリ確保、重みキャッシュの初期化を含む |
| `decode` | 最初の生成を除く各ステップの `elapsed_us` の中央値 |
| `inference` | 初回を含む全ステップの `elapsed_us` の合計。初回の重みキャッシュ構築を含む。セットアップと各コールバック内の照合を除く |

表示は各起動で求めた値の中央値。CSV の `request_us` は累積時刻なので、2 回目以降には前のロジット照合時間も入る。`read_us` と `yield_us` は呼び出し側の内訳で、並列実行中には同じ時間に演算が進む。`other_us` は残り時間であり、演算の総時間としては使えない。読み出し回数は増えても、各ステップが要求した重みのバイト数は揃える。

## TinyStories 15M の短いプロンプト

ESP-EMU 1.5.0、ESP-IDF 5.5.2 で `59ab880` と `90082e2` を交互に各 3 回起動した。
両方とも 2 コア、FP32 KV、8 KiB 読み出し、重みキャッシュなし。入力 5 トークンを一括で処理し、5 トークン生成した。
各起動で生成 ID と 160,000 個の FP32 ロジットがホストにビット単位で一致した。

| チップ | 重み | first 秒 | decode 秒 | inference 秒 |
| --- | --- | ---: | ---: | ---: |
| S3 | W4 | 2.668470 → 2.018381 | 1.503748 → 1.503770 | 8.673512 → 8.023710 |
| S3 | W8 | 3.596206 → 3.016145 | 2.769977 → 2.7699965 | 14.669691 → 14.089440 |
| P4 | W4 | 1.221089 → 0.961085 | 0.8477575 → 0.8477575 | 4.592219 → 4.332223 |
| P4 | W8 | 1.730439 → 1.670346 | 1.5365335 → 1.536468 | 7.871929 → 7.811769 |

短いプロンプトでは、W4・W8 の重みを 2 個ずつ展開して複数の入力で共有する。各トークン内の FP32 加算順と 32 重みごとのスケール適用位置は保つ。
このモデルは Q と KV が各 6 ヘッドで、GQA の共有経路は使わない。効果は主に最初の応答に現れた。
S3 の `decode` は W4 で 22 µs、W8 で 19.5 µs 遅くなり、どちらも `--max-regression-pct 0` では失敗する。

再現には llama2.c 形式の `stories15M.bin` を `pack-v0` で変換する。以下は W4 の例。
ファームは下の手順で両リビジョンとも `pipeline` 設定を使い、`CONFIG_NOMI_PREFILL_BATCH=5` と `CONFIG_NOMI_GENERATE_TOKENS=5` を指定する。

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
python3 tools/profile_llm.py recheck "$b/$chip-result" --max-regression-pct 0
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

比較で許す SDK 設定の差は `CONFIG_NOMI_DUAL_CORE` のみ。ワーカーの空きスタックの下限は既定で 512 B。`--max-regression-pct 0` は 3 指標のどれか 1 つでも遅くなれば失敗する。生成中にウォッチドッグが発火した試行、トークン列やメモリ条件が違う試行は採用しない。
