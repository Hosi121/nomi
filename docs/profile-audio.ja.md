# 話者照合と時系列モデルを検証する

[共通ファームを作る](verify-profile.ja.md#共通ファームを作る) で準備したファームとシェル変数を使う。
同じ話者照合でも、前処理を含めるか、前の音声を再利用できるかで測る範囲が変わる。

| 目的 | チップ | 計測範囲 |
| --- | --- | --- |
| [推論器の速度を比べる](#話者照合を公式-wav-から再現する) | P4 | INT16 特徴量から 512 B の埋め込みまで |
| [前処理も比べる](#p4-で-wav-から埋め込みまでを比べる) | P4 | メモリ上の WAV のデコードから埋め込みまで |
| [重複区間を再利用する](#連続音声の重なった区間を再利用する) | P4 | PCM から埋め込みまで。初回と窓の更新を分ける |
| [時系列モデルの状態を検証する](#連続した入力で時系列モデルの履歴を検査する) | S3・P4 | 系列の各更新。通常版や展開済み計画とも比較できる |

## 話者照合を公式 WAV から再現する

共通ファームを `chip=p4` で用意する。[前処理専用のテスト](../tests/speaker_input) は同じ ESP-DL の `SpeakerVerification` をそのままビルドして、メルフィルタバンク、平均の減算、INT16 量子化を実行する。テスト用の呼び出し元だけに `-fno-access-control` を指定して非公開の入力を取り出す。下の例では、分散を求める途中の二乗平均も両側で照合する。

```sh
mkdir -p "$b/wav"
idf.py -C tests/speaker_input -B "$b/wav" -D IDF_TARGET=esp32p4 \
  -D SDKCONFIG="$b/wav/sdkconfig" -D NOMI_CATALOG_ESPDL="$espdl" build merge-bin
```

この前処理ファームは [一括計測](profile-matrix.ja.md#入力を作って同じ条件で測り直す) でも使う。以下は 1 件を詳しく調べる例。

```sh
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

### 推論時間と中間出力を読む

`show` の `clean` は特徴量を置いた後の推論時間。`incl. input` には INT16 入力のコピーも含む。いずれも WAV の前処理は含まない。
[前処理を含めた計測](#p4-で-wav-から埋め込みまでを比べる) では同じ試行で合計時間を測る。

P4 の話者照合モデルでは、[フレーム統計の集約](../host/src/espdl/reduce.rs) を導入した `a8cf575` 以降、INT8 の各フレームを必要なときだけ INT16 に広げて集計する。
平均との差を INT16 に飽和させ、二乗した値をフレームごとに偶数丸めしてから合計する。
幅を広げた系列、中間の差、丸めた二乗は、この先の演算や外部出力が必要とするときだけ保存する。
この演算を含むパックは対応するファームウェアと組み合わせる。

以下は 2026 年 12 月 17 日時点の 3 秒・6 秒用パックの対応。番号は 0 始まりで、左が Nomi、右が ESP-DL。変換器を更新したら `reference.csv` で番号と出力の長さを確認する。

| 比べる出力 | Nomi の演算 | 検証に追加する指定 |
| --- | --- | --- |
| 平均 | `Wide.FrameMean` | `--require-match 6 9 --require-match 7 10` |
| 二乗平均 | `Wide.FrameMean` | `--require-match 8 13` |
| 結合後の全体 | 2 回目の `Copy` | `--require-match 14 18` |

### 省メモリ配置を比べる

同じ入力で省メモリ配置も試す場合は次のようにする。両方式が同一のパックになる場合もある。

```sh
python3 "$v" run p4 "$sv" "$nomi" "$dir/small" --plan small --input "$dir/input.i16" \
  --reference-image "$ref" --cores 2 --rounds 3 --require-match 8 13
python3 "$v" compare "$dir/profile" "$dir/small" --allow-plan-change
python3 "$v" choose "$dir/profile" "$dir/small" --max-arena-bytes 2000000
python3 "$v" html "$dir/small" --baseline "$dir/profile" --allow-plan-change --output "$dir/small.html"
```

## P4 で WAV から埋め込みまでを比べる

上で設定した `b`、`dir`、`sv`、`wav`、`seconds` を使う。実行するパックはホストでコンパイルするか、同じモデルを `tune` で選んだ `selected/model.q8` を使う。入力をアリーナに置く `full` と `small` に対応する。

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

## 連続音声の重なった区間を再利用する

前節のパイプライン用ファームと `pack` を使う。3 秒窓なら 6 秒以上、6 秒窓なら 9 秒以上の WAV を用意する。公式例の `audio_a.wav` と `audio_b.wav` はどちらの窓でも使える。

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

## 連続した入力で時系列モデルの履歴を検査する

ESP-DL の `StreamingCache` は過去のフレームを次の推論に渡す。同じ入力を何度も流すと状態が進むので、独立した入力の `verify_profile.py run` と区別する。[対象チップの共通ファーム](verify-profile.ja.md#共通ファームを作る) で用意した Nomi と ESP-DL、、固定した ESP-DL の公式チュートリアルを使う。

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

### 繰り返し推論で計画を再利用する

短い推論では毎回の演算列の読み取りが目立つ。上の計測を対照に、同じファームで初回だけ演算を展開する場合を比べられる。

```sh
python3 tools/profile_sequence.py "$chip" "$t/streaming_model.espdl" "$nomi" "$b/prepared" \
  --reference-image "$ref" --batch-model "$t/model.espdl" --chunks 16 --rounds 3 \
  --prepared --baseline "$b/sequence"
```

`--prepared` では Nomi だけが PSRAM に演算列を保持する。時間の計測と演算ごとの出力照合で同じ展開済み計画を使う。追加バイト数はアリーナと別に記録し、準備時間には必要量の計算、確保、展開を含める。`--baseline` は通常版の UART、CSV、JSON を同じ入力・両ファームのハッシュ・ホストの期待値で再検査する。両方を再検査するには上のコマンドに `--recheck` を付ける。

回収までの更新回数は、準備時間を 1 回あたりの推論時間の中央値の差で割り、切り上げた推定値。入力コピー、履歴の初期化、計測用フックは推論時間から除く。差がゼロ以下なら回収できない。短い系列やメモリに余裕のない場合は通常版を使える。

Rust は `Model::operation_count` 個の `Op::EMPTY` を用意して `Model::prepare` に渡す。ESP-IDF は [nomi.h](../esp-idf/include/nomi.h) の `nomi_i8_plan_size` で必要量を調べ、16 バイト境界の領域を `nomi_i8_plan_init` に渡す。成功後は `nomi_i8_run_plan` または `nomi_i8_run_plan_dual` を繰り返し呼べる。元のパックと展開先は最後の推論が完了するまで移動・変更・解放しない。展開先はビルド固有で、永続化しない。複数の系列で共有できるのはパックと展開済み計画で、アリーナは系列ごとに分ける。

[ESP-EMU の計測手順に戻る](verify-profile.ja.md)
