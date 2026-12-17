# 配布カタログ外の10モデルで対応範囲を測る

## 評価前に固定する条件

ESP-DL 3.3.16 の[既存52件](../tests/fixtures/espdl_catalog.json)を使って改善した変換器が、別のモデルにどこまで通用するかを調べる。最初の目標は **チップごとに10件中8件**。合計20件を重複のないモデル数とは数えない。

2026年12月15日に[新しい10件の入力形状・配布元・SHA-256](../tests/fixtures/espdl_holdout.json)を固定した。最初に試す変換器と実行系は `d1ad587`。モデルを差し替えず、後から追加した汎用演算による再試験は初回の成績と分ける。

| 用途 | 2件の内訳 | 照合する範囲 |
| --- | --- | --- |
| 検出 | [YuNet](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) と [NanoDet](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_nanodet) | それぞれ12出力と6出力、枠の選別は含まない |
| 画像分類 | [SqueezeNet 1.1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.squeezenet1_1.html) と [ShuffleNet V2 ×0.5](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.shufflenet_v2_x0_5.html) | 全クラス |
| 領域分割 | [PP-HumanSeg](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/human_segmentation_pphumanseg) と [U²-NetP](https://github.com/danielgatis/rembg/releases/tag/v0.0.0) | 人物の領域と顕著な物体の領域。U²-NetPは補助出力を含む7出力 |
| 文字認識 | [MNIST-8](https://huggingface.co/onnxmodelzoo/mnist-8) と [Alphabet](https://huggingface.co/hermitkk/alphabet-classifier/tree/7731d627211380deb0cc2a3a38205f3a1bb3f12b/outputs/exports) | 切り出された単文字の全クラス |
| 音声 | [openWakeWord](https://github.com/dscripka/openWakeWord/releases/tag/v0.5.1) の Alexa と Hey Jarvis | 16×96の特徴量からの起動語判定。特徴抽出は含まない |

1. 元モデルはバッチ1、指定解像度、全出力を保持する。ONNX の静的な形状の確定と等価な演算表現への変換は許す。モデルごとに Rust・C・アセンブリを追加する、出力を落とす、重みを再学習する、入力を縮小する、といった方法は合格に数えない。
2. [ESP-PPQ](https://github.com/espressif/esp-ppq) 1.3.16 の W8A8 でチップごとに変換する。校正はモデルごとに同じシードから始め、指定範囲の一様乱数を32サンプル使う。ESP-DL と Nomi で同一の量子化ファイルを共有する。量子化前後の予測精度や実データでの有用性はこの試験から判断できない。
3. ESP-EMU 1.5.0、ESP-IDF 5.5.2、2コア。S3 は160 MHz・8 MiB、P4 rev3 は400 MHz・32 MiB。Nomi の全体読込を先に使い、メモリ不足時は同じチップの `small`、`stream` も試せる。採用した配置を記録する。
4. [既存の4入力](../tools/int8_inputs.py)の `fixed`、`random`、`edges`、`zeros` を各1回以上照合する。ホスト、Nomi ファーム、ESP-DL ファームで全出力の長さと SHA-256 が一致した場合だけ1件とする。速度の勝敗は採点しない。
5. 量子化不能、ESP-DL の実行不能、変換器の未対応、メモリ不足、出力の不一致、未測定を区別する。いずれも分母に残す。特定の失敗を修正した後も、元のファイルに対して4入力を再確認する。

配布元ごとのモデルの利用条件に従うこと。重みはリポジトリに含めていない。

## 再試験で S3 は 8/10、P4 は 9/10

初回の `d1ad587` で4入力すべてを確認できたのは、両チップとも YuNet、Alphabet、Alexa の3件だった。
汎用演算を追加した `1f75d60` で同じ10件を再試験した。量子化ファイルをそのまま使えたのは S3 で7件、P4 で8件。各チップで下記の互換変換を1件ずつ含めると、どちらも当初の目標に届いた。再試験ではすでに各モデルの失敗原因を調べている。

表は再試験の `fixed` 入力での **Nomi / ESP-DL** の推論時間（µs）。ESP-EMU、2コア、`full`、ウォームアップ後3回の中央値。入力コピーと演算別の計測は除外した。表の17件はすべて Nomi が速かった。実データや実機の速度は未評価。

| モデル | S3 | P4 |
|---|---:|---:|
| YuNet | 226,038 / 325,678 | 90,782 / 110,370 |
| NanoDet | 252,333 / 1,315,219 | 98,678 / 217,441 |
| SqueezeNet | 91,680 / 147,744 | 34,933 / 56,114 |
| ShuffleNet V2 | 29,658 / 152,550 | 10,621 / 35,528 |
| PP-HumanSeg | 254,033 / 428,103 | 87,664 / 104,503 |
| U²-NetP | ESP-DL がメモリ不足 | 2,095,785 / 2,527,729 |
| MNIST-8 | 1,893 / 18,685 | 738 / 6,448 |
| Alphabet | 2,632 / 12,515 | 973 / 4,391 |
| Alexa | 233 / 294 | 59 / 135 |

* S3 の ShuffleNet は `split-shifts` で線形畳み込みの左シフトを分離した。P4 の U²-NetP は `earlier-add` で同じ形状、同じ量子化指数の加算に限り、先に確保した入力を第1引数にした。[変換ツール](../tools/espdl_compat.py)は変更前後のホスト出力を4入力で照合し、親ファイルのハッシュを記録する。両ファームには同じ変換後ファイルを渡した。
* S3 の U²-NetP では ESP-DL が 32,700 KiB を要求し、確保できる最大のブロックは 8,064 KiB だった。別途 Nomi の `small` と `--cooperative` で作業領域を 27,136,000 から 7,828,020 バイトに削減した。7出力の計 716,800 バイトは4入力ともホストの `full` と一致し、1,591演算の出力もホストの `small` と一致した。`fixed` の入力コピーと待機を含めた3回中央値は 8.049 秒。比較の合格数には含めていない。
* Hey Jarvis は `If` の両側を実行して結果を選ぶ `static-choice` を別枠で試した。4入力に加え、分岐の両側を通る `high`、`low` も両チップで一致した。元の制御フローを持つ量子化ファイルとの比較がないため、両チップとも合格数から除外した。

## 同じ条件で検査する

[変換結果と期待する出力のハッシュ](../tests/fixtures/espdl_holdout_exports.json)も固定している。
[共通ファームの手順](verify-profile.ja.md#共通ファームを作る)で両ファームを用意し、Nomi は両チップで `CONFIG_NOMI_ESPDL_TRANSFORMER=y` を有効にする。変換には ESP-PPQ が入った Python 環境を使う。固定カタログ 52 件の結果は [一括計測](profile-matrix.ja.md) で別に集計する。

以下は S3 の ShuffleNet の例。`$src` に配布元から取得したファイルを置き、`$b` に新しい作業ディレクトリを指定する。

```sh
mkdir -p "$b/original/s3" "$b/compatible/s3"
python3 tools/prepare_profile_holdout.py s3 "$src/shuffle.pth" "$b/original/s3/shuffle.espdl"
python3 tools/espdl_compat.py split-shifts "$b/original/s3/shuffle.espdl" "$b/compatible/s3/shuffle.espdl"
for pattern in fixed random edges zeros
do
  python3 tools/verify_profile.py run s3 "$b/compatible/s3/shuffle.espdl" "$nomi" \
    "$b/run/s3/shuffle/$pattern" --reference-image "$ref" --reference-ops \
    --cores 2 --rounds 3 --check-ops --pattern "$pattern"
done
```

他のモデルも `run/チップ/ファイル名の拡張子を除いた部分/入力名` に保存する。Hey Jarvis は変換時に `--static-choice` を付け、`python3 tools/espdl_choice.py "$b/probes"` が書き出した2入力を `--input` で追加する。集計では未測定も分母に残し、ファームや変換器が途中で変わっていないか、変換元と全出力が一致するかを検査する。

```sh
python3 tools/profile_holdout.py "$b/run" --original "$b/original" --compatible "$b/compatible" \
  --min-rounds 3 --require-per-chip 8 --csv "$b/holdout.csv"
```
