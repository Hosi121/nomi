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
