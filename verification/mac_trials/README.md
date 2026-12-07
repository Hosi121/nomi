# S3・P4 の INT8 畳み込みで何を省けるか

公式の MobileNetV2 と YOLO11n の重みと中間活性を使い、積和を省く2つの方法と、同じ積和を少ない命令で実行する方法を比べた。Nomi に採用したのは16入力の1×1＋ReLU の画素ループ。写真1枚の分類が S3 で 2.49 ms、P4 で 0.94 ms 短くなった。下表は ESP-EMU 1.4.0 上のゲスト時間。実機の PSRAM・キャッシュの待ち時間や消費電力は未計測。[全サンプルとハッシュ](results.json)

## モデル全体

同じモデルファイルを Nomi の変更前 `2e02a1f` と変更後 `b4d6fdd` で実行した。1回ウォームアップ後、通常フレームと演算別計測フレームを交互に実行し、通常3回の中央値を採った。S3 は 160 MHz・8 MiB PSRAM、P4 rev3 は 400 MHz・32 MiB PSRAM。ESP-IDF は 5.5.2。公式の列は同じ写真・設定で取得済みの ESP-DL 3.3.16 の中央値。[ESP-DL の生データ](../mobilenetv2_kernel_results.json)

| モデル・写真 | チップ | Nomi 1コア 前 → 後 (ms) | Nomi 2コア 前 → 後 (ms) | ESP-DL 2コア (ms) |
| --- | --- | ---: | ---: | ---: |
| MobileNetV2 224・猫 | S3 | 244.095 → 239.125 | 138.010 → **135.519** | 143.837 |
| MobileNetV2 224・猫 | P4 | 90.732 → 88.852 | 48.466 → **47.526** | 50.524 |
| YOLO11n 320・バス | S3 | 580.531 → 581.118 | 306.689 → 307.025 | 374.840 |
| YOLO11n 320・バス | P4 | 191.709 → 191.733 | 98.880 → 98.889 | 120.997 |

16入力チャネルと16出力レーンで1タイルになると、内側の入力タイルループが消える。そこで PIE のハードウェアループを画素に割り当て、ポインタの更新とロード・ストアを同じ命令にまとめた。ReLU は各画素で同じゼロベクトルを使う。MobileNetV2 の 112×112、16→96 の層単体は2コアで S3 が 9.087 → 6.269 ms、P4 が 3.420 → 2.479 ms。YOLO11n ではモデル全体が S3 で 0.11%、P4 で 0.01% 遅くなった。[S3](../../esp-idf/isa/s3.S) · [P4](../../esp-idf/isa/p4.S) · [画素数・ストライド・最終ストアの Quint 検査](../conv_strips.qnt)

計測付きアプリは S3 で 251,136 → 251,280 B、P4 で 254,112 → 254,256 B。アリーナは分類器 1,505,280 B、検出器 716,800 B。ワーカーは両機種 4,748 B。写真に加えて固定パターン、符号付き乱数、極値の帯、全ゼロを試し、1コア・2コアの各フレームで分類器の1,000バイトと検出器の302,400バイトが ESP-DL の参照値と一致した。全ゼロ入力の分類では S3 の Nomi が 151.862 ms、ESP-DL が 143.840 ms だった。モデル全体の再現には既存の検証アプリを使う。[ビルド・計測と合成入力の手順](../README.md#mobilenetv2-benchmark)

## MobileNetV2 のゼロスキップ

横に隣接する2画素でともにゼロのチャネルを取り除くと、その重みはどちらの画素にも読まずに済む。試作は残すチャネルのオフセットと2画素の値を1回集め、全出力ブロックで共有する。16レーンの符号付き積和を使った。リスト用の作業領域は最大 3,840 B。重みの疎性を使う XNNPACK では訓練済み重みを事前に並べ替えられる。今回の入力活性は画素ごとに異なり、リスト構築も計時対象になる。[XNNPACK の疎な推論](https://research.google/blog/accelerating-neural-networks-on-mobile-and-web-with-sparse-inference/)

各層で写真の中間活性から12組を取り、全出力チャネルの生の積和を求めた。1コア、5回の中央値、単位は µs。表の同時ゼロは12組での合計。直接法も試作も同じ入力・重みをフラッシュから読む。両方ともバイアス・丸め・活性化前の i32 をメモリに書く。この実験の直接法は Nomi の `nomi_mac16` を呼ぶ。上のモデル全体で使う融合カーネルは丸めとストアまでレジスタ内で実行する。

| 入力形状・出力 | 同時ゼロ S3 / P4 | S3 直接 → 疎 | P4 直接 → 疎 |
| --- | ---: | ---: | ---: |
| 112×112、16→96 | 4 / 192 ・ 3 / 192 | 584 → 611 | 106 → **95** |
| 14×14、96→576 | 2 / 1,152 ・ 2 / 1,152 | 3,927 → 6,244 | 758 → 1,602 |
| 7×7、960→320 | 576 / 11,520 ・ 573 / 11,520 | 4,940 → 20,546 | 1,524 → 7,325 |

96→576 の層で入力値を ±3 とし、各画素対に共通するゼロの数だけを変えた。48/96 がゼロのときは S3 が 3,928 → 4,624 µs、P4 が 758 → 967 µs。72/96 では S3 が 3,927 → 3,806 µs、P4 が 758 → 648 µs と逆転した。96/96 では早期リターンが効き、疎な経路は 228 / 83 µs だった。試した密度の間にある損益分岐点は未特定。P4 の16→96に限っては写真でも11 µs短かったが、融合経路を置き換えたモデル全体の利得は未確認。既定のランタイムにはこの試作を含めていない。

## YOLO11n の整数 Winograd

3×3、ストライド1の畳み込みで 2×2 出力を1組にする Winograd F(2×2, 3×3) を試した。入力・出力チャネルの組あたりの乗算は 36 → 16。ホストがフィルターの変換行列を2倍して整数化し、ターゲットが逆変換の最後で4で割る。変換後の入力と重みは INT16、積の和と逆変換は i32。128入力でも、積の絶対値の和は1係数あたり最大 128×512×1,152、逆変換の9項も i32 に収まる。フィルターは元の INT8 の9バイトに対し変換後は32バイト必要になる。[Lavin & Gray, Fast Algorithms for Convolutional Neural Networks](https://arxiv.org/abs/1509.09308)

写真から各層12タイルを取り、境界でのゼロパディングも含めた。フィルター変換は計時外。入力変換、16個の積和、逆変換、4画素の出力復元は計時に含む。内積版は入力8チャネルを1命令で縮約し、出力8レーン版は変換済み重みを並べ替えて独立した8出力を同時に蓄積する。変換入力用の作業領域は最大 4,096 B、8レーン版にはさらに16×8個の i32 中間値が必要。下表の直接法は8レーン版と同じバンクで測った値。[Rust の変換](bench.rs) · [ターゲット別の積和ループ](lanes.S)

| 層 | S3 直接 / 内積 / 8レーン (µs) | P4 直接 / 内積 / 8レーン (µs) |
| --- | ---: | ---: |
| op 106、40×40、64→64 | **2,826** / 4,994 / 4,429 | **583** / 1,806 / 1,315 |
| op 122、20×20、128→64 | **3,561** / 7,805 / 6,703 | **876** / 2,768 / 2,063 |

両層とも8出力をまとめると速くなる。それでも2層での直接 INT8 の方が速く、変換済み重みの常駐量も小さい。これは選んだ層・配置での判断で、変換をタイル間で再利用する実装や実機のタイミングは未検証。

## 層の比較を再現する

リポジトリのルートで実行する。ESP-IDF 5.5.2、ESP-EMU 1.4.0、NumPy、Pillow 12.1.1 と各チップの Rust ターゲットを使う。`upstream` は ESP-DL の `1fedcc4a67ce1dcedb7132526df2e089d2d6f798` チェックアウト。ビルド先と生成する入力バンクはリポジトリの外に置ける。

```sh
chip=s3                         # p4 でも繰り返す
out=$(mktemp -d)
upstream=/absolute/path/to/esp-dl
cargo build --release --locked -p nomi --lib --target-dir "$out/host"
cargo build --release --locked -p nomi-host --target-dir "$out/host"
rustc --edition=2024 -C panic=abort -C opt-level=3 verification/mac_trials/extract.rs \
  --extern "nomi=$out/host/release/libnomi.rlib" -L "dependency=$out/host/release/deps" -o "$out/extract"
curl -fL https://raw.githubusercontent.com/ultralytics/assets/f87be446817321d32d1b6c0d4fec6d0ae1792f71/im/bus.jpg -o "$out/bus.jpg"
python3 tools/prepare_mobilenet_bench.py "$chip" "$upstream" "$out/mobile" --binary "$out/host/release/nomi-host"
python3 tools/verify_int8.py "$chip" "$upstream/models/coco_detect/models/$chip/coco_detect_yolo11n_320_s8_v1.espdl" \
  "$out/yolo" --bench-photo "$out/bus.jpg" --binary "$out/host/release/nomi-host"
python3 verification/mac_trials/fixtures.py "$chip" "$out/extract" "$out/mobile" "$out/yolo" "$out/trials.bank"
```

`fixtures.py` はパック・写真入力・ホストの全出力を記録済みの SHA-256 と照合する。S3 の直接 INT8 積和は途中和も20ビット以内に収まることを NumPy の i64 で検査し、各ターゲットで直接法と試作の全要素を独立に計算した期待値と照合する。共有ゼロ数を変える場合は `--sweep`、Winograd の8レーン配置は `--blocked` を付け、バンクを再生成して以下のビルド・実行を繰り返す。

```sh
app=$PWD/verification/mac_trials
if [ "$chip" = s3 ]; then
  target=xtensa-esp32s3-none-elf
  cargo +esp build --release --locked -Zbuild-std=core --target "$target" \
    --manifest-path "$app/Cargo.toml" --target-dir "$out/rust"
else
  target=riscv32imafc-unknown-none-elf
  cargo build --release --locked --target "$target" \
    --manifest-path "$app/Cargo.toml" --target-dir "$out/rust"
fi
idf.py -C "$app" -B "$out/idf" -D "IDF_TARGET=esp32$chip" -D "SDKCONFIG=$out/idf/sdkconfig" \
  -D "TRIAL_BANK=$out/trials.bank" -D "TRIAL_ARCHIVE=$out/rust/$target/release/libnomi_mac_trials.a" build merge-bin
python3 tools/check_qemu.py "$out/idf" --esp-emu esp-emu --chip "esp32$chip" --marker 'nomi: MAC trials PASS'
```

各バンクで両経路を1回ずつウォームアップし、以降5回は先に走る経路を交互に入れ替える。`results.json` の `direct_us` と `trial_us` は実行順のサンプル。`photo` の入力番号 0 は写真、1 と 2 は op 40 の全ゼロ・全非ゼロの対照。`sweep` の入力番号は共通してゼロにしたチャネル数。モデル全体の `clean_by_cores` は通常計測だけを含む。
