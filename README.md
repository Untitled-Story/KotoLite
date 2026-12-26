<div align="center">
  <img src="docs/logo.svg" alt="KotoLite" width="460" />
  <h1>KotoLite</h1>
  <p><strong>73 MiB 単一ファイル・BERT 不要・44.1 kHz 日本語音声合成エンジン</strong></p>

  <p>
    <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/License-AGPL--3.0-blue.svg" /></a>
    <a href="docs/benchmarks.md"><img alt="ONNX: 73.02 MiB" src="https://img.shields.io/badge/ONNX-73.02%20MiB-success.svg" /></a>
    <a href="#benchmarks"><img alt="Audio: 44.1 kHz" src="https://img.shields.io/badge/Audio-44.1%20kHz-orange.svg" /></a>
    <a href="https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus"><img alt="JVNV: CC BY-SA 4.0" src="https://img.shields.io/badge/JVNV-CC%20BY--SA%204.0-lightgrey.svg" /></a>
  </p>

  <p><a href="docs/benchmarks.md">ベンチマーク</a> · <a href="#audio-demos">試聴サンプル</a> · <a href="#quick-start">クイックスタート</a></p>
</div>

**日本語** | [English](README.en.md) | [中文](README.zh-CN.md)

---

KotoLite は [`Style-Bert-VITS2 (JP-Extra)`](https://github.com/litagin02/Style-Bert-VITS2) をベースとした、オフライン・低リソース環境向けの軽量日本語音声合成エンジンです。推論時に必須だった `DeBERTa-v2-large`（`1,257 MiB`）を `5.27M` パラメータの `KotoContextNet` に置き換え、周波数帯域別の混合精度 ONNX 量子化（`tiered`）を適用しています。

同一の JVNV 156 発話データセットを用いた比較評価において、元の `Style-Bert-VITS2`（`1,496.52 MiB`）と同等水準以上の `NISQA MOS`・話者類似度（`SIM`）・静音フロアを維持しつつ、配置サイズを **`73.02 MiB`（`20.49×` 削減）** まで圧縮しています。推論速度は Apple M5 CPU（4 スレッド）で **`RTF 0.1133`**、RTX 4090 GPU で **`RTF 0.0102`** です。

## 対象範囲と非対象

設計上の優先順位を明確にするため、対象ユースケースを以下に限定しています。

- **対象（Supported）**：日本語単言語、話者単位のファインチューニング、44.1 kHz 波形生成、完全オフライン推論（エッジ・クライアント・ゲーム組み込み）、高並列 GPU/CPU サービング。
- **非対象（Out of Scope）**：数秒の参照音声によるゼロショット音声クローン、多言語・混在テキストの読み上げ、トークン単位のストリーミング合成（TTFB）。これらの要件には GPT-SoVITS 等の別方式が適しています。

## v1.0 リリース構成

| 構成 | 配置サイズ | 想定用途 |
| :--- | :--- | :--- |
| **フルモデル（`full`）** | FP32 `258.87 MiB` / **`tiered ONNX` `73.02 MiB`** / `fp16 ONNX` `84.19 MiB` | 品質優先、単一話者配布、クライアント/ゲーム組み込み |
| **差分カートリッジ（`lora`）** | 共通ベース `298.73 MiB` + 話者差分 **`13.60 MiB` FP16** | 多話者配布（26 話者合計 **`652.3 MiB`**） |

## アーキテクチャ

```mermaid
flowchart LR
  A["日本語テキスト + OpenJTalk"] --> B["KotoContextNet (5.27M / 0.7% CPU)"]
  B --> C["VITS2 Flow + Duration Predictor (INT8)"]
  C --> D["Tiered HiFi-GAN /dec/ (低SR: INT8 / 高SR: FP16)"]
  D --> E["44.1 kHz 波形出力"]
```

- **`KotoContextNet`**：6,000 字の現代日本語語彙（青空文庫・新字新仮名および日本語 Wikipedia）、文字・音素ゲート融合、ConvNeXtV2 × 2、BiGRU × 3、RoPE/SwiGLU Attention × 1 で構成。DeBERTa の 192 次元特徴および凍結音響事前分布（`m_p`, `logs_p`）を蒸留対象としています。
- **周波数帯域別混合精度量子化（`tiered`）**：高周波歪みに影響しやすい `/dec/` 終段（`ups.3/4`, `resblocks.9..14`, `conv_post`）のみ FP16 で保持し、それ以外の層を INT8 化します。
- **2-Pass WavLM 損失および段階的デコーダ凍結**：学習ステップ内の重複した WavLM 順伝播を 5 回から 2 回へ統合（数学的に同一勾配）。さらに `400→844` ステップで `/dec/` の学習率を `0.0` まで線形減衰させ、以降はパラメータを完全に凍結します。

<a id="audio-demos"></a>

## 試聴サンプル

公開コーパス [JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus)（`CC BY-SA 4.0`）話者 **`M1`**（同一 156 発話学習）による比較サンプルです。全ファイルを **`−20.0 LUFS`**（線形ゲインのみ）に正規化しています。

> テキスト：`曖昧な記憶を辿りながら、薄暗く静謐な図書館の書棚で一冊の古い随筆集を見つけた。`

| モデル | 配置サイズ | 音声サンプル |
| :--- | :---: | :--- |
| **`kotolite_full_onnx_tiered`** | **`73.02 MiB`** | <audio controls preload="none" src="docs/assets/m1_kanji_kotolite_onnx_tiered.wav"><a href="docs/assets/m1_kanji_kotolite_onnx_tiered.wav">再生 / ダウンロード</a></audio> |
| `kotolite_full_onnx_fp16` | `84.19 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_kotolite_onnx_fp16.wav"><a href="docs/assets/m1_kanji_kotolite_onnx_fp16.wav">再生 / ダウンロード</a></audio> |
| `kotolite_full` (FP32) | `258.87 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_kotolite_full.wav"><a href="docs/assets/m1_kanji_kotolite_full.wav">再生 / ダウンロード</a></audio> |
| `kotolite_lora` | `298.7 + 13.6 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_kotolite_lora.wav"><a href="docs/assets/m1_kanji_kotolite_lora.wav">再生 / ダウンロード</a></audio> |
| `sbv2_deberta_156` | `1,496.52 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_sbv2_deberta_156.wav"><a href="docs/assets/m1_kanji_sbv2_deberta_156.wav">再生 / ダウンロード</a></audio> |
| `gpt_sovits_156` (32 kHz) | `409.25 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_gpt_sovits_156.wav"><a href="docs/assets/m1_kanji_gpt_sovits_156.wav">再生 / ダウンロード</a></audio> |

*注：GitHub Web 上の Markdown ではセキュリティ制限により `<audio>` タグが非表示になる場合があります。再生できない場合は各リンクから直接ダウンロードしてください。*

<a id="benchmarks"></a>

## ベンチマーク概要（JVNV `F1 / M1`, 156 発話, `−20.0 LUFS`）

全 12 構成、`NISQA` サブ指標、帯域別スペクトル、および評価条件の脚注は **[`docs/benchmarks.md`](docs/benchmarks.md)** を参照してください。

| モデル（`F1` / `M1`） | 配置サイズ (`MiB`) | 前処理 (`s`) | 学習 (`s`) | GPU `RTF` | `x86_64` 4T `RTF` | `CER` ↓ | `SIM` ↑ | `NISQA MOS` ↑ | 静音フロア (`dBFS`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 実音声参照（held-out 30 発話） | — | — | — | — | — | — | — | `3.641 / 4.513` | — |
| **`kotolite_full_onnx_tiered`** | **73.02** | **6.84 / 6.09** | (同一重み) | — | 0.396 / 0.378 | 0.0088 / **0.0057** | 0.8218 / **0.8448** | 3.765 / **4.563** | -58.61 / -60.04 |
| **`kotolite_full_onnx_fp16`** | 84.19 | **6.84 / 6.09** | (同一重み) | — | **0.319 / 0.321** | 0.0069 / 0.0079 | 0.8204 / 0.8378 | 3.686 / 4.562 | -59.58 / -61.00 |
| **`kotolite_full` (FP32)** | 258.87 | **6.84 / 6.09** | 801.6 / 873.0¹ | **0.0104 / 0.0102** | 0.455 / 0.456 | **0.0057** / 0.0123 | 0.8161 / 0.8396 | 3.684 / 4.559 | -58.92 / -60.76 |
| **`kotolite_lora`** | 298.7 + 13.6 | **6.84 / 6.09** | 836.3 / 776.1 | 0.0139 / 0.0149 | 0.561 / 0.592 | 0.0118 / **0.0057** | 0.7826 / 0.8068 | 3.368 / 4.396 | -59.27 / **-61.43** |
| `sbv2_deberta_156` | 1,496.52 | 13.67 / 12.82 | 758.5 / 710.5 | 0.0143 / 0.0152 | 0.727 / 0.782 | 0.0099 / 0.0068 | **0.8231** / 0.8228 | 3.527 / 4.534 | **-60.15** / -57.21 |
| `gpt_sovits_156` (32 kHz)² | 409.25 | 61.78 / 61.29 | **105.5 / 109.9** | 0.1950 / 0.1918 | 1.278 / 1.305 | **0.0057** / 0.0104 | 0.7367 / 0.7953 | **3.940** / 4.223 | -55.60 / -57.82 |

¹ `kotolite_full/M1` の序盤 200 ステップは並行 CPU 評価による干渉あり。`sbv2_deberta_156/F1` の学習時 GPU 統計は未取得（詳細は [`docs/benchmarks.md`](docs/benchmarks.md#9-footnotes)）。  
² `gpt_sovits_156` は公式 v2 の標準設定（`s2` 96 ステップ + `s1` 150 ステップ、出力 `32 kHz`、eager 推論）で計測。`x86_64` 計測機は `AMD EPYC 7K62`（Zen 2, VNNI 非対応）。

### CPU アーキテクチャ別の量子化形式選定（同一 `F1` ONNX / ORT `1.32.0`）

| 環境 | `tiered` (`73.02 MiB`) | `fp16` (`84.19 MiB`) | 推奨 |
| :--- | :---: | :---: | :--- |
| **`Apple M5` (`arm64`, 4T)** | **`0.1133`** (`888.6 ms`) | `0.1901` (`1,617.5 ms`) | **`tiered`（1.68× 高速）** |
| **`Apple M5` (`arm64`, 1T)** | **`0.2886`** (`2,446.3 ms`) | `0.5767` (`4,908.1 ms`) | **`tiered`（2.00× 高速）** |
| **`AMD EPYC 7K62` (`x86_64`, 4T)** | `0.3964` (`3,304.0 ms`) | **`0.3192`** (`2,673.5 ms`) | **`fp16`（1.24× 高速）** |

<a id="quick-start"></a>

## クイックスタート

必要な最小セットは **本リポジトリの clone と公開重みのダウンロードのみ** です（`Style-Bert-VITS2` リポジトリの個別 clone は不要）。

```bash
# 1. Hugging Face から公開ベースモデル (G_0_lite.safetensors / char_vocab.json) を取得
hf download Untitled-Story/KotoLite G_0_lite.safetensors char_vocab.json --local-dir ./runs/g0_lite

# 2. 学習時のみ必要な上流の判別器・WavLM 重みを公式リポジトリから取得（推論・ONNX 変換には不要）
hf download litagin/Style-Bert-VITS2-2.0-base-JP-Extra D_0.safetensors WD_0.safetensors --local-dir ./runs/sbv2_disc
hf download microsoft/wavlm-base-plus pytorch_model.bin config.json --local-dir ./slm/wavlm-base-plus

# 3. 単一話者ファインチューニング（推奨 kotolite_full 設定）
# config.json テンプレート: kotolite/vendor/sbv2/configs/config_jp_extra.json
# train.list 形式: wav_path|spk|JP|text|phones|tones|word2ph（各音声の <wav>.npy は scripts/extract_style_vectors.py で生成可能）
python scripts/train_kotolite.py \
  --config /path/to/dataset/config.json \
  --g0-lite ./runs/g0_lite/G_0_lite.safetensors \
  --char-vocab ./runs/g0_lite/char_vocab.json \
  --d0 ./runs/sbv2_disc/D_0.safetensors \
  --wd0 ./runs/sbv2_disc/WD_0.safetensors \
  --max-steps 1000 --schedule-steps 1200 --batch-size 16 \
  --dec-decay-start 400 --dec-decay-end 844 \
  --dec-min-factor 0.0 --dec-freeze-at-zero \
  --save-every 1000 \
  --out-dir ./runs/my_voice

# （代替）多話者配布向け LoRA 差分カートリッジ（kotolite_lora, 13.6 MiB FP16）
python scripts/train_lora.py \
  --config /path/to/dataset/config.json \
  --g0-lite ./runs/g0_lite/G_0_lite.safetensors \
  --char-vocab ./runs/g0_lite/char_vocab.json \
  --d0 ./runs/sbv2_disc/D_0.safetensors \
  --wd0 ./runs/sbv2_disc/WD_0.safetensors \
  --out ./runs/my_voice/my_voice_lora.safetensors

# LoRA カートリッジでの推論
python scripts/train_lora.py --infer-only \
  --config /path/to/dataset/config.json \
  --g0-lite ./runs/g0_lite/G_0_lite.safetensors \
  --char-vocab ./runs/g0_lite/char_vocab.json \
  --cartridge ./runs/my_voice/my_voice_lora.safetensors \
  --text "こんにちは、KotoLiteです。" \
  --out-wav ./runs/my_voice/sample.wav

# 4. 単一ファイル ONNX エクスポート（ARM/モバイル: tiered、VNNI 非対応 x86: fp16）
python scripts/export_mobile_onnx.py \
  --model ./runs/my_voice/kotolite_ft_e*_s1000.safetensors \
  --config /path/to/dataset/config.json \
  --char-vocab ./runs/g0_lite/char_vocab.json \
  --dec-precision tiered \
  --out ./runs/my_voice/kotolite_tiered.onnx

# 5. CPU 推論レイテンシ計測（DeBERTa・PyTorch 重み・外部 SBV2 すべて不要）
python scripts/benchmark_onnx.py \
  --onnx ./runs/my_voice/kotolite_tiered.onnx \
  --style-vectors /path/to/style_vectors.npy \
  --char-vocab ./runs/g0_lite/char_vocab.json

# 6. 最小構成 Gradio WebUI 起動（依存関係は webui/requirements.txt に分離・torch 不要）
pip install -r webui/requirements.txt
python webui/app.py \
  --models-dir ./runs/my_voice \
  --char-vocab ./runs/g0_lite/char_vocab.json
```

WebUI の詳細は [`webui/README.md`](webui/README.md) を参照してください。

### スクリプト一覧

| スクリプト | 用途 |
| :--- | :--- |
| `scripts/train_kotolite.py` | ベースモデルからの単一/多話者フル微調（`kotolite_full`） |
| `scripts/train_lora.py` | 差分カートリッジの学習とホットスワップ推論（`kotolite_lora`） |
| `scripts/export_mobile_onnx.py` | 帯域別階層量子化（`tiered` / `fp16`）単一ファイル ONNX 出力 |
| `scripts/benchmark_onnx.py` | CPU ONNX 推論レイテンシ / `RTF` 計測 |
| `scripts/extract_style_vectors.py` | WeSpeaker 256 次元スタイルベクトル（`<wav>.npy`）抽出 |
| `scripts/distill_g0_lite.py` | 公開ベースモデル `G_0_lite` の再蒸留（研究再現向け・任意） |
| `scripts/run_jobs.py` | CPU アフィニティ付き直列/並列ジョブランナー |

*上流リポジトリを明示的に指定したい場合は全スクリプト共通の任意引数 `--sbv2-dir` を使用できます。*

## ライセンスと謝辞

- **ソースコード**：**AGPL-3.0**（[Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) および [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2) のライセンスを継承）
- **公開ベースモデル（`G_0_lite.safetensors`）**：青空文庫（新字新仮名, `CC-BY-4.0`）および日本語 Wikipedia（`CC-BY-SA-3.0`）のみを使用して蒸留
- **ベンチマークコーパス**：[JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus)（`CC BY-SA 4.0`）
- **評価用重みに関する注記**：評価に用いた `NISQA` ONNX 重みは `CC BY-NC-SA 4.0` のため評価専用とし、本リポジトリには同梱・再配布しません。
- **ブラインド聴き比べ協力（謝辞）**：[主観比較テスト](docs/benchmarks.md#8-informal-blinded-listening-checks-200-lufs)（`n = 6`）にご協力いただいた `Hayakawa_Len`、`Sundx`、`xiaocaoooo`、`南岭故江`、`菜鸡什么都不会` の皆さまに感謝いたします。
