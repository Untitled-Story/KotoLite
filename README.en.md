<div align="center">
  <img src="docs/logo.svg" alt="KotoLite" width="460" />
  <h1>KotoLite</h1>
  <p><strong>73 MiB single-file, BERT-free, 44.1 kHz Japanese TTS engine</strong></p>

  <p>
    <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/License-AGPL--3.0-blue.svg" /></a>
    <a href="docs/benchmarks.md"><img alt="ONNX: 73.02 MiB" src="https://img.shields.io/badge/ONNX-73.02%20MiB-success.svg" /></a>
    <a href="#benchmarks"><img alt="Audio: 44.1 kHz" src="https://img.shields.io/badge/Audio-44.1%20kHz-orange.svg" /></a>
    <a href="https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus"><img alt="JVNV: CC BY-SA 4.0" src="https://img.shields.io/badge/JVNV-CC%20BY--SA%204.0-lightgrey.svg" /></a>
  </p>

  <p><a href="docs/benchmarks.md">Benchmarks</a> · <a href="#audio-demos">Audio Samples</a> · <a href="#quick-start">Quick Start</a></p>
</div>

[日本語](README.md) | **English** | [中文](README.zh-CN.md)

---

KotoLite is a lightweight Japanese TTS engine derived from [`Style-Bert-VITS2 (JP-Extra)`](https://github.com/litagin02/Style-Bert-VITS2) for offline and resource-constrained deployment. It replaces the `1,257 MiB` `DeBERTa-v2-large` runtime dependency with a `5.27M`-parameter `KotoContextNet` and applies frequency-aware tiered mixed-precision ONNX quantization (`tiered`).

Evaluated on the same 156-clip open-source JVNV split, KotoLite matches or exceeds upstream `Style-Bert-VITS2` (`1,496.52 MiB`) on `NISQA MOS`, speaker similarity (`SIM`), and silence floor while reducing deployment size **`20.49×`** to **`73.02 MiB`**. Measured latency is **`RTF 0.1133`** on 4-thread Apple M5 CPU and **`RTF 0.0102`** on an RTX 4090 GPU.

## Scope & Non-Goals

To keep runtime footprint and audio quality tightly focused, the project scope is intentionally narrow:

- **Supported:** Monolingual Japanese, per-speaker fine-tuning, 44.1 kHz waveform synthesis, fully offline inference (edge, desktop, and in-game runtimes), and low-cost high-concurrency serving.
- **Out of Scope:** 5-second zero-shot voice cloning, multilingual or code-switched reading, and token-level streaming synthesis (TTFB). For those requirements, use architectures such as GPT-SoVITS.

## v1.0 Configurations

| Configuration | Footprint | Primary Use Case |
| :--- | :--- | :--- |
| **Full Model (`full`)** | FP32 `258.87 MiB` / **`tiered ONNX` `73.02 MiB`** / `fp16 ONNX` `84.19 MiB` | Maximum fidelity, single-speaker distribution, client/in-game runtime |
| **Delta Cartridge (`lora`)** | Shared base `298.73 MiB` + **`13.60 MiB` FP16** per speaker | Multi-speaker bundles (26 speakers = **`652.3 MiB`**) |

## Architecture

```mermaid
flowchart LR
  A["Japanese Text + OpenJTalk"] --> B["KotoContextNet (5.27M / 0.7% CPU)"]
  B --> C["VITS2 Flow + Duration Predictor (INT8)"]
  C --> D["Tiered HiFi-GAN /dec/ (Low-SR: INT8 / High-SR: FP16)"]
  D --> E["44.1 kHz Waveform"]
```

- **`KotoContextNet`:** Uses a locked 6,000-character modern Japanese vocabulary (Aozora Bunko `新字新仮名` and Japanese Wikipedia), gated character+phoneme fusion, 2× ConvNeXtV2, 3× BiGRU, and 1× RoPE/SwiGLU Attention. Distilled jointly against 192-dim DeBERTa projections and frozen acoustic priors (`m_p`, `logs_p`).
- **Frequency-aware tiered quantization (`tiered`):** Preserves only the high-sample-rate `/dec/` tail (`ups.3/4`, `resblocks.9..14`, `conv_post`) in FP16 to avoid high-F0 artifacts while quantizing remaining layers to INT8.
- **2-Pass WavLM Loss & Clamped Decoder Freeze:** Consolidates 5 redundant WavLM forward passes per step into 2 mathematically equivalent passes, and linearly decays `/dec/` LR to `0.0` (`400→844` steps) followed by parameter freezing.

<a id="audio-demos"></a>

## Audio Samples

Comparison samples from speaker **`M1`** trained on the same 156 clips from [JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus) (`CC BY-SA 4.0`), normalized using linear gain only to **`−20.0 LUFS`**.

> Text: `曖昧な記憶を辿りながら、薄暗く静謐な図書館の書棚で一冊の古い随筆集を見つけた。`

| Model | Deploy Size | Sample |
| :--- | :---: | :--- |
| **`kotolite_full_onnx_tiered`** | **`73.02 MiB`** | <audio controls preload="none" src="docs/assets/m1_kanji_kotolite_onnx_tiered.wav"><a href="docs/assets/m1_kanji_kotolite_onnx_tiered.wav">Play / Download</a></audio> |
| `kotolite_full_onnx_fp16` | `84.19 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_kotolite_onnx_fp16.wav"><a href="docs/assets/m1_kanji_kotolite_onnx_fp16.wav">Play / Download</a></audio> |
| `kotolite_full` (FP32) | `258.87 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_kotolite_full.wav"><a href="docs/assets/m1_kanji_kotolite_full.wav">Play / Download</a></audio> |
| `kotolite_lora` | `298.7 + 13.6 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_kotolite_lora.wav"><a href="docs/assets/m1_kanji_kotolite_lora.wav">Play / Download</a></audio> |
| `sbv2_deberta_156` | `1,496.52 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_sbv2_deberta_156.wav"><a href="docs/assets/m1_kanji_sbv2_deberta_156.wav">Play / Download</a></audio> |
| `gpt_sovits_156` (32 kHz) | `409.25 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_gpt_sovits_156.wav"><a href="docs/assets/m1_kanji_gpt_sovits_156.wav">Play / Download</a></audio> |

*Note: GitHub's Markdown renderer strips `<audio>` tags; use the fallback download links when viewing on GitHub web, or render via local HTML / Hugging Face / GitHub Pages.*

<a id="benchmarks"></a>

## Benchmark Summary (JVNV `F1 / M1`, 156 Clips, `−20.0 LUFS`)

Complete 12-configuration tables, `NISQA` sub-dimensions, spectral band ratios, and footnotes are documented in **[`docs/benchmarks.md`](docs/benchmarks.md)**.

| Model (`F1 / M1`) | Deploy (`MiB`) | Prep (`s`) | Train (`s`) | GPU `RTF` | `x86_64` 4T `RTF` | `CER` ↓ | `SIM` ↑ | `NISQA MOS` ↑ | Silence (`dBFS`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Real reference (30 held-out) | — | — | — | — | — | — | — | `3.641 / 4.513` | — |
| **`kotolite_full_onnx_tiered`** | **73.02** | **6.84 / 6.09** | (same ckpt) | — | 0.396 / 0.378 | 0.0088 / **0.0057** | 0.8218 / **0.8448** | 3.765 / **4.563** | -58.61 / -60.04 |
| **`kotolite_full_onnx_fp16`** | 84.19 | **6.84 / 6.09** | (same ckpt) | — | **0.319 / 0.321** | 0.0069 / 0.0079 | 0.8204 / 0.8378 | 3.686 / 4.562 | -59.58 / -61.00 |
| **`kotolite_full` (FP32)** | 258.87 | **6.84 / 6.09** | 801.6 / 873.0¹ | **0.0104 / 0.0102** | 0.455 / 0.456 | **0.0057** / 0.0123 | 0.8161 / 0.8396 | 3.684 / 4.559 | -58.92 / -60.76 |
| **`kotolite_lora`** | 298.7 + 13.6 | **6.84 / 6.09** | 836.3 / 776.1 | 0.0139 / 0.0149 | 0.561 / 0.592 | 0.0118 / **0.0057** | 0.7826 / 0.8068 | 3.368 / 4.396 | -59.27 / **-61.43** |
| `sbv2_deberta_156` | 1,496.52 | 13.67 / 12.82 | 758.5 / 710.5 | 0.0143 / 0.0152 | 0.727 / 0.782 | 0.0099 / 0.0068 | **0.8231** / 0.8228 | 3.527 / 4.534 | **-60.15** / -57.21 |
| `gpt_sovits_156` (32 kHz)² | 409.25 | 61.78 / 61.29 | **105.5 / 109.9** | 0.1950 / 0.1918 | 1.278 / 1.305 | **0.0057** / 0.0104 | 0.7367 / 0.7953 | **3.940** / 4.223 | -55.60 / -57.82 |

¹ First 200 steps of `kotolite_full/M1` experienced concurrent CPU eval contention; `sbv2_deberta_156/F1` training GPU telemetry was not captured (see [`docs/benchmarks.md`](docs/benchmarks.md#9-footnotes)).  
² `gpt_sovits_156` used official v2 defaults (`s2` 96 steps + `s1` 150 steps, `32 kHz`, eager `infer_panel`). `x86_64` host: `AMD EPYC 7K62` (Zen 2, no AVX-512 VNNI).

### Quantization Selection by CPU Architecture (Identical `F1` ONNX / ORT `1.32.0`)

| Host | `tiered` (`73.02 MiB`) | `fp16` (`84.19 MiB`) | Recommended |
| :--- | :---: | :---: | :--- |
| **`Apple M5` (`arm64`, 4T)** | **`0.1133`** (`888.6 ms`) | `0.1901` (`1,617.5 ms`) | **`tiered` (1.68× faster)** |
| **`Apple M5` (`arm64`, 1T)** | **`0.2886`** (`2,446.3 ms`) | `0.5767` (`4,908.1 ms`) | **`tiered` (2.00× faster)** |
| **`AMD EPYC 7K62` (`x86_64`, 4T)** | `0.3964` (`3,304.0 ms`) | **`0.3192`** (`2,673.5 ms`) | **`fp16` (1.24× faster)** |

<a id="quick-start"></a>

## Quick Start

All scripts bundle a minimal upstream subset (`kotolite/vendor/sbv2/`), so **cloning KotoLite and downloading the model weights is sufficient** — no separate `Style-Bert-VITS2` checkout is required.

```bash
# 1. Download the pretrained BERT-free base model from Hugging Face
hf download Untitled-Story/KotoLite G_0_lite.safetensors char_vocab.json --local-dir ./runs/g0_lite

# 2. Download upstream training-only discriminators & WavLM (not needed for inference or ONNX export)
hf download litagin/Style-Bert-VITS2-2.0-base-JP-Extra D_0.safetensors WD_0.safetensors --local-dir ./runs/sbv2_disc
hf download microsoft/wavlm-base-plus pytorch_model.bin config.json --local-dir ./slm/wavlm-base-plus

# 3. Single-speaker fine-tuning (recommended kotolite_full configuration)
# config.json template: kotolite/vendor/sbv2/configs/config_jp_extra.json
# train.list format: wav_path|spk|JP|text|phones|tones|word2ph (extract <wav>.npy with scripts/extract_style_vectors.py)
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

# (Alternative) Multi-speaker LoRA delta cartridge (kotolite_lora, 13.6 MiB FP16)
python scripts/train_lora.py \
  --config /path/to/dataset/config.json \
  --g0-lite ./runs/g0_lite/G_0_lite.safetensors \
  --char-vocab ./runs/g0_lite/char_vocab.json \
  --d0 ./runs/sbv2_disc/D_0.safetensors \
  --wd0 ./runs/sbv2_disc/WD_0.safetensors \
  --out ./runs/my_voice/my_voice_lora.safetensors

# Hot-swap inference with a trained LoRA cartridge
python scripts/train_lora.py --infer-only \
  --config /path/to/dataset/config.json \
  --g0-lite ./runs/g0_lite/G_0_lite.safetensors \
  --char-vocab ./runs/g0_lite/char_vocab.json \
  --cartridge ./runs/my_voice/my_voice_lora.safetensors \
  --text "こんにちは、KotoLiteです。" \
  --out-wav ./runs/my_voice/sample.wav

# 4. Export single-file ONNX (tiered for ARM/mobile, fp16 for non-VNNI x86)
python scripts/export_mobile_onnx.py \
  --model ./runs/my_voice/kotolite_ft_e*_s1000.safetensors \
  --config /path/to/dataset/config.json \
  --char-vocab ./runs/g0_lite/char_vocab.json \
  --dec-precision tiered \
  --out ./runs/my_voice/kotolite_tiered.onnx

# 5. Run CPU latency benchmark (no DeBERTa, PyTorch weights, or external SBV2 repo needed)
python scripts/benchmark_onnx.py \
  --onnx ./runs/my_voice/kotolite_tiered.onnx \
  --style-vectors /path/to/style_vectors.npy \
  --char-vocab ./runs/g0_lite/char_vocab.json

# 6. Launch the minimal Gradio inference WebUI (isolated deps; zero torch)
pip install -r webui/requirements.txt
python webui/app.py \
  --models-dir ./runs/my_voice \
  --char-vocab ./runs/g0_lite/char_vocab.json
```

See [`webui/README.md`](webui/README.md) for WebUI options.

### Scripts Overview

| Script | Purpose |
| :--- | :--- |
| `scripts/train_kotolite.py` | End-to-end fine-tuning from `G_0_lite` (`kotolite_full`) |
| `scripts/train_lora.py` | LoRA cartridge training & hot-swap inference (`kotolite_lora`) |
| `scripts/export_mobile_onnx.py` | Single-file `tiered` / `fp16` ONNX export |
| `scripts/benchmark_onnx.py` | Standalone CPU ONNX latency & `RTF` benchmark |
| `scripts/extract_style_vectors.py` | WeSpeaker 256-dim style vector (`<wav>.npy`) extractor |
| `scripts/distill_g0_lite.py` | Re-distill `G_0_lite` from scratch (optional reproduction) |
| `scripts/run_jobs.py` | Serial/parallel job runner with CPU affinity pinning |

*All scripts still accept an optional `--sbv2-dir` flag to override the bundled subset.*

## License & Acknowledgements

- **Source code:** **AGPL-3.0**, preserving upstream licenses of [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) and [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2).
- **Public base model (`G_0_lite.safetensors`):** Distilled exclusively on Aozora Bunko (`新字新仮名`, `CC-BY-4.0`) and Japanese Wikipedia (`CC-BY-SA-3.0`).
- **Benchmark corpus:** [JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus) (`CC BY-SA 4.0`).
- **Evaluation weights note:** `NISQA` ONNX weights used during evaluation are licensed under `CC BY-NC-SA 4.0` and are not bundled or redistributed with this repository.
- **Blind listening volunteers:** Thank you to `Hayakawa_Len`, `Sundx`, `xiaocaoooo`, `南岭故江`, and `菜鸡什么都不会` (along with the author) for participating in the [blinded listening check](docs/benchmarks.md#8-informal-blinded-listening-checks-200-lufs) (`n = 6`).
