<div align="center">
  <img src="docs/logo.svg" alt="KotoLite" width="460" />
  <h1>KotoLite</h1>
  <p><strong>73 MiB 单文件、无 BERT、44.1 kHz 日语语音合成引擎</strong></p>

  <p>
    <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/License-AGPL--3.0-blue.svg" /></a>
    <a href="docs/benchmarks.md"><img alt="ONNX: 73.02 MiB" src="https://img.shields.io/badge/ONNX-73.02%20MiB-success.svg" /></a>
    <a href="#benchmarks"><img alt="Audio: 44.1 kHz" src="https://img.shields.io/badge/Audio-44.1%20kHz-orange.svg" /></a>
    <a href="https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus"><img alt="JVNV: CC BY-SA 4.0" src="https://img.shields.io/badge/JVNV-CC%20BY--SA%204.0-lightgrey.svg" /></a>
  </p>

  <p><a href="docs/benchmarks.md">基准测试</a> · <a href="#audio-demos">试听样本</a> · <a href="#quick-start">快速开始</a></p>
</div>

[日本語](README.md) | [English](README.en.md) | **中文**

---

KotoLite 基于 [`Style-Bert-VITS2 (JP-Extra)`](https://github.com/litagin02/Style-Bert-VITS2) 构建，面向离线与资源受限部署场景：使用 `5.27M` 参数的 `KotoContextNet` 替代推理期依赖的 `DeBERTa-v2-large`（`1,257 MiB`），并结合频带感知分层混合精度 ONNX 量化（`tiered`）。

在相同的开源 JVNV 156 条数据集基准下，KotoLite 的 `NISQA MOS`、说话人相似度（`SIM`）与静音底噪达到或优于原版 `Style-Bert-VITS2`（`1,496.52 MiB`），同时将部署体积压缩至 **`73.02 MiB`（缩小 `20.49×`）**。实测推理速度为 Apple M5 CPU（4 线程）**`RTF 0.1133`**，RTX 4090 GPU **`RTF 0.0102`**。

## 适用范围与非目标

为保持运行开销与音质表现的高度聚焦，项目边界明确如下：

- **支持范围（Supported）**：日语单语、单角色/多角色微调、44.1 kHz 波形生成、完全离线推理（端侧、桌面端与游戏内嵌）以及低成本高并发服务化部署。
- **非目标（Out of Scope）**：5 秒零样本音色克隆、多语种或混读合成、token 级流式输出（TTFB）。如有上述需求，建议选用 GPT-SoVITS 等架构。

## v1.0 发布配置

| 配置 | 部署体积 | 适用场景 |
| :--- | :--- | :--- |
| **完整模型（`full`）** | FP32 `258.87 MiB` / **`tiered ONNX` `73.02 MiB`** / `fp16 ONNX` `84.19 MiB` | 音质优先、单角色分发、客户端/游戏内嵌 |
| **差分卡带（`lora`）** | 共享底座 `298.73 MiB` + 单角色增量 **`13.60 MiB` FP16** | 多角色分发（26 角色合计 **`652.3 MiB`**） |

## 架构概述

```mermaid
flowchart LR
  A["日语文本 + OpenJTalk"] --> B["KotoContextNet (5.27M / 0.7% CPU)"]
  B --> C["VITS2 Flow + Duration Predictor (INT8)"]
  C --> D["Tiered HiFi-GAN /dec/ (低SR: INT8 / 高SR: FP16)"]
  D --> E["44.1 kHz 波形输出"]
```

- **`KotoContextNet`**：采用锁定的 6,000 字现代日语词表（青空文庫 `新字新仮名` 与日文 Wikipedia），结合字符+音素门控融合、ConvNeXtV2 × 2、BiGRU × 3 与 RoPE/SwiGLU Attention × 1；同时蒸馏 192 维 DeBERTa 投影与冻结声学先验（`m_p`, `logs_p`）。
- **频带感知分层量化（`tiered`）**：仅将高频敏感的 `/dec/` 末段（`ups.3/4`, `resblocks.9..14`, `conv_post`）保持为 FP16 以避免高频失真，其余层量化为 INT8。
- **2-Pass WavLM 损失与阶段性解码器冻结**：将单步内 5 次冗余 WavLM 前向合并为 2 次数学等价前向；在 `400→844` 步将 `/dec/` 学习率线性衰减至 `0.0`，随后完全冻结对应参数。

<a id="audio-demos"></a>

## 试听样本

基于开源语料 [JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus)（`CC BY-SA 4.0`）同一 156 条训练集微调的 **`M1`**（男声）对比样本，全部仅通过线性增益归一化至 **`−20.0 LUFS`**。

> 文本：`曖昧な記憶を辿りながら、薄暗く静謐な図書館の書棚で一冊の古い随筆集を見つけた。`

| 模型 | 部署体积 | 试听 |
| :--- | :---: | :--- |
| **`kotolite_full_onnx_tiered`** | **`73.02 MiB`** | <audio controls preload="none" src="docs/assets/m1_kanji_kotolite_onnx_tiered.wav"><a href="docs/assets/m1_kanji_kotolite_onnx_tiered.wav">播放 / 下载</a></audio> |
| `kotolite_full_onnx_fp16` | `84.19 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_kotolite_onnx_fp16.wav"><a href="docs/assets/m1_kanji_kotolite_onnx_fp16.wav">播放 / 下载</a></audio> |
| `kotolite_full` (FP32) | `258.87 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_kotolite_full.wav"><a href="docs/assets/m1_kanji_kotolite_full.wav">播放 / 下载</a></audio> |
| `kotolite_lora` | `298.7 + 13.6 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_kotolite_lora.wav"><a href="docs/assets/m1_kanji_kotolite_lora.wav">播放 / 下载</a></audio> |
| `sbv2_deberta_156` | `1,496.52 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_sbv2_deberta_156.wav"><a href="docs/assets/m1_kanji_sbv2_deberta_156.wav">播放 / 下载</a></audio> |
| `gpt_sovits_156` (32 kHz) | `409.25 MiB` | <audio controls preload="none" src="docs/assets/m1_kanji_gpt_sovits_156.wav"><a href="docs/assets/m1_kanji_gpt_sovits_156.wav">播放 / 下载</a></audio> |

*注：GitHub 网页版 Markdown 会过滤 `<audio>` 标签；在 GitHub 上请使用回退链接下载试听，在 Hugging Face / GitHub Pages / 本地 HTML 中可直接内嵌播放。*

<a id="benchmarks"></a>

## 基准测试摘要（JVNV `F1 / M1`, 156 条, `−20.0 LUFS`）

完整 12 组数据、`NISQA` 分项指标、频带能量比与脚注说明见 **[`docs/benchmarks.md`](docs/benchmarks.md)**。

| 模型（`F1 / M1`） | 部署体积 (`MiB`) | 预处理 (`s`) | 训练 (`s`) | GPU `RTF` | `x86_64` 4T `RTF` | `CER` ↓ | `SIM` ↑ | `NISQA MOS` ↑ | 静音底噪 (`dBFS`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 真实参考（30 条 held-out） | — | — | — | — | — | — | — | `3.641 / 4.513` | — |
| **`kotolite_full_onnx_tiered`** | **73.02** | **6.84 / 6.09** | (同权重) | — | 0.396 / 0.378 | 0.0088 / **0.0057** | 0.8218 / **0.8448** | 3.765 / **4.563** | -58.61 / -60.04 |
| **`kotolite_full_onnx_fp16`** | 84.19 | **6.84 / 6.09** | (同权重) | — | **0.319 / 0.321** | 0.0069 / 0.0079 | 0.8204 / 0.8378 | 3.686 / 4.562 | -59.58 / -61.00 |
| **`kotolite_full` (FP32)** | 258.87 | **6.84 / 6.09** | 801.6 / 873.0¹ | **0.0104 / 0.0102** | 0.455 / 0.456 | **0.0057** / 0.0123 | 0.8161 / 0.8396 | 3.684 / 4.559 | -58.92 / -60.76 |
| **`kotolite_lora`** | 298.7 + 13.6 | **6.84 / 6.09** | 836.3 / 776.1 | 0.0139 / 0.0149 | 0.561 / 0.592 | 0.0118 / **0.0057** | 0.7826 / 0.8068 | 3.368 / 4.396 | -59.27 / **-61.43** |
| `sbv2_deberta_156` | 1,496.52 | 13.67 / 12.82 | 758.5 / 710.5 | 0.0143 / 0.0152 | 0.727 / 0.782 | 0.0099 / 0.0068 | **0.8231** / 0.8228 | 3.527 / 4.534 | **-60.15** / -57.21 |
| `gpt_sovits_156` (32 kHz)² | 409.25 | 61.78 / 61.29 | **105.5 / 109.9** | 0.1950 / 0.1918 | 1.278 / 1.305 | **0.0057** / 0.0104 | 0.7367 / 0.7953 | **3.940** / 4.223 | -55.60 / -57.82 |

¹ `kotolite_full/M1` 前 200 步受并发 CPU 评测干扰；`sbv2_deberta_156/F1` 未采集训练期 GPU 遥测（详见 [`docs/benchmarks.md`](docs/benchmarks.md#9-footnotes)）。  
² `gpt_sovits_156` 使用官方 v2 默认参数（`s2` 96 步 + `s1` 150 步、`32 kHz`、eager 推理）。`x86_64` 测试平台为 `AMD EPYC 7K62`（Zen 2，无 AVX-512 VNNI）。

### CPU 架构对应的量化格式选择（同一 `F1` ONNX / ORT `1.32.0`）

| 平台 | `tiered` (`73.02 MiB`) | `fp16` (`84.19 MiB`) | 推荐 |
| :--- | :---: | :---: | :--- |
| **`Apple M5` (`arm64`, 4T)** | **`0.1133`** (`888.6 ms`) | `0.1901` (`1,617.5 ms`) | **`tiered`（快 1.68×）** |
| **`Apple M5` (`arm64`, 1T)** | **`0.2886`** (`2,446.3 ms`) | `0.5767` (`4,908.1 ms`) | **`tiered`（快 2.00×）** |
| **`AMD EPYC 7K62` (`x86_64`, 4T)** | `0.3964` (`3,304.0 ms`) | **`0.3192`** (`2,673.5 ms`) | **`fp16`（快 1.24×）** |

<a id="quick-start"></a>

## 快速开始

仓库已内置最小上游子集（`kotolite/vendor/sbv2/`），**只需 clone 本仓库并下载权重即可运行**，无需额外 clone `Style-Bert-VITS2`。

```bash
# 1. 从 Hugging Face 下载公开无 BERT 底座 (G_0_lite.safetensors / char_vocab.json)
hf download Untitled-Story/KotoLite G_0_lite.safetensors char_vocab.json --local-dir ./runs/g0_lite

# 2. 从上游官方仓库下载训练期判别器与 WavLM（纯推理 / ONNX 导出不需要）
hf download litagin/Style-Bert-VITS2-2.0-base-JP-Extra D_0.safetensors WD_0.safetensors --local-dir ./runs/sbv2_disc
hf download microsoft/wavlm-base-plus pytorch_model.bin config.json --local-dir ./slm/wavlm-base-plus

# 3. 单说话人全量微调（推荐 kotolite_full 配置）
# config.json 模板：kotolite/vendor/sbv2/configs/config_jp_extra.json
# train.list 格式：wav_path|spk|JP|text|phones|tones|word2ph（<wav>.npy 可用 scripts/extract_style_vectors.py 生成）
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

# （可选）多角色 LoRA 差分卡带训练（kotolite_lora, 13.6 MiB FP16）
python scripts/train_lora.py \
  --config /path/to/dataset/config.json \
  --g0-lite ./runs/g0_lite/G_0_lite.safetensors \
  --char-vocab ./runs/g0_lite/char_vocab.json \
  --d0 ./runs/sbv2_disc/D_0.safetensors \
  --wd0 ./runs/sbv2_disc/WD_0.safetensors \
  --out ./runs/my_voice/my_voice_lora.safetensors

# 使用已训练的 LoRA 卡带进行热切换推理
python scripts/train_lora.py --infer-only \
  --config /path/to/dataset/config.json \
  --g0-lite ./runs/g0_lite/G_0_lite.safetensors \
  --char-vocab ./runs/g0_lite/char_vocab.json \
  --cartridge ./runs/my_voice/my_voice_lora.safetensors \
  --text "こんにちは、KotoLiteです。" \
  --out-wav ./runs/my_voice/sample.wav

# 4. 导出单文件 ONNX（ARM/移动端：tiered；无 VNNI 的 x86：fp16）
python scripts/export_mobile_onnx.py \
  --model ./runs/my_voice/kotolite_ft_e*_s1000.safetensors \
  --config /path/to/dataset/config.json \
  --char-vocab ./runs/g0_lite/char_vocab.json \
  --dec-precision tiered \
  --out ./runs/my_voice/kotolite_tiered.onnx

# 5. CPU 推理延迟基准测试（无需 DeBERTa、PyTorch 权重或外部 SBV2 仓库）
python scripts/benchmark_onnx.py \
  --onnx ./runs/my_voice/kotolite_tiered.onnx \
  --style-vectors /path/to/style_vectors.npy \
  --char-vocab ./runs/g0_lite/char_vocab.json

# 6. 启动极简 Gradio 推理 WebUI（依赖独立在 webui/requirements.txt，无需 torch）
pip install -r webui/requirements.txt
python webui/app.py \
  --models-dir ./runs/my_voice \
  --char-vocab ./runs/g0_lite/char_vocab.json
```

WebUI 参数说明见 [`webui/README.md`](webui/README.md)。

### 脚本说明

| 脚本 | 用途 |
| :--- | :--- |
| `scripts/train_kotolite.py` | 基于 `G_0_lite` 的端到端全量微调（`kotolite_full`） |
| `scripts/train_lora.py` | LoRA 差分卡带训练与热切换推理（`kotolite_lora`） |
| `scripts/export_mobile_onnx.py` | 单文件 `tiered` / `fp16` ONNX 导出 |
| `scripts/benchmark_onnx.py` | 独立 CPU ONNX 延迟与 `RTF` 基准测试 |
| `scripts/extract_style_vectors.py` | WeSpeaker 256 维风格向量（`<wav>.npy`）提取 |
| `scripts/distill_g0_lite.py` | 从零复现 `G_0_lite` 底座蒸馏（可选） |
| `scripts/run_jobs.py` | 支持 CPU 绑核的串行 / 并行任务调度器 |

*所有脚本仍保留可选参数 `--sbv2-dir`，用于按需覆盖内置子集。*

## 许可证与致谢

- **源代码**：**AGPL-3.0**（保留上游 [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) 与 [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2) 协议）
- **公开底座（`G_0_lite.safetensors`）**：仅使用青空文庫（新字新仮名, `CC-BY-4.0`）与日文 Wikipedia（`CC-BY-SA-3.0`）蒸馏
- **基准语料**：[JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus)（`CC BY-SA 4.0`）
- **评测权重说明**：评测所使用的 `NISQA` ONNX 权重遵循 `CC BY-NC-SA 4.0`，仅用于指标评测，不随本仓库分发。
- **盲听测试致谢**：感谢 `Hayakawa_Len`、`Sundx`、`xiaocaoooo`、`南岭故江`、`菜鸡什么都不会` 参与本次[盲听测试](docs/benchmarks.md#8-informal-blinded-listening-checks-200-lufs)（连同作者共 `n = 6`）。
