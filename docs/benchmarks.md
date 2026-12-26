# KotoLite Benchmarks (Open-Source JVNV, `CC BY-SA 4.0`)

Single source of truth for KotoLite v1.0 reproducible benchmarks. All figures below are taken verbatim from the 12-model JVNV run (`all_12_bundle.json`, `real_ref_{F1,M1}.json`) and the controlled cross-ISA ONNX test (`apple_m5_onnx_bench.json`).

---

## 1. Test Protocol & Environment

- **Corpus:** Open-source [JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus) (`CC BY-SA 4.0`), `F1` (female) and `M1` (male).
- **Split:** Exact same **156 bucket-matched training clips** per speaker (`F1: 1283.021s`, `M1: 1275.236s`, length-bucket quota `[0, 0, 12, 32, 32, 32, 32, 16]`), strictly disjoint from **30 held-out clips** per speaker (6 emotions × 5 each).
- **Evaluation sentences:** Same 12 Japanese sentences across all 12 models.
- **Loudness matching:** Linear gain only to **`−20.0 LUFS`** (ITU-R BS.1770-4) before `NISQA`, `UTMOS`, spectral/silence analysis, and blinded ABX.
- **Metrics:**
  - `CER`: kana-normalized Japanese CER (`faster-whisper-large-v3` int8 + `pyopenjtalk` katakana normalization + `jiwer`).
  - `SIM`: cosine similarity to the normalized **30-clip held-out WeSpeaker ResNet34-LM centroid**.
  - `NISQA`: `nisqa.onnx` (`[mos, noi, dis, col, loud]`) + `nisqa_tts.onnx` (`tts`). Evaluation-only weights (`CC BY-NC-SA 4.0`, not redistributed).
  - `UTMOS`: `UTMOS22` (`Blinorot/UTMOS-PyTorch`, 16 kHz). Shown alongside real held-out ceilings due to out-of-domain shift on expressive Japanese.
  - `bands`: energy ratio (dB) of `[2–4 kHz, 4–6 kHz, 6–12 kHz, 12–16 kHz]` relative to `200–4,000 Hz` on active frames; `Silence` = 10th-percentile frame RMS (dBFS).
- **Hardware:**
  - Training, GPU inference, and `x86_64` CPU bench: **RTX 4090 48 GB** + **`AMD EPYC 7K62`** (Zen 2, `family 23, model 49`, 2×48 cores / 192 threads, no AVX-512 VNNI).
  - Cross-ISA `arm64` CPU bench: **Apple M5** (10 cores, 24 GB RAM).
  - Both CPU hosts used **`onnxruntime 1.32.0`** (`CPUExecutionProvider`).
- **Concurrency:** Training ran strictly **serial (`concurrency=1`)** to avoid timing/VRAM/power contention.

---

## 2. Real Speaker Ceiling Reference (30 Held-Out Clips @ `−20.0 LUFS`)

| Speaker | Clips | `UTMOS`¹ | `NISQA MOS` | `noi` | `dis` | `col` | `loud` | `tts` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **F1 (female)** | 30 | 2.067 | **3.641** | 3.921 | 4.252 | 3.722 | 3.049 | 4.890 |
| **M1 (male)** | 30 | 2.446 | **4.513** | 4.349 | 4.606 | 4.413 | 3.953 | 4.646 |

---

## 3. F1 (Female, 156 Clips / `1283.021s`)

### Quality & Footprint

| Model | Deploy Size (`MiB`)² | `CER` ↓ | `SIM` ↑ | `NISQA MOS` ↑ | `noi` / `dis` / `col` / `loud` / `tts` | `UTMOS`¹ ↑ | Silence `dBFS` ↓ | `bands` (`dB`)³ | `HF P95-P50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kotolite_full` | 258.87 | **0.0057** | 0.8161 | 3.684 | `4.083 / 4.350 / 3.755 / 3.043 / 4.753` | 2.368 | -58.92 | `[-14.74, -23.75, -19.35, -31.45]` | 14.57 |
| `kotolite_full_onnx_tiered` | **73.02** | 0.0088 | 0.8218 | 3.765 | `4.098 / 4.374 / 3.829 / 3.141 / 4.768` | 2.335 | -58.61 | `[-15.39, -23.65, -19.91, -32.04]` | 16.18 |
| `kotolite_full_onnx_fp16` | 84.19 | 0.0069 | 0.8204 | 3.686 | `4.048 / 4.303 / 3.867 / 3.018 / 4.717` | 2.348 | -59.58 | `[-15.22, -23.81, -20.00, -32.09]` | 14.90 |
| `kotolite_lora` | 298.73 + **13.60** | 0.0118 | 0.7826 | 3.368 | `3.989 / 4.138 / 3.846 / 2.656 / 4.888` | 2.560 | -59.27 | `[-14.78, -22.95, -18.71, -29.80]` | 14.25 |
| `sbv2_deberta_156` | 1,496.52 | 0.0099 | **0.8231** | 3.527 | `4.046 / 4.311 / 3.793 / 3.025 / 4.745` | 2.348 | **-60.15** | `[-14.33, -23.49, -19.53, -30.71]` | 13.49 |
| `gpt_sovits_156` (32 kHz)⁴ | 409.25 | **0.0057** | 0.7367 | **3.940** | `4.061 / 4.197 / 4.003 / 3.131 / 4.858` | **2.637** | -55.60 | `[-14.26, -21.11, -18.79, -28.18]` | 14.90 |

### Training Cost & Inference Speed

| Model | Preprocess (`s`) | Train Wall (`s`) | Peak VRAM (`MiB`) | GPU Util Avg / Max | GPU Pwr (`W`) | GPU `RTF` / Lat (`ms`) | `x86_64` CPU 4T `RTF` / Lat (`ms`)⁵ | `x86_64` Peak RSS (`MiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kotolite_full` | **6.84** | 801.62 (`1.247 it/s`) | 24,154.0 | 52.9% / 100% | 219.0 | **0.0104** / **80.9** | 0.4554 / 3,788.1 | 2,186.3 |
| `kotolite_full_onnx_tiered` | **6.84** | (same ckpt) | — | — | — | — | 0.3964 / 3,304.0 | **1,315.1** |
| `kotolite_full_onnx_fp16` | **6.84** | (same ckpt) | — | — | — | — | **0.3192** / **2,673.5** | 1,394.5 |
| `kotolite_lora` | **6.84** | 836.34 (`1.196 it/s`) | 21,586.0 | 52.0% / 100% | 219.0 | 0.0139 / 111.2 | 0.5613 / 4,477.2 | 2,398.2 |
| `sbv2_deberta_156` | 13.67 (`deb=6.83`) | 758.50 (`1.318 it/s`) | `null`⁶ | `null`⁶ | `null`⁶ | 0.0143 / 114.2 | 0.7267 / 6,349.3 | 3,404.1 |
| `gpt_sovits_156`⁴ | 61.78 (`15.20+35.83+10.75`) | **105.53** (`69.28+36.25`) | **13,394.0** | 28.7% / 86% | 144.9 | 0.1950 / 1,449.5 | 1.2776 / 9,687.6 | 2,434.8 |

---

## 4. M1 (Male, 156 Clips / `1275.236s`)

### Quality & Footprint

| Model | Deploy Size (`MiB`)² | `CER` ↓ | `SIM` ↑ | `NISQA MOS` ↑ | `noi` / `dis` / `col` / `loud` / `tts` | `UTMOS`¹ ↑ | Silence `dBFS` ↓ | `bands` (`dB`)³ | `HF P95-P50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kotolite_full` | 258.87 | 0.0123 | 0.8396 | 4.559 | `4.428 / 4.605 / 4.325 / 3.783 / 4.773` | 2.881 | -60.76 | `[-15.41, -25.07, -18.20, -31.32]` | 19.06 |
| `kotolite_full_onnx_tiered` | **73.02** | **0.0057** | **0.8448** | **4.563** | `4.429 / 4.582 / 4.332 / 3.773 / 4.738` | 2.990 | -60.04 | `[-15.74, -24.83, -18.20, -31.29]` | 20.99 |
| `kotolite_full_onnx_fp16` | 84.19 | 0.0079 | 0.8378 | 4.562 | `4.406 / 4.597 / 4.321 / 3.744 / 4.695` | 2.711 | -61.00 | `[-15.50, -24.73, -18.18, -31.28]` | 20.08 |
| `kotolite_lora` | 298.73 + **13.60** | **0.0057** | 0.8068 | 4.396 | `4.417 / 4.539 / 4.116 / 3.641 / 4.606` | 2.859 | **-61.43** | `[-16.84, -24.62, -18.15, -31.41]` | 19.01 |
| `sbv2_deberta_156` | 1,496.52 | 0.0068 | 0.8228 | 4.534 | `4.424 / 4.536 / 4.348 / 3.909 / 4.745` | **3.038** | -57.21 | `[-15.76, -24.05, -18.29, -31.52]` | 18.87 |
| `gpt_sovits_156` (32 kHz)⁴ | 409.25 | 0.0104 | 0.7953 | 4.223 | `4.271 / 4.374 / 4.210 / 3.762 / 4.677` | 2.493 | -57.82 | `[-15.34, -26.12, -22.62, -34.30]` | 15.39 |

### Training Cost & Inference Speed

| Model | Preprocess (`s`) | Train Wall (`s`) | Peak VRAM (`MiB`) | GPU Util Avg / Max | GPU Pwr (`W`) | GPU `RTF` / Lat (`ms`) | `x86_64` CPU 4T `RTF` / Lat (`ms`)⁵ | `x86_64` Peak RSS (`MiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kotolite_full` | **6.09** | 872.95⁷ (`1.146 it/s`) | 24,060.0 | 46.6%⁷ / 100% | 208.0 | **0.0102** / **79.1** | 0.4556 / 3,406.8 | 1,999.1 |
| `kotolite_full_onnx_tiered` | **6.09** | (same ckpt) | — | — | — | — | 0.3779 / 3,009.6 | **1,319.5** |
| `kotolite_full_onnx_fp16` | **6.09** | (same ckpt) | — | — | — | — | **0.3211** / **2,546.5** | 1,443.5 |
| `kotolite_lora` | **6.09** | 776.09 (`1.289 it/s`) | 21,792.0 | 55.9% / 100% | 229.0 | 0.0149 / 113.6 | 0.5916 / 4,487.8 | 2,306.4 |
| `sbv2_deberta_156` | 12.82 | 710.51 (`1.407 it/s`) | 24,714.0 | 56.2% / 100% | 235.5 | 0.0152 / 118.6 | 0.7818 / 6,152.6 | 3,413.1 |
| `gpt_sovits_156`⁴ | 61.29 (`15.33+34.87+11.09`) | **109.86** (`72.42+37.44`) | **11,614.0** | 24.7% / 86% | 146.7 | 0.1918 / 1,271.4 | 1.3047 / 9,130.2 | 2,469.7 |

---

## 5. Cross-ISA Quantization Reversal (`tiered` vs `fp16` ONNX)

Bit-for-bit identical `F1` ONNX files (`F1_tiered.onnx`: `76,570,901 B` / `73.02 MiB`; `F1_fp16.onnx`: `88,279,198 B` / `84.19 MiB`), identical tokenized input tensors (`s01_cheer`, `s06_long`, `s07_kanji`), **`onnxruntime 1.32.0`**, `CPUExecutionProvider`. *(Only `F1` pair was tested on Apple M5.)*

| Host / CPU | Threads | `tiered` (`73.02 MiB`) `RTF` / Lat | `fp16` (`84.19 MiB`) `RTF` / Lat | Winner |
| :--- | :---: | :---: | :---: | :--- |
| **`x86_64` — `AMD EPYC 7K62`** (Zen 2, no AVX-512 VNNI) | 4T | 0.3964 / `3,304.0 ms` | **0.3192** / **`2,673.5 ms`** | **`fp16` `1.24×` faster** |
| **`arm64` — `Apple M5`** (10 cores, 24 GB) | 4T | **0.1133** / **`888.6 ms`** | 0.1901 / `1,617.5 ms` | **`tiered` `1.68×` faster** (`1.82×` lower median lat) |
| **`arm64` — `Apple M5`** (10 cores, 24 GB) | 1T | **0.2886** / **`2,446.3 ms`** | 0.5767 / `4,908.1 ms` | **`tiered` `2.00×` faster** |

Apple M5 thread scaling (`1T → 4T`): `tiered` **`2.55×`** (`0.2886 → 0.1133`), `fp16` **`3.03×`** (`0.5767 → 0.1901`).

---

## 6. Multi-Speaker Storage Scaling (`MiB`)

| Speakers `N` | `tiered ONNX` (`73.02 × N`) | `lora` (`298.73 + 13.60 × N`) | `Full FP32` (`258.87 × N`) | `GPT-SoVITS v2` (`180.06 + 229.19 × N`) | `SBV2 + DeBERTa` (`1257.00 + 239.52 × N`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **73.0** | 312.3 | 258.9 | 409.2 | 1,496.5 |
| 2 | **146.0** | 325.9 | 517.7 | 638.4 | 1,736.0 |
| 5 | **365.1** | 366.7 | 1,294.3 | 1,326.0 | 2,454.6 |
| 10 | 730.2 | **434.7** | 2,588.7 | 2,472.0 | 3,652.2 |
| 26 | 1,898.5 | **652.3** | 6,730.6 | 6,139.0 | 7,484.5 |

With the current unpruned `G_0_lite` shared base (`298.73 MiB`), `lora` beats `Full FP32` at **`N ≥ 2`** and beats `tiered ONNX` at **`N ≥ 6`**.

---

## 7. Analysis Notes

- **Why `gpt_sovits_156` scored highest on `F1 NISQA MOS` (`3.940`) yet trailed on `M1` (`4.223`) and `SIM`:** On `F1`, the gain came from `col` (`4.003` vs real `3.722`) and narrow loudness variance (`raw_lufs` std `±0.42 dB` anchored by a calm prompt clip), while distortion `dis` (`4.197` vs KotoLite `4.350`) and silence floor (`-55.60 dBFS`) lagged. On `F1`, even GPT-SoVITS's single highest-SIM sentence (`max=0.7760`) stayed below KotoLite's median (`0.8239–0.8371`). On wider-dynamic `M1`, `dis` (`4.374` vs `4.605`) and `6–16 kHz` energy (`-22.62, -34.30 dB` due to 32 kHz Nyquist) dropped further.
- **`lora` sub-dimension profile:** `noi` (`3.989 / 4.417`) and `F1 tts` (`4.888`, matching real `4.890`) are essentially ceiling-level; the `NISQA MOS` gap concentrates in `loud` (`-0.39` F1 / `-0.31` M1) and `M1 col` (`-0.30`), matching the frozen high-SR decoder tail.
- **Subtle `tiered` vs `FP32` traces:** `tiered` raises `silence_rms_dbfs` slightly (`+0.31` F1 / `+0.72` M1) and `HF P95-P50` (`+1.61` / `+1.93` dB), while `fp16` lowers `silence_rms_dbfs` (`-0.66` / `-0.24` dB). Verify perceptibility via blinded listening.
- **`CER` floor:** All 12 models (including `1.26 GiB` DeBERTa SBV2 and GPT-SoVITS) produced identical errors on `s09_number` (`0.0455`) and `s11_dialogue` (`0.0227`), reflecting fixed ASR/normalization noise rather than BERT-free pronunciation loss.

---

## 8. Informal Blinded Listening Checks (`−20.0 LUFS`)

### 8.1 Randomized 3-Way Check v2 (`n = 6` raters, `36` trials)

Blind comparison over `sbv2_deberta_156` (`1,496.52 MiB`), `kotolite_lora` (`298.73 + 13.60 MiB`), and **`kotolite_onnx_tiered`** (`73.02 MiB`) across `F1` / `M1` × 3 sentences (`s01_cheer`, `s06_long`, `s07_kanji`), matched to **`−20.0 LUFS`**. Labels `A / B / C` were independently shuffled per `(speaker, sentence)` group (fixed seed `20261226`, 5 unique mappings across 6 groups).

**Overall (`36` rank trials, max Borda `72.0`; `30` MOS ratings per model):**

| Model | Deploy Size (MiB) | Borda Score | 1st-Place Count | Mean MOS (1–5) |
| :--- | :---: | :---: | :---: | :---: |
| `sbv2_deberta_156` | 1,496.52 | **39.0 / 72** | **14.0 / 36** | **3.40** |
| **`kotolite_lora`** | 298.73 + 13.60 | 35.5 / 72 | 10.5 / 36 | 3.00 |
| **`kotolite_onnx_tiered`** | **73.02** | 33.5 / 72 | 7.5 / 36 | 3.13 |

**By Speaker (`18` rank trials each, max Borda `36.0`; `15` MOS ratings per model):**

| Speaker | `sbv2_deberta_156` (Borda / 1st / MOS) | **`kotolite_lora`** (Borda / 1st / MOS) | **`kotolite_onnx_tiered`** (Borda / 1st / MOS) |
| :--- | :---: | :---: | :---: |
| **F1 (female)** | 17.0 / 6.0 / 3.00 | **21.0** / **7.0** / **3.13** | 16.0 / 5.0 / **3.13** |
| **M1 (male)** | **22.0** / **8.0** / **3.80** | 14.5 / 3.5 / 2.87 | 17.5 / 2.5 / 3.13 |

- **Scoring rule:** `1st = 2`, `2nd = 1`, `3rd = 0`. A 3-way tie (`A = B = C`) awards `1.0` each (`0` first-place credit); a 2-way tie for 1st (`A = B > C`) awards `1.5` each (`0.5` first-place credit) and `0.0` to 3rd.
- **Caveats & notes:** `n = 6` volunteer raters (mixed Japanese proficiency; informal blinded check, not a formal native-speaker MOS evaluation). One rater submitted rankings only without MOS scores (`30` MOS ratings per model rather than `36`). One rater confirmed an inverted ranking dropdown on Group `06` (`M1` `s07_kanji`), corrected to match that row's MOS scores (`4 / 2 / 1`) and written note. Across all 6 raters, perceptual differences were generally narrow; `kotolite_onnx_tiered` (`20.49×` smaller) trailed `sbv2_deberta_156` by `0.27` overall MOS (`3.13` vs `3.40`) and slightly led on `F1` MOS (`3.13` vs `3.00`), with most of the gap concentrated on `M1` (`3.13` vs `3.80`).
- **Acknowledgments:** Thank you to `Hayakawa_Len`, `Sundx`, `xiaocaoooo`, `南岭故江`, `菜鸡什么都不会`, and the author for participating in the blinded listening check.

### 8.2 Earlier Internal 3-Way Check (`n = 1`, `−20.0 LUFS`)

Earlier internal preference check over `kotolite_full`, `kotolite_lora`, and `sbv2_deberta_156` across the same 3 sentences × 2 speakers (`F1`, `M1`), matched to **`−20.0 LUFS`**.

| Speaker / Sentence | Ranking (best → worst) |
| :--- | :--- |
| `F1` `s01_cheer` | `kotolite_lora` > `kotolite_full` > `sbv2_deberta_156` |
| `F1` `s06_long` | `kotolite_full` > `kotolite_lora` > `sbv2_deberta_156` |
| `F1` `s07_kanji` | `kotolite_lora` > `kotolite_full` > `sbv2_deberta_156` |
| `M1` `s01_cheer` | `kotolite_full` > `kotolite_lora` > `sbv2_deberta_156` |
| `M1` `s06_long` | `kotolite_full` > `kotolite_lora` / `sbv2_deberta_156` (tie) |
| `M1` `s07_kanji` | `kotolite_full` > `sbv2_deberta_156` > `kotolite_lora` |

- **Tally (1st-place / Borda points, 1st=2, 2nd=1, tie=0.5 each, max 12):** `kotolite_full` **`4/6` (`10.0`)**, `kotolite_lora` **`2/6` (`6.5`)**, `sbv2_deberta_156` **`0/6` (`1.5`)**.
- **Caveats:** Single listener (`n=1`); overall perceptual differences were noted as very close. `abx_key.json` randomized labels per speaker (not per sentence) and happened to produce the same mapping for both speakers (`A=full, B=sbv2_deberta_156, C=lora`). `gpt_sovits_156` and ONNX exports were not included in this earlier pack.

---

## 9. Footnotes

1. **`UTMOS` domain shift:** `UTMOS22` under-scores expressive real Japanese (`F1 real = 2.067`, `M1 real = 2.446`). Read alongside the 30-clip real ceiling and `NISQA`. `NISQA` ONNX weights are `CC BY-NC-SA 4.0` (eval-only).
2. **Binary `MiB` units:** `bytes / 1024²`. Decimal equivalents: `F1_tiered.onnx` = `76.57 MB`, `F1_fp16.onnx` = `88.28 MB`. `sbv2_deberta_156` = `239.52 MiB` generator + `1,257.00 MiB` FP32 DeBERTa.
3. **`bands`:** `[2–4, 4–6, 6–12, 12–16] kHz` vs `200–4,000 Hz` on active frames.
4. **`gpt_sovits_156` protocol:** Official v2 defaults (`s2` 8 epochs = 96 steps, `s1` 15 epochs = 150 steps, `fp16`), explaining the `~7.5×` shorter wall time (`s2` per-step is `~0.72–0.75 s/step`). Deploy size (`409.25 MiB`) = `s1 (148.12)` + `s2 (81.07)` + `chinese-hubert-base (180.06)` (Chinese RoBERTa excluded; unused in JP v2 inference). Prompt clips chosen strictly from the 156-clip train split (`F1_surprise_regular_45.wav` / `M1_surprise_regular_47.wav`). Output is `32 kHz` (vs `44.1 kHz`). GPU inference ran eager `infer_panel` (no CUDAGraph). `cpu_4t` ran `runs_per_sent=1` after warmup (vs `2` for PyTorch KotoLite/SBV2, `3` for ONNX).
5. **`cpu_4t` protocol:** Single-process `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`, `inter_op_num_threads=1` on `s01_cheer`, `s06_long`, `s07_kanji`. `kotolite_lora` skipped redundant `dec.remove_weight_norm()` because LoRA injection already removed it.
6. **`sbv2_deberta_156/F1` GPU telemetry:** Training succeeded and saved `F1_sbv2_156.safetensors`, but `synth_12` crashed on BERT `.float()` / length alignment before writing `record.json`. Synthesis, inference perf, and audio eval were recovered without retraining; training `gpu_mem_peak_mib` / `gpu_util_*` / `gpu_pwr_avg_w` are honestly recorded as `null`. `M1` ran end-to-end with full GPU telemetry.
7. **`kotolite_full/M1` early contention:** First 200 training steps were slowed (`~0.74 it/s`) by a concurrent CPU eval process before it was terminated; remaining steps ran at full speed. Audio metrics are unaffected.
