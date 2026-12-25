(() => {
  "use strict";

  const MODELS = [
    { id: "kotolite_onnx_tiered", label: "kotolite_full_onnx_tiered", short: "tiered ONNX", color: "#2a9df4", koto: true, size: 73.02, sizeText: "73.02", sr: "44.1 kHz" },
    { id: "kotolite_onnx_fp16", label: "kotolite_full_onnx_fp16", short: "fp16 ONNX", color: "#846ef2", koto: true, size: 84.19, sizeText: "84.19", sr: "44.1 kHz" },
    { id: "kotolite_full", label: "kotolite_full", short: "Full FP32", color: "#4f7df5", koto: true, size: 258.87, sizeText: "258.87", sr: "44.1 kHz" },
    { id: "kotolite_lora", label: "kotolite_lora", short: "LoRA", color: "#e85c97", koto: true, size: 312.33, sizeText: "298.7 + 13.6", sr: "44.1 kHz" },
    { id: "sbv2_deberta_156", label: "sbv2_deberta_156", short: "SBV2+DeBERTa", color: "#7e88a3", koto: false, size: 1496.52, sizeText: "1,496.52", sr: "44.1 kHz" },
    { id: "gpt_sovits_156", label: "gpt_sovits_156", short: "GPT-SoVITS v2", color: "#c28e46", koto: false, size: 409.25, sizeText: "409.25", sr: "32 kHz" },
  ];

  // Verbatim figures from docs/benchmarks.md (JVNV 156 clips, −20.0 LUFS)
  const BENCH = {
    F1: {
      realNisqa: 3.641,
      rows: {
        kotolite_onnx_tiered: { prep: "6.84", train: null, gpuRtf: null, cpuRtf: 0.3964, cer: 0.0088, sim: 0.8218, nisqa: 3.765, sil: -58.61 },
        kotolite_onnx_fp16:   { prep: "6.84", train: null, gpuRtf: null, cpuRtf: 0.3192, cer: 0.0069, sim: 0.8204, nisqa: 3.686, sil: -59.58 },
        kotolite_full:        { prep: "6.84", train: "801.62", gpuRtf: 0.0104, cpuRtf: 0.4554, cer: 0.0057, sim: 0.8161, nisqa: 3.684, sil: -58.92 },
        kotolite_lora:        { prep: "6.84", train: "836.34", gpuRtf: 0.0139, cpuRtf: 0.5613, cer: 0.0118, sim: 0.7826, nisqa: 3.368, sil: -59.27 },
        sbv2_deberta_156:     { prep: "13.67", train: "758.50", gpuRtf: 0.0143, cpuRtf: 0.7267, cer: 0.0099, sim: 0.8231, nisqa: 3.527, sil: -60.15 },
        gpt_sovits_156:       { prep: "61.78", train: "105.53", gpuRtf: 0.1950, cpuRtf: 1.2776, cer: 0.0057, sim: 0.7367, nisqa: 3.940, sil: -55.60 },
      },
      trainNum: { kotolite_full: 801.62, kotolite_lora: 836.34, sbv2_deberta_156: 758.50, gpt_sovits_156: 105.53 },
    },
    M1: {
      realNisqa: 4.513,
      rows: {
        kotolite_onnx_tiered: { prep: "6.09", train: null, gpuRtf: null, cpuRtf: 0.3779, cer: 0.0057, sim: 0.8448, nisqa: 4.563, sil: -60.04 },
        kotolite_onnx_fp16:   { prep: "6.09", train: null, gpuRtf: null, cpuRtf: 0.3211, cer: 0.0079, sim: 0.8378, nisqa: 4.562, sil: -61.00 },
        kotolite_full:        { prep: "6.09", train: "872.95⁷", gpuRtf: 0.0102, cpuRtf: 0.4556, cer: 0.0123, sim: 0.8396, nisqa: 4.559, sil: -60.76 },
        kotolite_lora:        { prep: "6.09", train: "776.09", gpuRtf: 0.0149, cpuRtf: 0.5916, cer: 0.0057, sim: 0.8068, nisqa: 4.396, sil: -61.43 },
        sbv2_deberta_156:     { prep: "12.82", train: "710.51", gpuRtf: 0.0152, cpuRtf: 0.7818, cer: 0.0068, sim: 0.8228, nisqa: 4.534, sil: -57.21 },
        gpt_sovits_156:       { prep: "61.29", train: "109.86", gpuRtf: 0.1918, cpuRtf: 1.3047, cer: 0.0104, sim: 0.7953, nisqa: 4.223, sil: -57.82 },
      },
      trainNum: { kotolite_full: 872.95, kotolite_lora: 776.09, sbv2_deberta_156: 710.51, gpt_sovits_156: 109.86 },
    },
  };

  const SENTENCES = {
    cheer: { id: "s01_cheer", text: "みんなと一緒にライブができるなんて、本当に夢みたいだね！これからも全力で頑張ろう！" },
    long:  { id: "s06_long",  text: "長い坂道を登りきった先には、夕日に照らされて金色に輝く海と、遠くまで連なる山々の穏やかな景色が広がっていた。" },
    kanji: { id: "s07_kanji", text: "曖昧な記憶を辿りながら、薄暗く静謐な図書館の書棚で一冊の古い随筆集を見つけた。" },
  };

  const ISA_DATA = [
    { host: "AMD EPYC 7K62 (x86_64, 4T)", note: "Zen 2 / no AVX-512 VNNI", tiered: 0.3964, tieredMs: "3,304.0 ms", fp16: 0.3192, fp16Ms: "2,673.5 ms", winner: "fp16", ratio: "1.24×" },
    { host: "Apple M5 (arm64, 4T)", note: "10 cores / 24 GB", tiered: 0.1133, tieredMs: "888.6 ms", fp16: 0.1901, fp16Ms: "1,617.5 ms", winner: "tiered", ratio: "1.68×" },
    { host: "Apple M5 (arm64, 1T)", note: "10 cores / 24 GB", tiered: 0.2886, tieredMs: "2,446.3 ms", fp16: 0.5767, fp16Ms: "4,908.1 ms", winner: "tiered", ratio: "2.00×" },
  ];

  const SCALE_SERIES = [
    { id: "tiered", label: "tiered ONNX", color: "#2a9df4", base: 0, per: 73.02 },
    { id: "lora",   label: "lora",        color: "#e85c97", base: 298.73, per: 13.60 },
    { id: "full",   label: "Full FP32",   color: "#4f7df5", base: 0, per: 258.87 },
    { id: "gsv",    label: "GPT-SoVITS",  color: "#c28e46", base: 180.06, per: 229.19 },
    { id: "sbv2",   label: "SBV2+DeBERTa",color: "#7e88a3", base: 1257.00, per: 239.52 },
  ];

  const I18N = {
    ja: {
      navListen: "試聴",
      navBench: "ベンチマーク",
      navIsa: "CPU 量子化",
      navScale: "多話者容量",
      navStart: "クイックスタート",
      heroLead: "73.02 MiB 単一ファイル・BERT 不要・44.1 kHz の日本語音声合成エンジン。Style-Bert-VITS2 (JP-Extra) から DeBERTa-v2-large を切り離し、オフライン端末・デスクトップ・ゲーム組み込み向けに設計しました。",
      ctaListen: "サンプルを試聴",
      ctaHF: "ベースモデル (HF)",
      ctaGH: "ソースコード",
      specSizeLabel: "ONNX 配置サイズ",
      specShrink: "原版比 20.49× 縮小",
      specRateLabel: "出力サンプリングレート",
      listenTitle: "試聴ルーム",
      listenSub: "オープンソースコーパス JVNV（CC BY-SA 4.0）の同一 156 発話で学習した 6 モデルを、すべて線形ゲインのみで −20.0 LUFS に揃えて比較できます。",
      speakerLabel: "話者",
      spkF1: "F1（女性）",
      spkM1: "M1（男性）",
      sentenceLabel: "評価文",
      sentCheer: "会話・抑揚",
      sentLong: "長文・呼吸",
      sentKanji: "難読漢字",
      syncAB: "再生位置を同期して切替 (A/B)",
      listenNote: "すべての音声は非圧縮 16-bit PCM モノラル WAV（KotoLite / SBV2 は 44.1 kHz、GPT-SoVITS v2 は 32 kHz）です。再生を押すまで音声ファイルは読み込まれません。",
      benchTitle: "ベンチマーク比較",
      benchSub: "同一 156 発話（学習）と held-out 30 発話（SIM / 実音声参照）で計測。学習は完全直列（concurrency=1）です。",
      chartNisqa: "NISQA MOS（高いほど良好）",
      chartSim: "話者類似度 SIM（高いほど良好）",
      chartSize: "配置サイズ（MiB、小さいほど軽量）",
      chartSizeMeta: "単一話者配布",
      chartCpu: "x86_64 4T CPU RTF（低いほど高速）",
      realCeiling: "実音声参照",
      thModel: "モデル",
      thSize: "サイズ (MiB)",
      thPrep: "前処理 (s)",
      thTrain: "学習 (s)",
      thSil: "静音 (dBFS)",
      rawBenchNote: "全 12 構成の NISQA サブ指標・帯域比・生データ脚注は",
      rawBenchLink: "docs/benchmarks.md",
      rawBenchEnd: "にまとめています。",
      footnotesTitle: "計測条件と注記（1–7）",
      footnotes: [
        "UTMOS22 は感情表現豊かな実音声を過小評価するため（F1 real=2.067, M1 real=2.446）、実音声参照と NISQA を併読してください。NISQA ONNX は評価専用（CC BY-NC-SA 4.0）です。",
        "容量単位は 2 進 MiB（bytes / 1024²）。10 進 MB 換算：F1_tiered.onnx = 76.57 MB、F1_fp16.onnx = 88.28 MB。",
        "gpt_sovits_156 は公式 v2 標準設定（s2 96 ステップ + s1 150 ステップ、出力 32 kHz、eager 推論、x86 cpu_4t は runs_per_sent=1）で計測。",
        "x86_64 CPU 計測：単一プロセス OMP/MKL/OPENBLAS=4、inter_op=1（3 文平均）。kotolite_lora は LoRA 注入時に weight_norm 除去済みのため重複呼び出しを省略。",
        "sbv2_deberta_156/F1 の学習時 GPU 統計（VRAM / 利用率 / 電力）は記録前の例外により未取得（推論・音声評価は再学習なしで回収済み）。",
        "kotolite_full/M1 の序盤 200 ステップは並行 CPU 評価による干渉あり（~0.74 it/s）。音声品質指標への影響はありません。",
        "CER は全 12 モデルとも s09_number (0.0455) と s11_dialogue (0.0227) で同一の固定誤りが生じ、ASR/正規化の下限値となっています。",
      ],
      isaTitle: "CPU アーキテクチャ別の量子化速度逆転",
      isaSub: "バイト単位で同一の F1 ONNX ファイルと同一のトークン入力を、両環境とも onnxruntime 1.32.0 で計測しました。",
      isaTakeaway: "結論：ARM64 / モバイル向けには <strong>tiered</strong>（Apple M5 で 1.68×〜2.00× 高速）、AVX-512 VNNI 非対応の x86 向けには <strong>fp16</strong>（Zen 2 で 1.24× 高速）を推奨します。",
      scaleTitle: "多話者配布のストレージ推移",
      scaleSub: "スライダーを動かして、話者数 N ごとの合計配布サイズ（MiB）を比較できます。",
      scaleCountLabel: "話者数",
      scaleTakeaway: "現在の未スリム化ベース（298.73 MiB）では、<strong>kotolite_lora</strong> は <strong>N ≥ 2</strong> で Full FP32 を下回り、<strong>N ≥ 6</strong> で tiered ONNX を下回ります（26 話者合計 652.3 MiB）。",
      blindTitle: "簡易ブラインド試聴（n=1）",
      blindSub: "−20.0 LUFS に揃えた 3 構成（Full / LoRA / SBV2）× 3 文 × 2 話者の内部主観チェック結果です。",
      thFirst: "1 位回数",
      blindCaveat: "注記：単一聴取者（n=1）の参考値で、知覚差は全体的に僅差でした。ランダム化キーは話者単位で両話者とも同一割り当て（A=full, B=sbv2, C=lora）となっており、GPT-SoVITS と ONNX は本比較に含まれていません。",
      scopeTitle: "対応範囲と非対象",
      scopeYesTitle: "対応していること",
      scopeNoTitle: "対象外（Non-Goals）",
      scopeYes: [
        "日本語単一話者 / 多話者ファインチューニング",
        "44.1 kHz・完全オフラインの CPU / GPU 推論",
        "73.02 MiB 単一ファイル ONNX（デスクトップ・モバイル・ゲーム組み込み）",
        "13.60 MiB FP16 差分カートリッジ（LoRA）による多話者配布",
      ],
      scopeNo: [
        "5 秒ゼロショット音声クローン",
        "多言語 / 言語混在合成",
        "トークン単位のストリーミング生成（低 TTFB）",
      ],
      qsTitle: "クイックスタート",
      qsSub: "リポジトリの clone と重み取得だけで動作します。Style-Bert-VITS2 リポジトリの個別 clone は不要です。",
      qsStep1: "1. リポジトリとベースモデル取得",
      qsStep2: "2. ファインチューニング（kotolite_full / kotolite_lora）",
      qsStep3: "3. 単一ファイル ONNX 出力と Gradio WebUI 起動",
      copyBtn: "コピー",
      copiedBtn: "コピー済み",
      footerLicense: "AGPL-3.0（Style-Bert-VITS2 / Bert-VITS2 を継承）",
      footerData: "G_0_lite 蒸留コーパス：青空文庫（CC-BY-4.0）・日本語 Wikipedia（CC-BY-SA-3.0）。試聴データ：JVNV（CC BY-SA 4.0）。NISQA ONNX 重みは CC BY-NC-SA 4.0 のため評価専用で同梱しません。",
      sameCkpt: "(同一重み)",
      refRow: "実音声参照（held-out 30）",
      faster: "高速",
      playErr: "音声の読み込みに失敗しました。HTTP サーバーまたは GitHub Pages 上で開いてください。",
    },
    en: {
      navListen: "Listen",
      navBench: "Benchmarks",
      navIsa: "Cross-ISA",
      navScale: "Scaling",
      navStart: "Quick Start",
      heroLead: "A 73.02 MiB single-file, BERT-free, 44.1 kHz Japanese TTS engine. Derived from Style-Bert-VITS2 (JP-Extra) without runtime DeBERTa-v2-large for offline, desktop, mobile, and game-embedded deployment.",
      ctaListen: "Listen to demos",
      ctaHF: "Base model (HF)",
      ctaGH: "Source code",
      specSizeLabel: "ONNX deploy size",
      specShrink: "20.49× smaller vs baseline",
      specRateLabel: "Output sample rate",
      listenTitle: "Listening room",
      listenSub: "Compare all 6 models fine-tuned on the exact same 156 clips from open-source JVNV (CC BY-SA 4.0), matched via linear gain only to −20.0 LUFS.",
      speakerLabel: "Speaker",
      spkF1: "F1 (Female)",
      spkM1: "M1 (Male)",
      sentenceLabel: "Sentence",
      sentCheer: "Cheer & prosody",
      sentLong: "Long breath",
      sentKanji: "Hard kanji",
      syncAB: "Sync playback position (A/B)",
      listenNote: "Lossless 16-bit PCM mono WAV (44.1 kHz for KotoLite / SBV2, 32 kHz for GPT-SoVITS v2). Audio loads only when you click play.",
      benchTitle: "Benchmark comparison",
      benchSub: "Evaluated on the same 156-clip train split and 30 held-out clips (SIM & real ceilings). Training ran strictly serial (concurrency=1).",
      chartNisqa: "NISQA MOS (higher is better)",
      chartSim: "Speaker SIM (higher is better)",
      chartSize: "Deploy size (MiB, lower is smaller)",
      chartSizeMeta: "single speaker",
      chartCpu: "x86_64 4T CPU RTF (lower is faster)",
      realCeiling: "Real ceiling",
      thModel: "Model",
      thSize: "Size (MiB)",
      thPrep: "Prep (s)",
      thTrain: "Train (s)",
      thSil: "Silence (dBFS)",
      rawBenchNote: "Complete 12-configuration NISQA sub-dimensions, spectral band ratios, and notes live in",
      rawBenchLink: "docs/benchmarks.md",
      rawBenchEnd: ".",
      footnotesTitle: "Measurement protocol & footnotes (1–7)",
      footnotes: [
        "UTMOS22 under-scores expressive real Japanese (F1 real=2.067, M1 real=2.446); read alongside real ceilings and NISQA. NISQA ONNX weights are CC BY-NC-SA 4.0 (eval-only).",
        "Binary MiB units (bytes / 1024²). Decimal MB: F1_tiered.onnx = 76.57 MB, F1_fp16.onnx = 88.28 MB.",
        "gpt_sovits_156 used official v2 defaults (s2 96 steps + s1 150 steps, 32 kHz output, eager inference, x86 cpu_4t runs_per_sent=1).",
        "x86_64 CPU benchmark: single-process OMP/MKL/OPENBLAS=4, inter_op=1 (3-sentence mean). kotolite_lora skips redundant remove_weight_norm().",
        "sbv2_deberta_156/F1 training GPU telemetry (VRAM / util / power) was lost before record write; inference and audio eval were recovered without retraining.",
        "kotolite_full/M1 first 200 training steps saw concurrent CPU eval contention (~0.74 it/s); audio metrics are unaffected.",
        "All 12 models share identical CER errors on s09_number (0.0455) and s11_dialogue (0.0227), indicating an ASR/normalization floor.",
      ],
      isaTitle: "Cross-ISA quantization reversal",
      isaSub: "Bit-for-bit identical F1 ONNX models and tokenized input tensors tested with onnxruntime 1.32.0 on both hosts.",
      isaTakeaway: "Takeaway: ship <strong>tiered</strong> for ARM64/mobile (1.68×–2.00× faster on Apple M5) and <strong>fp16</strong> for non-VNNI x86 (1.24× faster on Zen 2).",
      scaleTitle: "Multi-speaker storage scaling",
      scaleSub: "Drag the slider to compare total deployment footprint (MiB) across N speakers.",
      scaleCountLabel: "Speakers",
      scaleTakeaway: "With the current unpruned base (298.73 MiB), <strong>kotolite_lora</strong> beats Full FP32 at <strong>N ≥ 2</strong> and beats tiered ONNX at <strong>N ≥ 6</strong> (652.3 MiB for 26 speakers).",
      blindTitle: "Informal blinded listening (n=1)",
      blindSub: "Internal 3-way preference check over Full / LoRA / SBV2 across 3 sentences × 2 speakers matched to −20.0 LUFS.",
      thFirst: "1st-place",
      blindCaveat: "Caveat: single listener (n=1), perceptual differences noted as very close. Per-speaker randomization produced the same key for both speakers (A=full, B=sbv2, C=lora). GPT-SoVITS and ONNX were not included.",
      scopeTitle: "Scope & non-goals",
      scopeYesTitle: "Supported",
      scopeNoTitle: "Out of scope",
      scopeYes: [
        "Japanese single-speaker and multi-speaker fine-tuning",
        "44.1 kHz fully offline CPU / GPU synthesis",
        "73.02 MiB single-file ONNX (desktop, mobile, game-embedded)",
        "13.60 MiB FP16 LoRA delta cartridges for multi-speaker bundles",
      ],
      scopeNo: [
        "5-second zero-shot voice cloning",
        "Multilingual or code-switched synthesis",
        "Token-level streaming output (low TTFB)",
      ],
      qsTitle: "Quick start",
      qsSub: "Cloning KotoLite and downloading weights is sufficient — no separate Style-Bert-VITS2 checkout is required.",
      qsStep1: "1. Clone repo & download base weights",
      qsStep2: "2. Fine-tune (kotolite_full / kotolite_lora)",
      qsStep3: "3. Export single-file ONNX & launch WebUI",
      copyBtn: "Copy",
      copiedBtn: "Copied",
      footerLicense: "AGPL-3.0 (inherits Style-Bert-VITS2 / Bert-VITS2)",
      footerData: "G_0_lite distillation text: Aozora Bunko (CC-BY-4.0) & Japanese Wikipedia (CC-BY-SA-3.0). Audio demos: JVNV (CC BY-SA 4.0). NISQA ONNX weights (CC BY-NC-SA 4.0) are eval-only and not redistributed.",
      sameCkpt: "(same ckpt)",
      refRow: "Real reference (30 held-out)",
      faster: "faster",
      playErr: "Failed to load audio. Open this page via an HTTP server or GitHub Pages.",
    },
    zh: {
      navListen: "试听",
      navBench: "基准测试",
      navIsa: "CPU 量化",
      navScale: "多角色容量",
      navStart: "快速开始",
      heroLead: "73.02 MiB 单文件、无 BERT、44.1 kHz 日语语音合成引擎。基于 Style-Bert-VITS2 (JP-Extra) 移除推理期 DeBERTa-v2-large，面向离线端侧、桌面端与游戏内嵌部署。",
      ctaListen: "试听对比",
      ctaHF: "底座权重 (HF)",
      ctaGH: "源码仓库",
      specSizeLabel: "ONNX 部署体积",
      specShrink: "较原版缩小 20.49×",
      specRateLabel: "输出采样率",
      listenTitle: "试听室",
      listenSub: "基于开源语料 JVNV（CC BY-SA 4.0）同一 156 条训练集微调的 6 个模型，全部仅通过线性增益归一化至 −20.0 LUFS 进行公平对比。",
      speakerLabel: "说话人",
      spkF1: "F1（女声）",
      spkM1: "M1（男声）",
      sentenceLabel: "测试句",
      sentCheer: "对话・抑扬",
      sentLong: "长句・呼吸",
      sentKanji: "难读汉字",
      syncAB: "切换时同步播放进度 (A/B)",
      listenNote: "全部为无损 16-bit PCM 单声道 WAV（KotoLite / SBV2 为 44.1 kHz，GPT-SoVITS v2 为 32 kHz）。点击播放前不会预加载音频文件。",
      benchTitle: "基准测试对比",
      benchSub: "采用同一 156 条训练集与 30 条 held-out 集（SIM 与真实参考上限），训练全程严格串行（concurrency=1）。",
      chartNisqa: "NISQA MOS（越高越好）",
      chartSim: "说话人相似度 SIM（越高越好）",
      chartSize: "部署体积（MiB，越小越轻）",
      chartSizeMeta: "单说话人分发",
      chartCpu: "x86_64 4T CPU RTF（越低越快）",
      realCeiling: "真实参考上限",
      thModel: "模型",
      thSize: "体积 (MiB)",
      thPrep: "预处理 (s)",
      thTrain: "训练 (s)",
      thSil: "静音 (dBFS)",
      rawBenchNote: "完整 12 组 NISQA 分项指标、频带能量比与原始脚注见",
      rawBenchLink: "docs/benchmarks.md",
      rawBenchEnd: "。",
      footnotesTitle: "测试条件与脚注（1–7）",
      footnotes: [
        "UTMOS22 对富有表现力的真实日文语音打分偏低（F1 real=2.067, M1 real=2.446），请结合真实上限与 NISQA 阅读。NISQA ONNX 仅用于评测（CC BY-NC-SA 4.0）。",
        "体积单位为二进制 MiB（bytes / 1024²）。十进制 MB：F1_tiered.onnx = 76.57 MB，F1_fp16.onnx = 88.28 MB。",
        "gpt_sovits_156 使用官方 v2 默认参数（s2 96 步 + s1 150 步、32 kHz 输出、eager 推理、x86 cpu_4t 为 runs_per_sent=1）。",
        "x86_64 CPU 基准：单进程 OMP/MKL/OPENBLAS=4，inter_op=1（3 句均值）。kotolite_lora 注入 LoRA 时已移除 weight_norm，故跳过重复调用。",
        "sbv2_deberta_156/F1 的训练期 GPU 统计（显存 / 利用率 / 功耗）因写记录前异常未采集，推理与音频评测已无重训恢复。",
        "kotolite_full/M1 前 200 步受并发 CPU 评测干扰（~0.74 it/s），不影响音频质量指标。",
        "全部 12 组模型在 s09_number (0.0455) 和 s11_dialogue (0.0227) 上出现完全相同的误识，属于 ASR/归一化下限。",
      ],
      isaTitle: "CPU 架构间的量化速度反转",
      isaSub: "字节完全相同的 F1 ONNX 模型与输入张量，两端均使用 onnxruntime 1.32.0 实测。",
      isaTakeaway: "结论：ARM64 / 移动端推荐使用 <strong>tiered</strong>（Apple M5 快 1.68×–2.00×），无 AVX-512 VNNI 的 x86 推荐使用 <strong>fp16</strong>（Zen 2 快 1.24×）。",
      scaleTitle: "多角色分发存储曲线",
      scaleSub: "拖动滑块，实时对比不同角色数 N 下的总部署体积（MiB）。",
      scaleCountLabel: "角色数",
      scaleTakeaway: "按当前未瘦身底座（298.73 MiB）计算，<strong>kotolite_lora</strong> 在 <strong>N ≥ 2</strong> 时优于 Full FP32，在 <strong>N ≥ 6</strong> 时优于 tiered ONNX（26 角色合计 652.3 MiB）。",
      blindTitle: "非正式盲听检查（n=1）",
      blindSub: "统一 −20.0 LUFS 的三组对比（Full / LoRA / SBV2）× 3 句 × 2 说话人内部偏好记录。",
      thFirst: "第一名次数",
      blindCaveat: "说明：单听者（n=1）参考，整体听感非常接近。随机键按说话人生成且两位说话人恰好同序（A=full, B=sbv2, C=lora）；GPT-SoVITS 与 ONNX 未纳入本轮盲听。",
      scopeTitle: "适用范围与非目标",
      scopeYesTitle: "支持范围",
      scopeNoTitle: "非目标（Out of Scope）",
      scopeYes: [
        "日语单说话人 / 多说话人微调",
        "44.1 kHz 完全离线 CPU / GPU 推理",
        "73.02 MiB 单文件 ONNX（桌面端、移动端、游戏内嵌）",
        "13.60 MiB FP16 LoRA 差分卡带（多角色分发）",
      ],
      scopeNo: [
        "5 秒零样本音色克隆",
        "多语种 / 混读合成",
        "token 级流式输出（低 TTFB）",
      ],
      qsTitle: "快速开始",
      qsSub: "只需 clone 本仓库并下载权重即可运行，无需单独 clone Style-Bert-VITS2。",
      qsStep1: "1. 克隆仓库并下载底座权重",
      qsStep2: "2. 微调训练（kotolite_full / kotolite_lora）",
      qsStep3: "3. 导出单文件 ONNX 并启动 WebUI",
      copyBtn: "复制",
      copiedBtn: "已复制",
      footerLicense: "AGPL-3.0（继承 Style-Bert-VITS2 / Bert-VITS2）",
      footerData: "G_0_lite 蒸馏语料：青空文庫（CC-BY-4.0）与日文 Wikipedia（CC-BY-SA-3.0）。试听语料：JVNV（CC BY-SA 4.0）。NISQA ONNX 权重遵循 CC BY-NC-SA 4.0，仅用于评测，不随仓库分发。",
      sameCkpt: "(同权重)",
      refRow: "真实参考（30 条 held-out）",
      faster: "更快",
      playErr: "音频加载失败，请通过本地 HTTP 服务或 GitHub Pages 打开此页面。",
    },
  };

  let lang = localStorage.getItem("kotolite_lang") || "ja";
  if (!I18N[lang]) lang = "ja";
  let listenSpk = "F1";
  let listenSent = "kanji";
  let benchSpk = "F1";
  let waveforms = {};

  // Single shared audio element for clean mutual exclusion & A/B timestamp seek
  const audio = new Audio();
  audio.preload = "none";
  let activeModelId = null;
  let activeFile = null;
  let rafId = null;

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function t(key) {
    return I18N[lang][key] ?? I18N.en[key] ?? key;
  }

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0:00";
    const s = Math.floor(sec);
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${m}:${String(r).padStart(2, "0")}`;
  }

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  }

  function applyI18n() {
    document.documentElement.lang = lang;
    $$("[data-i18n]").forEach((el) => {
      const k = el.dataset.i18n;
      const val = t(k);
      if (k === "isaTakeaway" || k === "scaleTakeaway") {
        el.innerHTML = val;
      } else {
        el.textContent = val;
      }
    });
    const listFill = (sel, items) => {
      const ul = $(sel);
      ul.innerHTML = "";
      items.forEach((txt) => {
        const li = document.createElement("li");
        li.textContent = txt;
        ul.appendChild(li);
      });
    };
    listFill("#footnotesList", t("footnotes"));
    listFill("#scopeYes", t("scopeYes"));
    listFill("#scopeNo", t("scopeNo"));
    $$(".lang-btn").forEach((b) => b.classList.toggle("active", b.dataset.lang === lang));
    renderTracks();
    renderBench();
    renderIsa();
    renderScaling();
  }

  function stopPlayback() {
    audio.pause();
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    updateTrackUI();
  }

  function startRaf() {
    if (rafId) cancelAnimationFrame(rafId);
    const tick = () => {
      updateTrackUI();
      if (!audio.paused && !audio.ended) {
        rafId = requestAnimationFrame(tick);
      }
    };
    rafId = requestAnimationFrame(tick);
  }

  function playTrack(modelId, ratioOverride = null) {
    const file = `${listenSpk.toLowerCase()}_${listenSent}_${modelId}.wav`;
    const src = `assets/${file}`;
    const errEl = document.querySelector(`.track-row[data-model="${modelId}"] .track-err`);
    if (errEl) errEl.remove();

    if (activeFile === file && ratioOverride === null) {
      if (audio.paused) {
        audio.play().then(startRaf).catch(() => showTrackError(modelId));
      } else {
        stopPlayback();
      }
      return;
    }

    const prevRatio =
      $("#syncToggle").checked && activeModelId && audio.duration > 0 && ratioOverride === null
        ? audio.currentTime / audio.duration
        : ratioOverride;

    activeModelId = modelId;
    activeFile = file;
    audio.src = src;

    const onReady = () => {
      audio.removeEventListener("loadedmetadata", onReady);
      if (prevRatio !== null && Number.isFinite(prevRatio) && prevRatio > 0 && prevRatio < 0.99 && audio.duration > 0) {
        audio.currentTime = audio.duration * prevRatio;
      }
      audio.play().then(startRaf).catch(() => showTrackError(modelId));
    };

    if (audio.readyState >= 1) {
      onReady();
    } else {
      audio.addEventListener("loadedmetadata", onReady, { once: true });
      audio.load();
      audio.play().then(startRaf).catch(() => {
        // Wait for metadata or error event
      });
    }
    updateTrackUI();
  }

  function showTrackError(modelId) {
    const row = document.querySelector(`.track-row[data-model="${modelId}"]`);
    if (!row || row.querySelector(".track-err")) return;
    const msg = document.createElement("div");
    msg.className = "track-err";
    msg.textContent = t("playErr");
    row.appendChild(msg);
    updateTrackUI();
  }

  audio.addEventListener("error", () => {
    if (activeModelId) showTrackError(activeModelId);
  });
  audio.addEventListener("ended", () => {
    stopPlayback();
  });

  function iconPlay() {
    return `<svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true"><path d="M3 1.5L12 7L3 12.5V1.5Z"/></svg>`;
  }

  function iconPause() {
    return `<svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true"><rect x="2.5" y="1.8" width="3.2" height="10.4" rx="1"/><rect x="8.3" y="1.8" width="3.2" height="10.4" rx="1"/></svg>`;
  }

  function updateTrackUI() {
    $$(".track-row").forEach((row) => {
      const id = row.dataset.model;
      const isActive = id === activeModelId && activeFile === `${listenSpk.toLowerCase()}_${listenSent}_${id}.wav`;
      const isPlaying = isActive && !audio.paused && !audio.ended;
      row.classList.toggle("is-playing", isPlaying);
      const btn = row.querySelector(".play-btn");
      btn.innerHTML = isPlaying ? iconPause() : iconPlay();
      btn.setAttribute("aria-label", `${isPlaying ? "Pause" : "Play"} ${id}`);

      const wf = waveforms[`${listenSpk.toLowerCase()}_${listenSent}_${id}.wav`];
      const dur = isActive && audio.duration > 0 ? audio.duration : (wf ? wf.dur : 0);
      const cur = isActive ? audio.currentTime : 0;
      const ratio = dur > 0 ? Math.max(0, Math.min(1, cur / dur)) : 0;

      const bars = row.querySelectorAll(".wave-bar");
      const lit = Math.floor(ratio * bars.length);
      bars.forEach((b, i) => b.classList.toggle("played", isActive && i < lit));
      row.querySelector(".track-time").textContent = isActive
        ? `${fmtTime(cur)} / ${fmtTime(dur)}`
        : `0:00 / ${fmtTime(dur)}`;
    });
  }

  function renderTracks() {
    const sent = SENTENCES[listenSent];
    $("#sentId").textContent = sent.id;
    $("#sentText").textContent = sent.text;

    const b = BENCH[listenSpk].rows;
    const maxSim = Math.max(...MODELS.map((m) => b[m.id].sim));
    const maxNisqa = Math.max(...MODELS.map((m) => b[m.id].nisqa));
    const list = $("#trackList");
    list.innerHTML = "";

    MODELS.forEach((m) => {
      const r = b[m.id];
      const file = `${listenSpk.toLowerCase()}_${listenSent}_${m.id}.wav`;
      const wf = waveforms[file];
      const bars = wf ? wf.bars : Array.from({ length: 56 }, (_, i) => 0.25 + 0.5 * Math.abs(Math.sin(i * 0.45 + m.size)));

      const row = document.createElement("div");
      row.className = `track-row${m.koto ? " is-koto" : ""}`;
      row.dataset.model = m.id;
      row.style.setProperty("--track-color", m.color);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "play-btn";
      btn.innerHTML = iconPlay();
      btn.addEventListener("click", () => playTrack(m.id));

      const meta = document.createElement("div");
      meta.className = "track-meta";
      const simTag = r.sim === maxSim ? `<span class="pill-best">SIM ${r.sim.toFixed(4)}</span>` : `<span>SIM ${r.sim.toFixed(4)}</span>`;
      const nisqaTag = r.nisqa === maxNisqa ? `<span class="pill-best">NISQA ${r.nisqa.toFixed(3)}</span>` : `<span>NISQA ${r.nisqa.toFixed(3)}</span>`;
      meta.innerHTML = `
        <div class="track-name-line">
          <i class="swatch" style="background:${m.color}"></i>
          <span class="track-name" title="${m.label}">${m.short}</span>
        </div>
        <div class="track-sub">
          <span>${m.sizeText} MiB</span>
          <span>${m.sr}</span>
          ${simTag}
          ${nisqaTag}
        </div>
      `;

      const waveWrap = document.createElement("div");
      waveWrap.className = "wave-wrap";
      waveWrap.setAttribute("role", "slider");
      waveWrap.setAttribute("aria-label", `${m.short} progress`);
      bars.forEach((amp) => {
        const bar = document.createElement("span");
        bar.className = "wave-bar";
        bar.style.height = `${Math.round(amp * 34)}px`;
        waveWrap.appendChild(bar);
      });
      waveWrap.addEventListener("click", (e) => {
        const rect = waveWrap.getBoundingClientRect();
        const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        if (activeFile === file && audio.duration > 0) {
          audio.currentTime = audio.duration * ratio;
          if (audio.paused) audio.play().then(startRaf).catch(() => {});
          updateTrackUI();
        } else {
          playTrack(m.id, ratio);
        }
      });

      const timeEl = document.createElement("div");
      timeEl.className = "track-time";
      timeEl.textContent = `0:00 / ${fmtTime(wf ? wf.dur : 0)}`;

      row.append(btn, meta, waveWrap, timeEl);
      list.appendChild(row);
    });
    updateTrackUI();
  }

  function renderHBarChart(containerId, items, opts) {
    const container = $(containerId);
    container.innerHTML = "";
    const W = 460;
    const labelW = 108;
    const valW = 62;
    const plotW = W - labelW - valW - 8;
    const rowH = 29;
    const topPad = opts.refVal !== undefined ? 20 : 6;
    const H = topPad + items.length * rowH + 6;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "bar-svg" });

    const scale = (v) => {
      if (opts.log) {
        const lo = Math.log10(opts.min);
        const hi = Math.log10(opts.max);
        return ((Math.log10(Math.max(opts.min, v)) - lo) / (hi - lo)) * plotW;
      }
      return ((v - opts.min) / (opts.max - opts.min)) * plotW;
    };

    if (opts.refVal !== undefined) {
      const rx = labelW + scale(opts.refVal);
      svg.appendChild(svgEl("line", {
        x1: rx, y1: topPad - 4, x2: rx, y2: H - 6,
        stroke: "#2e3448", "stroke-width": 1.4, "stroke-dasharray": "4 3", opacity: 0.75,
      }));
      const lbl = svgEl("text", {
        x: rx, y: 11, "text-anchor": "middle", fill: "#2e3448",
        "font-size": 10.5, "font-weight": 700,
      });
      lbl.textContent = `${t("realCeiling")} ${opts.refVal.toFixed(3)}`;
      svg.appendChild(lbl);
    }

    items.forEach((it, i) => {
      const y = topPad + i * rowH;
      const bw = Math.max(4, scale(it.val));

      const name = svgEl("text", {
        x: labelW - 8, y: y + 17, "text-anchor": "end",
        fill: "#2e3448", "font-size": 11.5, "font-weight": it.koto ? 700 : 500,
      });
      name.textContent = it.label;
      svg.appendChild(name);

      svg.appendChild(svgEl("rect", {
        x: labelW, y: y + 5, width: plotW, height: 16, rx: 5, fill: "#eff4fc",
      }));
      svg.appendChild(svgEl("rect", {
        x: labelW, y: y + 5, width: bw, height: 16, rx: 5, fill: it.color,
      }));

      const val = svgEl("text", {
        x: W - 2, y: y + 17, "text-anchor": "end",
        fill: it.win ? "#168c69" : "#2e3448",
        "font-size": 11.5, "font-weight": it.win ? 700 : 600,
        "font-family": "SF Mono, ui-monospace, Menlo, monospace",
      });
      val.textContent = it.text;
      svg.appendChild(val);
    });

    container.appendChild(svg);
  }

  function renderBench() {
    const data = BENCH[benchSpk];
    const rows = data.rows;
    $("#nisqaCeilingMeta").textContent = `${t("realCeiling")}: ${data.realNisqa.toFixed(3)}`;

    const minSize = Math.min(...MODELS.map((m) => m.size));
    const maxNisqa = Math.max(...MODELS.map((m) => rows[m.id].nisqa));
    const maxSim = Math.max(...MODELS.map((m) => rows[m.id].sim));
    const minCpu = Math.min(...MODELS.map((m) => rows[m.id].cpuRtf));
    const minCer = Math.min(...MODELS.map((m) => rows[m.id].cer));
    const minSil = Math.min(...MODELS.map((m) => rows[m.id].sil));
    const minGpu = Math.min(...MODELS.filter((m) => rows[m.id].gpuRtf !== null).map((m) => rows[m.id].gpuRtf));
    const minTrain = Math.min(...Object.values(data.trainNum));

    renderHBarChart(
      "#chartNisqa",
      MODELS.map((m) => ({
        label: m.short, val: rows[m.id].nisqa, text: rows[m.id].nisqa.toFixed(3),
        color: m.color, koto: m.koto, win: rows[m.id].nisqa === maxNisqa,
      })),
      { min: benchSpk === "F1" ? 3.0 : 3.9, max: benchSpk === "F1" ? 4.15 : 4.75, refVal: data.realNisqa }
    );

    renderHBarChart(
      "#chartSim",
      MODELS.map((m) => ({
        label: m.short, val: rows[m.id].sim, text: rows[m.id].sim.toFixed(4),
        color: m.color, koto: m.koto, win: rows[m.id].sim === maxSim,
      })),
      { min: 0.70, max: 0.87 }
    );

    renderHBarChart(
      "#chartSize",
      MODELS.map((m) => ({
        label: m.short, val: m.size, text: m.id === "kotolite_lora" ? "312.3" : m.size.toFixed(1),
        color: m.color, koto: m.koto, win: m.size === minSize,
      })),
      { min: 40, max: 1800, log: true }
    );

    renderHBarChart(
      "#chartCpu",
      MODELS.map((m) => ({
        label: m.short, val: rows[m.id].cpuRtf, text: rows[m.id].cpuRtf.toFixed(3),
        color: m.color, koto: m.koto, win: rows[m.id].cpuRtf === minCpu,
      })),
      { min: 0, max: 1.45 }
    );

    const body = $("#benchBody");
    body.innerHTML = "";
    const refTr = document.createElement("tr");
    refTr.className = "is-ref";
    refTr.innerHTML = `<td>${t("refRow")}</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">${data.realNisqa.toFixed(3)}</td><td class="num">—</td>`;
    body.appendChild(refTr);

    MODELS.forEach((m) => {
      const r = rows[m.id];
      const tr = document.createElement("tr");
      if (m.koto) tr.className = "is-koto";
      const tVal = data.trainNum[m.id];
      tr.innerHTML = `
        <td>${m.koto ? `<strong><code>${m.label}</code></strong>` : `<code>${m.label}</code>`}</td>
        <td class="num${m.size === minSize ? " win" : ""}">${m.sizeText}</td>
        <td class="num${m.koto ? " win" : ""}">${r.prep}</td>
        <td class="num${tVal === minTrain ? " win" : ""}">${r.train ? r.train : t("sameCkpt")}</td>
        <td class="num${r.gpuRtf === minGpu ? " win" : ""}">${r.gpuRtf !== null ? r.gpuRtf.toFixed(4) : "—"}</td>
        <td class="num${r.cpuRtf === minCpu ? " win" : ""}">${r.cpuRtf.toFixed(4)}</td>
        <td class="num${r.cer === minCer ? " win" : ""}">${r.cer.toFixed(4)}</td>
        <td class="num${r.sim === maxSim ? " win" : ""}">${r.sim.toFixed(4)}</td>
        <td class="num${r.nisqa === maxNisqa ? " win" : ""}">${r.nisqa.toFixed(3)}</td>
        <td class="num${r.sil === minSil ? " win" : ""}">${r.sil.toFixed(2)}</td>
      `;
      body.appendChild(tr);
    });
  }

  function renderIsa() {
    const el = $("#isaChart");
    el.innerHTML = "";
    const W = 900;
    const labelW = 248;
    const badgeW = 148;
    const plotW = W - labelW - badgeW - 14;
    const rowH = 66;
    const H = ISA_DATA.length * rowH + 10;
    const maxRtf = 0.86;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "bar-svg" });

    ISA_DATA.forEach((d, i) => {
      const y = 8 + i * rowH;
      const t1 = svgEl("text", { x: 0, y: y + 20, fill: "#2e3448", "font-size": 14, "font-weight": 700 });
      t1.textContent = d.host;
      const t2 = svgEl("text", { x: 0, y: y + 38, fill: "#5b647e", "font-size": 12 });
      t2.textContent = d.note;
      svg.append(t1, t2);

      // tiered bar
      const tw = (d.tiered / maxRtf) * plotW;
      svg.appendChild(svgEl("rect", { x: labelW, y: y + 6, width: plotW, height: 18, rx: 5, fill: "#eff4fc" }));
      svg.appendChild(svgEl("rect", { x: labelW, y: y + 6, width: tw, height: 18, rx: 5, fill: "#2a9df4" }));
      const tl = svgEl("text", {
        x: labelW + tw + 8, y: y + 19, fill: "#2e3448", "font-size": 12,
        "font-family": "SF Mono, ui-monospace, Menlo, monospace",
        "font-weight": d.winner === "tiered" ? 700 : 500,
      });
      tl.textContent = `${d.tiered.toFixed(4)} (${d.tieredMs})`;
      svg.appendChild(tl);

      // fp16 bar
      const fw = (d.fp16 / maxRtf) * plotW;
      svg.appendChild(svgEl("rect", { x: labelW, y: y + 30, width: plotW, height: 18, rx: 5, fill: "#eff4fc" }));
      svg.appendChild(svgEl("rect", { x: labelW, y: y + 30, width: fw, height: 18, rx: 5, fill: "#846ef2" }));
      const fl = svgEl("text", {
        x: labelW + fw + 8, y: y + 43, fill: "#2e3448", "font-size": 12,
        "font-family": "SF Mono, ui-monospace, Menlo, monospace",
        "font-weight": d.winner === "fp16" ? 700 : 500,
      });
      fl.textContent = `${d.fp16.toFixed(4)} (${d.fp16Ms})`;
      svg.appendChild(fl);

      // winner tag
      const bx = W - badgeW + 10;
      svg.appendChild(svgEl("rect", {
        x: bx, y: y + 13, width: badgeW - 14, height: 28, rx: 14,
        fill: "#e7f7f1", stroke: "#168c69", "stroke-width": 1.2,
      }));
      const bt = svgEl("text", {
        x: bx + (badgeW - 14) / 2, y: y + 31, "text-anchor": "middle",
        fill: "#168c69", "font-size": 12, "font-weight": 700,
      });
      bt.textContent = `${d.winner} ${d.ratio} ${t("faster")}`;
      svg.appendChild(bt);
    });

    el.appendChild(svg);
  }

  function renderScaling() {
    const N = Number($("#speakerSlider").value);
    $("#speakerCountVal").textContent = String(N);

    const vals = SCALE_SERIES.map((s) => ({ ...s, v: s.base + s.per * N }));
    const best = Math.min(...vals.map((x) => x.v));

    const ro = $("#scaleReadout");
    ro.innerHTML = "";
    vals.forEach((x) => {
      const div = document.createElement("div");
      div.className = `scale-item${x.v === best ? " is-best" : ""}`;
      div.innerHTML = `
        <div class="scale-item-name"><i class="swatch" style="background:${x.color}"></i>${x.label}</div>
        <div class="scale-item-val">${x.v.toFixed(1)} MiB</div>
      `;
      ro.appendChild(div);
    });

    const chart = $("#scaleChart");
    chart.innerHTML = "";
    const W = 900;
    const H = 260;
    const pad = { l: 58, r: 124, t: 18, b: 32 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const maxY = 7800;
    const xOf = (n) => pad.l + ((n - 1) / 25) * pw;
    const yOf = (y) => pad.t + ph - (y / maxY) * ph;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

    [0, 2000, 4000, 6000, 7500].forEach((gy) => {
      const yy = yOf(gy);
      svg.appendChild(svgEl("line", { x1: pad.l, y1: yy, x2: W - pad.r, y2: yy, stroke: "#e5ecf8", "stroke-width": 1 }));
      const lbl = svgEl("text", { x: pad.l - 8, y: yy + 4, "text-anchor": "end", fill: "#5b647e", "font-size": 11, "font-family": "SF Mono, ui-monospace, monospace" });
      lbl.textContent = gy === 0 ? "0" : `${(gy / 1024).toFixed(1)}G`;
      svg.appendChild(lbl);
    });

    [1, 6, 10, 15, 20, 26].forEach((gx) => {
      const xx = xOf(gx);
      const lbl = svgEl("text", { x: xx, y: H - 10, "text-anchor": "middle", fill: "#5b647e", "font-size": 11, "font-family": "SF Mono, ui-monospace, monospace" });
      lbl.textContent = `N=${gx}`;
      svg.appendChild(lbl);
    });

    // Cursor line for current N
    const cx = xOf(N);
    svg.appendChild(svgEl("line", { x1: cx, y1: pad.t, x2: cx, y2: pad.t + ph, stroke: "#2e3448", "stroke-width": 1.3, "stroke-dasharray": "4 3", opacity: 0.55 }));

    SCALE_SERIES.forEach((s) => {
      const pts = [];
      for (let n = 1; n <= 26; n++) pts.push(`${xOf(n).toFixed(1)},${yOf(s.base + s.per * n).toFixed(1)}`);
      svg.appendChild(svgEl("polyline", {
        points: pts.join(" "), fill: "none", stroke: s.color,
        "stroke-width": s.id === "lora" || s.id === "tiered" ? 3 : 2,
        "stroke-linejoin": "round",
      }));

      // Dot at N
      const vy = yOf(s.base + s.per * N);
      svg.appendChild(svgEl("circle", { cx, cy: vy, r: 4.5, fill: "#fff", stroke: s.color, "stroke-width": 2.5 }));

      // Right-end label
      const endY = yOf(s.base + s.per * 26);
      const elbl = svgEl("text", { x: W - pad.r + 8, y: endY + 4, fill: s.color, "font-size": 11, "font-weight": 700 });
      elbl.textContent = s.label;
      svg.appendChild(elbl);
    });

    chart.appendChild(svg);
  }

  function wireEvents() {
    $$(".lang-btn").forEach((b) => {
      b.addEventListener("click", () => {
        lang = b.dataset.lang;
        localStorage.setItem("kotolite_lang", lang);
        applyI18n();
      });
    });

    $$("[data-spk]").forEach((b) => {
      b.addEventListener("click", () => {
        listenSpk = b.dataset.spk;
        $$("[data-spk]").forEach((x) => {
          const on = x.dataset.spk === listenSpk;
          x.classList.toggle("active", on);
          x.setAttribute("aria-selected", String(on));
        });
        stopPlayback();
        activeFile = null;
        activeModelId = null;
        renderTracks();
      });
    });

    $$("[data-sent]").forEach((b) => {
      b.addEventListener("click", () => {
        listenSent = b.dataset.sent;
        $$("[data-sent]").forEach((x) => {
          const on = x.dataset.sent === listenSent;
          x.classList.toggle("active", on);
          x.setAttribute("aria-selected", String(on));
        });
        stopPlayback();
        activeFile = null;
        activeModelId = null;
        renderTracks();
      });
    });

    $$("[data-bspk]").forEach((b) => {
      b.addEventListener("click", () => {
        benchSpk = b.dataset.bspk;
        $$("[data-bspk]").forEach((x) => {
          const on = x.dataset.bspk === benchSpk;
          x.classList.toggle("active", on);
          x.setAttribute("aria-selected", String(on));
        });
        renderBench();
      });
    });

    $("#speakerSlider").addEventListener("input", renderScaling);

    $$(".copy-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const el = document.getElementById(btn.dataset.copy);
        if (!el || !navigator.clipboard) return;
        navigator.clipboard.writeText(el.textContent).then(() => {
          const orig = t("copyBtn");
          btn.textContent = t("copiedBtn");
          setTimeout(() => { btn.textContent = orig; }, 1600);
        }).catch(() => {});
      });
    });
  }

  async function init() {
    wireEvents();
    applyI18n();
    try {
      const res = await fetch("waveforms.json");
      if (res.ok) {
        waveforms = await res.json();
        renderTracks();
      }
    } catch {
      // Fallback bars remain rendered cleanly
    }
  }

  init();
})();
