import "./style.css";
import { encodeWavPCM16 } from "./utils.js";

// One-time COI Service Worker registration reload for multi-threaded WASM on GitHub Pages.
if (
  !window.crossOriginIsolated &&
  "serviceWorker" in navigator &&
  (location.protocol === "https:" || location.hostname === "127.0.0.1" || location.hostname === "localhost") &&
  !sessionStorage.getItem("kotolite_coi_reloaded")
) {
  navigator.serviceWorker.register("./coi-serviceworker.js").then((reg) => {
    const checkReload = () => {
      if (!window.crossOriginIsolated && navigator.serviceWorker.controller) {
        sessionStorage.setItem("kotolite_coi_reloaded", "1");
        location.reload();
      }
    };
    if (reg.active) {
      checkReload();
    } else {
      reg.addEventListener("updatefound", () => {
        reg.installing?.addEventListener("statechange", (e) => {
          if (e.target.state === "activated") checkReload();
        });
      });
    }
  }).catch(() => {});
}

const PRESETS = {
  ja: [
    ["挨拶・会話", "こんにちは！今日はとてもいい天気ですね。サーバー無しでブラウザの中だけで喋っています。"],
    ["長文・抑揚", "長い坂道を登りきった先には、夕日に照らされて金色に輝く海と、遠くまで連なる山々の穏やかな景色が広がっていた。"],
    ["難読漢字", "曖昧な記憶を辿りながら、薄暗く静謐な図書館の書棚で一冊の古い随筆集を見つけた。"],
    ["日付・数字", "2026年12月25日、午前9時30分から会議室Aにて最終レビューを実施します。"],
  ],
  en: [
    ["Greeting", "こんにちは！今日はとてもいい天気ですね。サーバー無しでブラウザの中だけで喋っています。"],
    ["Long breath", "長い坂道を登りきった先には、夕日に照らされて金色に輝く海と、遠くまで連なる山々の穏やかな景色が広がっていた。"],
    ["Hard kanji", "曖昧な記憶を辿りながら、薄暗く静謐な図書館の書棚で一冊の古い随筆集を見つけた。"],
    ["Numbers", "2026年12月25日、午前9時30分から会議室Aにて最終レビューを実施します。"],
  ],
  zh: [
    ["问候・对话", "こんにちは！今日はとてもいい天気ですね。サーバー無しでブラウザの中だけで喋っています。"],
    ["长句・抑扬", "長い坂道を登りきった先には、夕日に照らされて金色に輝く海と、遠くまで連なる山々の穏やかな景色が広がっていた。"],
    ["难读汉字", "曖昧な記憶を辿りながら、薄暗く静謐な図書館の書棚で一冊の古い随筆集を見つけた。"],
    ["日期・数字", "2026年12月25日、午前9時30分から会議室Aにて最終レビューを実施します。"],
  ],
};

const I18N = {
  ja: {
    navDemos: "試聴比較",
    navBench: "ベンチマーク",
    title: "ブラウザ内リアルタイム音声合成",
    lead: "サーバー無し。<strong>73.02 MiB</strong> の単一 ONNX モデルと日本語 G2P（<code>@hdae/yomi</code>）をすべて端末内の WASM 上で実行します。入力テキストは外部に送信されません。",
    loadTitle: "1. モデルと辞書を読み込む（初回のみ約 80 MB）",
    loadSub: "ブラウザの Cache API に保存されるため、2 回目以降は即座に起動します。手元の .onnx を直接読み込むことも可能です。",
    loadBtn: "モデルを読み込む",
    reloadBtn: "読み込み済み",
    uploadBtn: "ローカル .onnx を使う",
    progDict: "日本語辞書 (yomi-dict, ~6.4 MB gzip)",
    progModel: "ONNX モデル (F1_tiered.onnx, 73.0 MiB)",
    inputLabel: "2. 入力テキスト（日本語・最大 160 文字）",
    styleLabel: "スタイル",
    threadsLabel: "WASM スレッド",
    advTitle: "詳細パラメータ",
    synthBtn: "音声を生成",
    synthBusy: "合成中…",
    outLabel: "出力音声（44.1 kHz / 16-bit PCM WAV）",
    dlBtn: "WAV を保存",
    statusIdle: "まずは上の「モデルを読み込む」を押してください。",
    loadingDict: "日本語辞書を読み込んでいます…",
    loadingModel: "F1_tiered.onnx をダウンロード中…",
    initializingOrt: "ONNX Runtime Web (WASM) セッションを初期化中…",
    readyMsg: (m, sz, ms, t) => `準備完了: ${m} (${(sz / 1048576).toFixed(2)} MiB) | セッション初期化: ${(ms / 1000).toFixed(2)}s | ${t}T WASM`,
    synthDone: (r) => `${r.modelName} | 音声長: ${r.dur.toFixed(2)}s | G2P: ${r.g2pMs.toFixed(1)} ms | 推論: ${(r.inferMs / 1000).toFixed(2)}s | RTF: ${r.rtf.toFixed(3)} | ${r.wasmThreads}T | 音素: ${r.seqLen}`,
    g2pLabel: "G2P 読み / 音素プレビュー",
    perfTitle: "速度についての注記（WASM vs ネイティブ）",
    perfBody: "ブラウザ WASM は汎用 128-bit SIMD とスレッド同期の制約により、ネイティブ <code>onnxruntime</code> より約 <strong>4× 低速</strong>になります（参考：Apple M5 4T で <strong>WASM RTF 0.49</strong> / ネイティブ <strong>RTF 0.113</strong>、テスト文・ORT マイナー版は異なります）。音質・入力トークン・44.1 kHz 出力は同一です。COI 非対応環境では 1T WASM に自動縮退するためさらに遅くなります。本番組み込みは <a href=\"https://github.com/Untitled-Story/KotoLite\" target=\"_blank\" rel=\"noopener\">ネイティブ版</a> を推奨します。",
    modalTitle: "これはブラウザ WASM による簡易デモです",
    modalBody: "ブラウザ上の WASM にはネイティブの整数点積命令（<code>SDOT</code> / <code>AVX2</code> / <code>VNNI</code>）がなく、スレッド同期オーバーヘッドも重なるため、<strong>ネイティブ版より約 4× 低速</strong>になります。",
    modalStatM5: "<strong>Apple M5 (4T):</strong> WASM RTF 0.49 vs ネイティブ <strong>RTF 0.113</strong>",
    modalStatPhone: "<strong>スマホ実測 (Snapdragon 8 Elite):</strong> 3.1s 音声 → 推論 4.19s（RTF ≈ 1.35）",
    modalStatDl: "<strong>初回通信量:</strong> 約 80 MB（モデル 73 MiB + 辞書 6.4 MB、Cache API 保存）",
    modalSub: "音質・44.1 kHz 出力・音素列はネイティブ版と同一です。モバイル回線やサクッと聴き比べたい場合は、主サイトの試聴ルームが快適です。",
    modalDontShow: "次回から表示しない",
    modalContinue: "このまま試す",
    modalListen: "試聴ルームを見る",
    footNote: "ベースモデル <code>G_0_lite</code> は青空文庫（CC-BY-4.0）・日本語 Wikipedia（CC-BY-SA-3.0）で蒸留。デモ話者は JVNV（CC BY-SA 4.0）の 156 発話で学習。日本語 G2P は <code>@hdae/yomi</code>（MIT）・辞書は NAIST-JDic（BSD）。エンジンは <strong>AGPL-3.0</strong>。",
    isoYes: "Multi-thread WASM: 有効",
    isoNo: "Single-thread WASM (COI 無効)",
    cached: "キャッシュ",
  },
  en: {
    navDemos: "Demos",
    navBench: "Benchmarks",
    title: "Real-time in-browser TTS (WASM)",
    lead: "Zero server. Runs the <strong>73.02 MiB</strong> single-file ONNX model and Japanese G2P (<code>@hdae/yomi</code>) entirely inside your browser via WASM. Your text never leaves this device.",
    loadTitle: "1. Load model & dictionary (~80 MB, first visit only)",
    loadSub: "Cached via the browser Cache API for instant repeat visits. You can also load your own local .onnx file.",
    loadBtn: "Load model",
    reloadBtn: "Loaded",
    uploadBtn: "Use local .onnx",
    progDict: "Japanese dictionary (yomi-dict, ~6.4 MB gzip)",
    progModel: "ONNX model (F1_tiered.onnx, 73.0 MiB)",
    inputLabel: "2. Input text (Japanese, max 160 chars)",
    styleLabel: "Style",
    threadsLabel: "WASM threads",
    advTitle: "Advanced parameters",
    synthBtn: "Generate speech",
    synthBusy: "Synthesizing…",
    outLabel: "Output audio (44.1 kHz / 16-bit PCM WAV)",
    dlBtn: "Download WAV",
    statusIdle: "Click “Load model” above to begin.",
    loadingDict: "Loading Japanese dictionary…",
    loadingModel: "Downloading F1_tiered.onnx…",
    initializingOrt: "Initializing ONNX Runtime Web (WASM) session…",
    readyMsg: (m, sz, ms, t) => `Ready: ${m} (${(sz / 1048576).toFixed(2)} MiB) | Session setup: ${(ms / 1000).toFixed(2)}s | ${t}T WASM`,
    synthDone: (r) => `${r.modelName} | Duration: ${r.dur.toFixed(2)}s | G2P: ${r.g2pMs.toFixed(1)} ms | Infer: ${(r.inferMs / 1000).toFixed(2)}s | RTF: ${r.rtf.toFixed(3)} | ${r.wasmThreads}T | Tokens: ${r.seqLen}`,
    g2pLabel: "G2P reading / phoneme preview",
    perfTitle: "Performance note (WASM vs native)",
    perfBody: "Because browser WASM uses generic 128-bit SIMD and worker thread sync instead of native integer dot-product instructions, it runs roughly <strong>4× slower</strong> than native <code>onnxruntime</code> (reference on Apple M5 4T: <strong>WASM RTF 0.49</strong> vs native <strong>RTF 0.113</strong>; different sentence and ORT patch version). Audio quality, phoneme tokens, and 44.1 kHz output are identical. Environments without Cross-Origin Isolation fall back to 1T WASM and run slower. For production or embedded apps, use <a href=\"https://github.com/Untitled-Story/KotoLite\" target=\"_blank\" rel=\"noopener\">native ONNX Runtime</a>.",
    modalTitle: "Heads up: this is a browser WASM demo",
    modalBody: "Browser WASM lacks native integer dot-product instructions (<code>SDOT</code> / <code>AVX2</code> / <code>VNNI</code>) and adds thread-sync overhead, so it runs roughly <strong>4× slower than native</strong>.",
    modalStatM5: "<strong>Apple M5 (4T):</strong> WASM RTF 0.49 vs native <strong>RTF 0.113</strong>",
    modalStatPhone: "<strong>Phone test (Snapdragon 8 Elite):</strong> 3.1s audio → 4.19s infer (RTF ≈ 1.35)",
    modalStatDl: "<strong>First load:</strong> ~80 MB (73 MiB model + 6.4 MB dict, cached locally)",
    modalSub: "Audio quality, 44.1 kHz output, and phoneme tokens match native. On mobile or cellular, try the pre-rendered listening room instead.",
    modalDontShow: "Don't show again",
    modalContinue: "Continue to demo",
    modalListen: "Open listening room",
    footNote: "Base model <code>G_0_lite</code> distilled on Aozora Bunko (CC-BY-4.0) & Japanese Wikipedia (CC-BY-SA-3.0). Demo voice trained on JVNV (CC BY-SA 4.0, 156 clips). G2P: <code>@hdae/yomi</code> (MIT), dict: NAIST-JDic (BSD). License: <strong>AGPL-3.0</strong>.",
    isoYes: "Multi-thread WASM: ON",
    isoNo: "Single-thread WASM (no COI)",
    cached: "cached",
  },
  zh: {
    navDemos: "试听对比",
    navBench: "基准测试",
    title: "浏览器端纯前端实时合成 (WASM)",
    lead: "零后端服务器。直接在浏览器 WASM 中运行 <strong>73.02 MiB</strong> 单文件 ONNX 与日语 G2P（<code>@hdae/yomi</code>），输入文本完全留在本地设备。",
    loadTitle: "1. 加载模型与词典（仅首次约 80 MB）",
    loadSub: "自动写入浏览器 Cache API，二次打开秒级启动。也支持直接选择本地 .onnx 文件运行。",
    loadBtn: "加载模型",
    reloadBtn: "已加载",
    uploadBtn: "使用本地 .onnx",
    progDict: "日语词典 (yomi-dict, ~6.4 MB gzip)",
    progModel: "ONNX 模型 (F1_tiered.onnx, 73.0 MiB)",
    inputLabel: "2. 输入文本（日语，最多 160 字）",
    styleLabel: "风格锚点",
    threadsLabel: "WASM 线程",
    advTitle: "高级参数",
    synthBtn: "生成语音",
    synthBusy: "合成中…",
    outLabel: "输出音频（44.1 kHz / 16-bit PCM WAV）",
    dlBtn: "保存 WAV",
    statusIdle: "请先点击上方“加载模型”。",
    loadingDict: "正在加载日语词典…",
    loadingModel: "正在下载 F1_tiered.onnx…",
    initializingOrt: "正在初始化 ONNX Runtime Web (WASM) 会话…",
    readyMsg: (m, sz, ms, t) => `就绪: ${m} (${(sz / 1048576).toFixed(2)} MiB) | 初始化: ${(ms / 1000).toFixed(2)}s | ${t}T WASM`,
    synthDone: (r) => `${r.modelName} | 时长: ${r.dur.toFixed(2)}s | G2P: ${r.g2pMs.toFixed(1)} ms | 推理: ${(r.inferMs / 1000).toFixed(2)}s | RTF: ${r.rtf.toFixed(3)} | ${r.wasmThreads}T | 音素: ${r.seqLen}`,
    g2pLabel: "G2P 假名 / 音素预览",
    perfTitle: "性能说明（WASM vs 原生推理）",
    perfBody: "受限于通用 128-bit SIMD 与 Worker 线程同步开销，缺少原生整数点积指令加速，浏览器 WASM 速度约为原生 <code>onnxruntime</code> 的 <strong>1/4</strong>（参考：Apple M5 4T 下 <strong>WASM RTF 0.49</strong> vs 原生 <strong>RTF 0.113</strong>，测试句与 ORT 小版本略有差异）。音质、音素输入与 44.1 kHz 输出完全一致；不支持 COI 的环境会自动降级为单线程 1T WASM。生产及游戏内嵌请使用<a href=\"https://github.com/Untitled-Story/KotoLite\" target=\"_blank\" rel=\"noopener\">原生 ONNX Runtime</a>。",
    modalTitle: "提示：当前是浏览器 WASM 演示版",
    modalBody: "浏览器 WASM 缺少原生整数点积指令（<code>SDOT</code> / <code>AVX2</code> / <code>VNNI</code>）且有线程同步开销，速度约为<strong>原生 ONNX Runtime 的 1/4</strong>，手机端会明显偏慢。",
    modalStatM5: "<strong>Apple M5 (4T):</strong> WASM RTF 0.49 vs 原生 <strong>RTF 0.113</strong>",
    modalStatPhone: "<strong>手机实测 (骁龙 8 Elite):</strong> 3.1s 音频 → 推理 4.19s（RTF ≈ 1.35）",
    modalStatDl: "<strong>首次加载:</strong> 约 80 MB（模型 73 MiB + 词典 6.4 MB，写入缓存）",
    modalSub: "音质、44.1 kHz 输出与音素输入均与原生版一致；手机流量或只想快速对比听感，建议直接去主站试听室。",
    modalDontShow: "不再提示",
    modalContinue: "继续体验",
    modalListen: "去试听室",
    footNote: "底座 <code>G_0_lite</code> 仅使用青空文庫（CC-BY-4.0）与日文 Wikipedia（CC-BY-SA-3.0）蒸馏。演示声线源自 JVNV（CC BY-SA 4.0，156 条）。G2P：<code>@hdae/yomi</code>（MIT），词典：NAIST-JDic（BSD）。协议：<strong>AGPL-3.0</strong>。",
    isoYes: "多线程 WASM：已开启",
    isoNo: "单线程 WASM（未启用 COI）",
    cached: "缓存",
  },
};

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

let lang = localStorage.getItem("kotolite_lang") || "ja";
if (!I18N[lang]) lang = "ja";

let worker = null;
let workerThreads = null;
let ready = false;
let lastBlobUrl = null;
let pendingCustom = null;

function t(k) { return I18N[lang][k] ?? I18N.en[k] ?? k; }

function applyI18n() {
  document.documentElement.lang = lang;
  $$("[data-i18n]").forEach((el) => {
    const k = el.dataset.i18n;
    if (k === "lead" || k === "footNote" || k === "perfBody" || k === "modalBody" || k.startsWith("modalStat")) el.innerHTML = t(k);
    else el.textContent = t(k);
  });
  $$(".lang-btn").forEach((b) => b.classList.toggle("active", b.dataset.lang === lang));
  renderPresets();
  updateEnv();
  if (ready) $("#loadBtn").textContent = t("reloadBtn");
}

function renderPresets() {
  const row = $("#presetRow");
  row.innerHTML = "";
  PRESETS[lang].forEach(([lbl, txt]) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "preset-btn";
    b.textContent = lbl;
    b.addEventListener("click", () => { $("#textInput").value = txt; });
    row.appendChild(b);
  });
}

function updateEnv() {
  const iso = window.crossOriginIsolated;
  const isoEl = $("#envIsolation");
  isoEl.textContent = iso ? t("isoYes") : t("isoNo");
  isoEl.classList.toggle("ok", iso);
  $("#envCores").textContent = `CPU: ${navigator.hardwareConcurrency ?? "?"} cores`;
  if (!iso) {
    $("#threadsSelect").value = "1";
    for (const opt of $("#threadsSelect").options) {
      if (Number(opt.value) > 1) opt.disabled = true;
    }
  }
}

function setStatus(msg, isErr = false) {
  const box = $("#statusBox");
  box.textContent = msg;
  box.classList.toggle("is-err", isErr);
}

function getWorker(threads) {
  if (worker && workerThreads === threads) return worker;
  worker?.terminate();
  worker = new Worker(new URL("./tts.worker.js", import.meta.url), { type: "module" });
  workerThreads = threads;

  worker.addEventListener("message", (e) => {
    const msg = e.data;
    if (msg.type === "status") {
      setStatus(t(msg.key));
    } else if (msg.type === "progress") {
      const fill = msg.target === "dict" ? $("#dictProgFill") : $("#modelProgFill");
      const label = msg.target === "dict" ? $("#dictProgText") : $("#modelProgText");
      fill.style.width = `${msg.pct}%`;
      if (msg.cached) {
        label.textContent = `100% (${t("cached")})`;
      } else if (msg.total) {
        label.textContent = `${msg.pct}% (${(msg.loaded / 1048576).toFixed(1)} / ${(msg.total / 1048576).toFixed(1)} MB)`;
      } else {
        label.textContent = `${msg.pct}%`;
      }
    } else if (msg.type === "ready") {
      ready = true;
      $("#loadBtn").disabled = false;
      $("#loadBtn").textContent = t("reloadBtn");
      $("#synthBtn").disabled = false;
      const sel = $("#styleSelect");
      if (sel.options.length !== msg.styleCount) {
        sel.innerHTML = "";
        for (let i = 0; i < msg.styleCount; i++) {
          const o = document.createElement("option");
          o.value = String(i);
          o.textContent = `style_${i}`;
          sel.appendChild(o);
        }
      }
      setStatus(t("readyMsg")(msg.modelName, msg.modelSizeBytes, msg.setupMs, msg.wasmThreads));
    } else if (msg.type === "audio") {
      if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
      const blob = encodeWavPCM16(msg.samples, msg.sampleRate);
      lastBlobUrl = URL.createObjectURL(blob);
      const player = $("#audioPlayer");
      player.src = lastBlobUrl;
      player.play().catch(() => {});
      const dl = $("#downloadLink");
      dl.href = lastBlobUrl;
      dl.classList.remove("disabled");

      const dur = msg.samples.length / msg.sampleRate;
      const rtf = (msg.inferMs / 1000) / Math.max(dur, 1e-6);
      setStatus(t("synthDone")({ ...msg, dur, rtf }));

      $("#g2pBox").hidden = false;
      $("#g2pText").textContent = `${msg.kanaPreview}\n[${msg.phonesPreview}]`;

      $("#synthBtn").disabled = false;
      $("#synthBtn").textContent = t("synthBtn");
    } else if (msg.type === "error") {
      setStatus(`Error: ${msg.message}`, true);
      $("#loadBtn").disabled = false;
      $("#synthBtn").disabled = !ready;
      $("#synthBtn").textContent = t("synthBtn");
    }
  });

  worker.addEventListener("error", (err) => {
    setStatus(`Worker error: ${err.message}`, true);
    $("#loadBtn").disabled = false;
    $("#synthBtn").disabled = !ready;
    $("#synthBtn").textContent = t("synthBtn");
  });

  return worker;
}

function startLoad(customModelBuffer = null, customModelName = null) {
  const threads = Number($("#threadsSelect").value);
  $("#progressGroup").hidden = false;
  $("#loadBtn").disabled = true;
  $("#synthBtn").disabled = true;
  pendingCustom = customModelBuffer ? { buf: customModelBuffer.slice(0), name: customModelName } : null;
  const w = getWorker(threads);
  if (customModelBuffer) {
    w.postMessage({ type: "load", threads, customModelBuffer, customModelName }, [customModelBuffer]);
  } else {
    w.postMessage({ type: "load", threads });
  }
}

$("#loadBtn").addEventListener("click", () => startLoad());

$("#onnxFileInput").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const buf = await file.arrayBuffer();
  startLoad(buf, file.name);
  e.target.value = "";
});

$("#threadsSelect").addEventListener("change", () => {
  if (!ready) return;
  const bufCopy = pendingCustom ? pendingCustom.buf.slice(0) : null;
  ready = false;
  startLoad(bufCopy, pendingCustom?.name ?? null);
});

$("#synthBtn").addEventListener("click", () => {
  const text = $("#textInput").value.trim();
  if (!text) return;
  const threads = Number($("#threadsSelect").value);
  $("#synthBtn").disabled = true;
  $("#synthBtn").textContent = t("synthBusy");
  getWorker(threads).postMessage({
    type: "synth",
    text,
    styleIdx: Number($("#styleSelect").value),
    sdpRatio: Number($("#sdpRange").value),
    noiseScale: Number($("#nsRange").value),
    noiseScaleW: Number($("#nswRange").value),
    lengthScale: Number($("#lenRange").value),
    threads,
  });
});

for (const [id, outId] of [["sdpRange", "sdpVal"], ["nsRange", "nsVal"], ["nswRange", "nswVal"], ["lenRange", "lenVal"]]) {
  const el = document.getElementById(id);
  const out = document.getElementById(outId);
  el.addEventListener("input", () => { out.textContent = Number(el.value).toFixed(2); });
}

$$(".lang-btn").forEach((b) => {
  b.addEventListener("click", () => {
    lang = b.dataset.lang;
    localStorage.setItem("kotolite_lang", lang);
    applyI18n();
  });
});

applyI18n();

// Show honest WASM speed disclaimer modal on entry unless dismissed permanently.
const wasmModal = $("#wasmModal");
const dismissKey = "kotolite_wasm_warn_dismissed";
const closeWasmModal = () => {
  if ($("#modalDontShow").checked) {
    localStorage.setItem(dismissKey, "1");
  }
  wasmModal.hidden = true;
};
if (!localStorage.getItem(dismissKey)) {
  wasmModal.hidden = false;
  $("#modalContinue").focus();
}
$("#modalContinue").addEventListener("click", closeWasmModal);
wasmModal.addEventListener("click", (e) => {
  if (e.target === wasmModal) closeWasmModal();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !wasmModal.hidden) closeWasmModal();
});
