import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import mjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.mjs?url";
import { getDictionary } from "@jsr/hdae__yomi/loader";
import { textToKotoLiteInputs } from "./g2p.js";
import { fetchWithCache, parseNpyFloat32 } from "./utils.js";

ort.env.wasm.wasmPaths = { wasm: wasmUrl, mjs: mjsUrl };

let dict = null;
let charVocab = null;
let anchors = null; // { shape: [K, 256], data: Float32Array }
let modelBuffer = null;
let session = null;
let sessionThreads = null;
let modelName = "F1_tiered.onnx";

function getRemoteBaseUrl() {
  // Use Vite dev middleware when running locally on localhost:4174, HF otherwise.
  if (self.location.hostname === "127.0.0.1" || self.location.hostname === "localhost") {
    return `${self.location.origin}/local-models`;
  }
  return "https://huggingface.co/Untitled-Story/KotoLite-JVNV-F1-ONNX/resolve/main";
}

async function ensureSession(threads) {
  if (session && sessionThreads === threads) return;
  if (session) {
    try {
      await session.release?.();
    } catch {
      // Ignore release errors
    }
    session = null;
  }
  ort.env.wasm.numThreads = threads;
  session = await ort.InferenceSession.create(modelBuffer, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  sessionThreads = threads;
}

async function loadAssets({ threads, customModelBuffer, customModelName }) {
  const base = getRemoteBaseUrl();
  self.postMessage({ type: "status", key: "loadingDict" });

  if (!dict) {
    dict = await getDictionary({
      onProgress: (p) => {
        const pct = p.total ? Math.min(100, Math.round((p.loaded / p.total) * 100)) : 50;
        self.postMessage({ type: "progress", target: "dict", pct, loaded: p.loaded, total: p.total, cached: false });
      },
    });
    self.postMessage({ type: "progress", target: "dict", pct: 100, cached: true });
  }

  if (!charVocab) {
    const vBuf = await fetchWithCache(`${base}/char_vocab.json`);
    charVocab = JSON.parse(new TextDecoder("utf-8").decode(vBuf));
  }

  if (!anchors) {
    const aBuf = await fetchWithCache(`${base}/F1_anchors.npy`);
    anchors = parseNpyFloat32(aBuf);
  }

  if (customModelBuffer) {
    modelBuffer = new Uint8Array(customModelBuffer);
    modelName = customModelName || "custom.onnx";
    self.postMessage({ type: "progress", target: "model", pct: 100, loaded: modelBuffer.byteLength, total: modelBuffer.byteLength, cached: false });
    session = null;
  } else if (!modelBuffer) {
    self.postMessage({ type: "status", key: "loadingModel" });
    const mBuf = await fetchWithCache(`${base}/F1_tiered.onnx`, (p) => {
      const pct = p.total ? Math.min(100, Math.round((p.loaded / p.total) * 100)) : 0;
      self.postMessage({ type: "progress", target: "model", pct, loaded: p.loaded, total: p.total, cached: p.cached });
    });
    modelBuffer = new Uint8Array(mBuf);
    modelName = "F1_tiered.onnx";
    self.postMessage({ type: "progress", target: "model", pct: 100, loaded: modelBuffer.byteLength, total: modelBuffer.byteLength, cached: false });
  }

  self.postMessage({ type: "status", key: "initializingOrt" });
  const t0 = performance.now();
  await ensureSession(threads);
  const setupMs = performance.now() - t0;

  self.postMessage({
    type: "ready",
    modelName,
    modelSizeBytes: modelBuffer.byteLength,
    styleCount: anchors.shape[0],
    setupMs,
    wasmThreads: ort.env.wasm.numThreads,
  });
}

async function synthesize({ text, styleIdx, sdpRatio, noiseScale, noiseScaleW, lengthScale, threads }) {
  if (!dict || !charVocab || !anchors || !modelBuffer) {
    throw new Error("Assets are not loaded yet.");
  }
  await ensureSession(threads);

  const tG2p = performance.now();
  const g2p = textToKotoLiteInputs(dict, text, charVocab);
  const g2pMs = performance.now() - tG2p;

  const seqLen = g2p.x.length;
  const kCount = anchors.shape[0];
  const dim = anchors.shape[1];
  const idx = Math.max(0, Math.min(styleIdx, kCount - 1));
  const styleVec = anchors.data.slice(idx * dim, (idx + 1) * dim);

  const feeds = {
    x: new ort.Tensor("int64", BigInt64Array.from(g2p.x, BigInt), [1, seqLen]),
    x_lengths: new ort.Tensor("int64", new BigInt64Array([BigInt(seqLen)]), [1]),
    tone: new ort.Tensor("int64", BigInt64Array.from(g2p.tone, BigInt), [1, seqLen]),
    char_ids: new ort.Tensor("int64", BigInt64Array.from(g2p.charIds, BigInt), [1, seqLen]),
    sid: new ort.Tensor("int64", new BigInt64Array([0n]), [1]),
    style_vec: new ort.Tensor("float32", styleVec, [1, dim]),
    sdp_ratio: new ort.Tensor("float32", new Float32Array([sdpRatio]), [1]),
    noise_scale: new ort.Tensor("float32", new Float32Array([noiseScale]), [1]),
    noise_scale_w: new ort.Tensor("float32", new Float32Array([noiseScaleW]), [1]),
    length_scale: new ort.Tensor("float32", new Float32Array([lengthScale]), [1]),
  };

  const t0 = performance.now();
  const out = await session.run(feeds);
  const inferMs = performance.now() - t0;

  const audioTensor = out.audio;
  if (!audioTensor) throw new Error(`Missing "audio" output. Got: ${Object.keys(out).join(", ")}`);
  const audioData = new Float32Array(audioTensor.data);

  self.postMessage(
    {
      type: "audio",
      samples: audioData,
      sampleRate: 44100,
      g2pMs,
      inferMs,
      seqLen,
      wasmThreads: ort.env.wasm.numThreads,
      modelName,
      kanaPreview: g2p.kanaPreview,
      phonesPreview: g2p.phonesPreview,
    },
    [audioData.buffer]
  );
}

self.addEventListener("message", async (e) => {
  const msg = e.data;
  try {
    if (msg.type === "load") {
      await loadAssets(msg);
    } else if (msg.type === "synth") {
      await synthesize(msg);
    }
  } catch (err) {
    self.postMessage({ type: "error", message: err?.message ?? String(err) });
  }
});
