const MODEL_CACHE_NAME = "kotolite-models-v1";

/**
 * Fetch binary asset with Cache API persistence and streaming byte progress.
 * Falls back cleanly to plain fetch if Cache API is unavailable.
 */
export async function fetchWithCache(url, onProgress, cacheKey = url) {
  let cache = null;
  if (typeof caches !== "undefined") {
    try {
      cache = await caches.open(MODEL_CACHE_NAME);
      const hit = await cache.match(cacheKey);
      if (hit) {
        const buf = await hit.arrayBuffer();
        onProgress?.({ loaded: buf.byteLength, total: buf.byteLength, cached: true });
        return buf;
      }
    } catch {
      cache = null;
    }
  }

  const res = await fetch(url, { mode: "cors" });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} loading ${url}`);
  }

  const totalHeader = Number(res.headers.get("content-length") || 0);
  if (!res.body || typeof res.body.getReader !== "function") {
    const buf = await res.arrayBuffer();
    if (cache) {
      try {
        await cache.put(cacheKey, new Response(buf, { headers: { "Content-Type": "application/octet-stream" } }));
      } catch {
        // Ignore quota errors
      }
    }
    onProgress?.({ loaded: buf.byteLength, total: totalHeader || buf.byteLength, cached: false });
    return buf;
  }

  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress?.({ loaded, total: totalHeader, cached: false });
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }

  if (cache) {
    try {
      await cache.put(
        cacheKey,
        new Response(merged.buffer, {
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(merged.byteLength),
          },
        })
      );
    } catch {
      // Ignore quota errors (e.g. private browsing)
    }
  }

  return merged.buffer;
}

/**
 * Minimal NumPy .npy v1/v2 parser for float32 1D/2D arrays (e.g. F1_anchors.npy [5, 256]).
 */
export function parseNpyFloat32(buffer) {
  const bytes = new Uint8Array(buffer);
  if (bytes[0] !== 0x93 || bytes[1] !== 0x4e || bytes[2] !== 0x55 || bytes[3] !== 0x4d) {
    throw new Error("Invalid .npy magic header");
  }
  const major = bytes[6];
  const view = new DataView(buffer);
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const dataOffset = (major === 1 ? 10 : 12) + headerLen;
  const headerText = new TextDecoder("ascii").decode(bytes.subarray(major === 1 ? 10 : 12, dataOffset));

  const shapeMatch = headerText.match(/'shape':\s*\(([^)]*)\)/);
  if (!shapeMatch) throw new Error(`Could not parse .npy shape: ${headerText}`);
  const dims = shapeMatch[1]
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .map(Number);

  const descrMatch = headerText.match(/'descr':\s*'([^']+)'/);
  if (!descrMatch || !descrMatch[1].includes("f4")) {
    throw new Error(`Expected float32 (<f4) .npy, got ${descrMatch?.[1] ?? "unknown"}`);
  }

  const rawSlice = buffer.slice(dataOffset);
  const data = new Float32Array(rawSlice);
  const shape = dims.length === 1 ? [1, dims[0]] : dims;
  return { shape, data };
}

/**
 * Encode mono float32 waveform [-1, 1] into a 16-bit PCM WAV Blob.
 */
export function encodeWavPCM16(samples, sampleRate = 44100) {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + n * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, n * 2, true);

  let off = 44;
  for (let i = 0; i < n; i++) {
    const s = Math.max(-0.999, Math.min(0.999, samples[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}
