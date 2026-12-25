import { createReadStream, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { defineConfig } from 'vite';

const LOCAL_MODEL_DIR = process.env.KOTOLITE_MODEL_DIR
  ?? '/Users/guangchen/.gemini/antigravity/scratch/pjsk-tts-lab/runs/jvnv_bench_20261225/onnx_local';
const LOCAL_VOCAB = process.env.KOTOLITE_VOCAB_PATH
  ?? '/Users/guangchen/.gemini/antigravity/scratch/pjsk-tts-lab/runs/kotolite_g0_lite_v3_final_5090/char_vocab.json';

function localModelsMiddleware() {
  const routes = {
    '/local-models/F1_tiered.onnx': resolve(LOCAL_MODEL_DIR, 'F1_tiered.onnx'),
    '/local-models/F1_anchors.npy': resolve(LOCAL_MODEL_DIR, 'F1_anchors.npy'),
    '/local-models/char_vocab.json': resolve(LOCAL_VOCAB),
  };
  return {
    name: 'kotolite-local-models',
    configureServer(server) {
      for (const [route, fp] of Object.entries(routes)) {
        server.middlewares.use(route, (req, res, next) => {
          if (req.method !== 'GET' && req.method !== 'HEAD') {
            res.statusCode = 405;
            res.end();
            return;
          }
          try {
            const st = statSync(fp);
            res.statusCode = 200;
            res.setHeader('Content-Type', fp.endsWith('.json') ? 'application/json' : 'application/octet-stream');
            res.setHeader('Content-Length', st.size);
            res.setHeader('Cache-Control', 'no-store');
            if (req.method === 'HEAD') {
              res.end();
              return;
            }
            createReadStream(fp).on('error', next).pipe(res);
          } catch (err) {
            res.statusCode = 404;
            res.end(String(err.message));
          }
        });
      }
    },
  };
}

export default defineConfig({
  base: '/inference/',
  plugins: [localModelsMiddleware()],
  build: {
    outDir: resolve(import.meta.dirname, '../docs/inference'),
    emptyOutDir: true,
    target: 'es2022',
  },
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  server: {
    host: '127.0.0.1',
    port: 4174,
    strictPort: true,
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
  },
});
