"""
Reproducible ONNX Runtime CPU benchmark + ORT Profiler module breakdown for KotoLite.

Measures:
  - Model size (MB)
  - Median / P95 inference latency (ms), generated audio duration (s), and RTF
    across fixed Short / Medium / Long Japanese sentences at 1-thread & 4-thread CPU
  - Peak RSS (MB)
  - ORT Profiler per-module latency breakdown (`context_net`, `enc_p`, `dp/sdp`, `flow`, `dec`)
"""
import argparse
import json
import os
import resource
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

from kotolite.inference import KotoLiteEngine
from kotolite.vendor import ensure_sbv2_path
from kotolite.vocab import expand_char_ids, load_char_vocab

BENCH_SENTENCES = {
    "short": "おはよう！今日もいい天気だね。",
    "medium": "今日は本当にいい天気だね！みんなで一緒に新しい曲の練習を頑張ろう！",
    "long": (
        "季節の変わり目は少し肌寒いけれど、放課後にみんなで集まって練習していると、"
        "不思議と心がぽかぽかしてくるんだよね。さあ、今日も全力でいこう！"
    ),
}


def _intersperse(lst: list[int], item: int) -> list[int]:
    result = [item] * (len(lst) * 2 + 1)
    result[1::2] = lst
    return result


def g2p_sentence(text: str, char_vocab: dict[str, int], add_blank: bool = True):
    from style_bert_vits2.constants import Languages
    from style_bert_vits2.nlp import clean_text, cleaned_text_to_sequence

    norm_text, phones, tones, word2ph = clean_text(text, Languages.JP, use_jp_extra=True)
    ph, tn, _ = cleaned_text_to_sequence(phones, tones, Languages.JP)
    c_ids = expand_char_ids(norm_text, list(word2ph), char_vocab, add_blank=add_blank)
    if add_blank:
        ph = _intersperse(ph, 0)
        tn = _intersperse(tn, 0)
    return ph, tn, c_ids


def classify_node(name: str) -> str:
    if "/context_net/" in name:
        return "context_net"
    if "/enc_p/" in name:
        return "enc_p"
    if "/sdp/" in name or "/dp/" in name:
        return "dp+sdp"
    if "/flow/" in name:
        return "flow"
    if "/dec/" in name or "KotoCastFP16_" in name:
        return "dec"
    return "other"


def profile_modules(
    onnx_path: Path,
    feed: dict[str, np.ndarray],
    num_threads: int = 4,
) -> dict[str, float]:
    with tempfile.TemporaryDirectory() as tmp:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(tmp) / "ort_prof")
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        # Warmup once, then profile one clean run
        sess.run(None, feed)
        prof_path = sess.end_profiling()

        # Run a dedicated single-run profile to avoid counting warmup
        opts2 = ort.SessionOptions()
        opts2.intra_op_num_threads = num_threads
        opts2.enable_profiling = True
        opts2.profile_file_prefix = str(Path(tmp) / "ort_prof_clean")
        sess2 = ort.InferenceSession(str(onnx_path), sess_options=opts2, providers=["CPUExecutionProvider"])
        # Warmup via first run, record events after first model_run
        sess2.run(None, feed)
        sess2.run(None, feed)
        prof_path2 = sess2.end_profiling()
        events = json.loads(Path(prof_path2).read_text(encoding="utf-8"))

    # Find timestamp of second model_run start so warmup ops are excluded
    run_starts = [e["ts"] for e in events if e.get("name") == "model_run"]
    cutoff = run_starts[-1] if len(run_starts) >= 2 else 0

    totals_us: dict[str, float] = defaultdict(float)
    for e in events:
        if e.get("cat") != "Node" or e.get("ts", 0) < cutoff:
            continue
        mod = classify_node(e.get("name", ""))
        totals_us[mod] += float(e.get("dur", 0.0))

    total_ms = sum(totals_us.values()) / 1000.0
    return {
        k: round(v / 1000.0, 2)
        for k, v in sorted(totals_us.items(), key=lambda kv: -kv[1])
    } | {"total_node_ms": round(total_ms, 2)}


def get_peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes
    if sys.platform == "darwin":
        return round(rss / (1024 * 1024), 1)
    return round(rss / 1024.0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark KotoLite ONNX model on CPU with ORT Profiler.")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to KotoLite .onnx file")
    parser.add_argument("--style-vectors", type=Path, required=True, help="Path to style_vectors.npy or emotion_anchors.npz")
    parser.add_argument("--char-vocab", type=Path, required=True, help="Path to char_vocab.json")
    parser.add_argument("--sbv2-dir", type=Path, default=None, help="Optional Style-Bert-VITS2 repo override (defaults to bundled kotolite/vendor/sbv2)")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4], help="CPU thread counts to test")
    parser.add_argument("--runs", type=int, default=7, help="Timed runs per sentence")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup runs per sentence")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    ensure_sbv2_path(args.sbv2_dir)
    char_vocab = load_char_vocab(args.char_vocab)
    encoded = {name: g2p_sentence(txt, char_vocab) for name, txt in BENCH_SENTENCES.items()}

    results = {
        "model": str(args.onnx.name),
        "size_mb": round(args.onnx.stat().st_size / (1024 * 1024), 1),
        "threads": {},
    }

    for n_thr in args.threads:
        engine = KotoLiteEngine(
            onnx_path=args.onnx,
            style_vectors_path=args.style_vectors,
            char_vocab_path=args.char_vocab,
            num_threads=n_thr,
        )
        thr_res = {}
        for name, (ph, tn, c_ids) in encoded.items():
            for _ in range(args.warmup):
                engine.synthesize_from_ids(ph, tn, char_ids=c_ids)

            lat_ms = []
            audio_sec = 0.0
            for _ in range(args.runs):
                t0 = time.perf_counter()
                wav = engine.synthesize_from_ids(ph, tn, char_ids=c_ids)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                audio_sec = len(wav) / 44100.0

            med = float(np.median(lat_ms))
            p95 = float(np.percentile(lat_ms, 95))
            thr_res[name] = {
                "tokens": len(ph),
                "audio_sec": round(audio_sec, 2),
                "median_ms": round(med, 1),
                "p95_ms": round(p95, 1),
                "rtf": round((med / 1000.0) / max(audio_sec, 1e-6), 4),
            }

        # Profile medium sentence
        ph_m, tn_m, c_m = encoded["medium"]
        sv = engine.get_style_vector(0)
        med_feed = {
            "x": np.array([ph_m], dtype=np.int64),
            "x_lengths": np.array([len(ph_m)], dtype=np.int64),
            "tone": np.array([tn_m], dtype=np.int64),
            "char_ids": np.array([c_m], dtype=np.int64),
            "sid": np.array([0], dtype=np.int64),
            "style_vec": sv,
            "sdp_ratio": np.array([0.2], dtype=np.float32),
            "noise_scale": np.array([0.5], dtype=np.float32),
            "noise_scale_w": np.array([0.8], dtype=np.float32),
            "length_scale": np.array([1.0], dtype=np.float32),
        }
        thr_res["module_profile_medium_ms"] = profile_modules(args.onnx, med_feed, num_threads=n_thr)
        results["threads"][str(n_thr)] = thr_res

    results["peak_rss_mb"] = get_peak_rss_mb()
    out_str = json.dumps(results, indent=2, ensure_ascii=False)
    print(out_str)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(out_str, encoding="utf-8")


if __name__ == "__main__":
    main()
