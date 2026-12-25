"""Minimal Gradio inference WebUI for KotoLite ONNX models.

Runs pure CPU ONNX inference using the bundled Japanese G2P frontend
(`kotolite/vendor/sbv2/`) — zero torch, zero transformers, zero DeBERTa,
and no external Style-Bert-VITS2 repository required.

Usage:
    pip install -r webui/requirements.txt
    python webui/app.py \
        --models-dir /path/to/onnx_models \
        --char-vocab /path/to/char_vocab.json
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 44100

PRESET_SENTENCES = {
    "挨拶・会話": "こんにちは！今日はとてもいい天気ですね。一緒にお散歩でもしませんか？",
    "長文・抑揚": "夜明け前の静かな街並みを歩きながら、これからの計画についてゆっくりと考えてみることにした。",
    "漢字・数字": "2026年12月25日、午前9時30分から会議室Aにて最終レビューを実施します。",
}


def _load_vocab_module():
    """Load kotolite/vocab.py directly to avoid triggering kotolite/__init__.py (torch)."""
    vocab_path = REPO_ROOT / "kotolite" / "vocab.py"
    spec = importlib.util.spec_from_file_location("kotolite_vocab_standalone", vocab_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_VOCAB = _load_vocab_module()


def _ensure_vendor_path(sbv2_dir: Path | None = None) -> Path:
    target = sbv2_dir.resolve() if sbv2_dir is not None else (REPO_ROOT / "kotolite" / "vendor" / "sbv2")
    s = str(target)
    if s not in sys.path:
        sys.path.insert(0, s)
    return target


def load_style_matrix(path: Path) -> tuple[np.ndarray, list[str]]:
    """Load style vectors from .npy ([K, 256] or [256]) or .npz (emotion_anchors)."""
    if path.suffix.lower() == ".npz":
        data = np.load(str(path), allow_pickle=False)
        mats, labels = [], []
        for k in data.files:
            arr = np.asarray(data[k], dtype=np.float32)
            if arr.ndim == 1:
                mats.append(arr)
                labels.append(k)
            else:
                for i in range(arr.shape[0]):
                    mats.append(arr[i])
                    labels.append(f"{k}_{i}")
        return np.stack(mats, axis=0), labels

    arr = np.load(str(path), allow_pickle=False).astype(np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Unsupported style vector shape: {arr.shape}")
    return arr, [f"style_{i}" for i in range(arr.shape[0])]


def find_matching_style_file(onnx_path: Path) -> Path | None:
    """Best-effort lookup for a sibling style vector file next to an .onnx model."""
    stem = onnx_path.stem
    prefix = stem.split("_")[0]
    parent = onnx_path.parent
    for name in (
        f"{stem}_anchors.npy",
        f"{stem}.npy",
        f"{prefix}_anchors.npy",
        f"{prefix}_style_vectors.npy",
        "anchors.npy",
        "style_vectors.npy",
        "emotion_anchors.npz",
    ):
        cand = parent / name
        if cand.exists():
            return cand
    return None


def discover_models(models_dir: Path | None, explicit_onnx: Path | None) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if explicit_onnx is not None and explicit_onnx.exists():
        found[explicit_onnx.name] = explicit_onnx.resolve()
    if models_dir is not None and models_dir.exists():
        for p in sorted(models_dir.rglob("*.onnx")):
            if p.name.endswith(".fp32.onnx"):
                continue
            found[str(p.relative_to(models_dir))] = p.resolve()
    return found


class KotoLiteEngine:
    def __init__(self, sbv2_dir: Path | None = None):
        _ensure_vendor_path(sbv2_dir)
        self._sess: ort.InferenceSession | None = None
        self._sess_key: tuple[str, int] | None = None
        self._vocab: dict[str, int] | None = None
        self._vocab_path: str | None = None
        self._styles: np.ndarray | None = None
        self._style_labels: list[str] = []
        self._style_path: str | None = None

    def get_session(self, onnx_path: Path, threads: int) -> ort.InferenceSession:
        key = (str(onnx_path.resolve()), int(threads))
        if self._sess is None or self._sess_key != key:
            so = ort.SessionOptions()
            so.intra_op_num_threads = int(threads)
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(
                str(onnx_path),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
            self._sess_key = key
        return self._sess

    def get_vocab(self, vocab_path: Path) -> dict[str, int]:
        vp = str(vocab_path.resolve())
        if self._vocab is None or self._vocab_path != vp:
            self._vocab = _VOCAB.load_char_vocab(vocab_path)
            self._vocab_path = vp
        return self._vocab

    def get_styles(self, style_path: Path) -> tuple[np.ndarray, list[str]]:
        sp = str(style_path.resolve())
        if self._styles is None or self._style_path != sp:
            self._styles, self._style_labels = load_style_matrix(style_path)
            self._style_path = sp
        return self._styles, self._style_labels

    def synthesize(
        self,
        text: str,
        onnx_path: Path,
        style_path: Path,
        vocab_path: Path,
        style_index: int = 0,
        sdp_ratio: float = 0.2,
        noise_scale: float = 0.5,
        noise_scale_w: float = 0.8,
        length_scale: float = 1.0,
        threads: int = 4,
    ) -> tuple[tuple[int, np.ndarray], str]:
        from style_bert_vits2.constants import Languages
        from style_bert_vits2.nlp import clean_text, cleaned_text_to_sequence

        text = text.strip()
        if not text:
            raise ValueError("テキストを入力してください。")

        vocab = self.get_vocab(vocab_path)
        styles, _ = self.get_styles(style_path)
        idx = max(0, min(int(style_index), styles.shape[0] - 1))
        style_vec = styles[idx : idx + 1].astype(np.float32)

        t_g2p = time.perf_counter()
        norm_text, phones, tones, word2ph = clean_text(text, Languages.JP, use_jp_extra=True)
        ph, tn, _ = cleaned_text_to_sequence(phones, tones, Languages.JP)
        ch = _VOCAB.expand_char_ids(norm_text, list(word2ph), vocab, add_blank=True)
        ph = _VOCAB.intersperse(ph, 0)
        tn = _VOCAB.intersperse(tn, 0)
        g2p_ms = (time.perf_counter() - t_g2p) * 1000.0

        feed: dict[str, Any] = {
            "x": np.asarray([ph], dtype=np.int64),
            "x_lengths": np.asarray([len(ph)], dtype=np.int64),
            "tone": np.asarray([tn], dtype=np.int64),
            "char_ids": np.asarray([ch], dtype=np.int64),
            "sid": np.asarray([0], dtype=np.int64),
            "style_vec": style_vec,
            "sdp_ratio": np.asarray([float(sdp_ratio)], dtype=np.float32),
            "noise_scale": np.asarray([float(noise_scale)], dtype=np.float32),
            "noise_scale_w": np.asarray([float(noise_scale_w)], dtype=np.float32),
            "length_scale": np.asarray([float(length_scale)], dtype=np.float32),
        }

        sess = self.get_session(onnx_path, threads=threads)
        t0 = time.perf_counter()
        audio = sess.run(["audio"], feed)[0].reshape(-1).astype(np.float32)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        audio = np.clip(audio, -0.999, 0.999)
        dur_s = max(len(audio) / SAMPLE_RATE, 1e-6)
        rtf = (infer_ms / 1000.0) / dur_s
        size_mib = onnx_path.stat().st_size / (1024 ** 2)
        status = (
            f"{onnx_path.name} ({size_mib:.2f} MiB) | {SAMPLE_RATE / 1000:.1f} kHz | "
            f"音声長: {dur_s:.2f}s | G2P: {g2p_ms:.1f} ms | 推論: {infer_ms:.1f} ms | "
            f"RTF: {rtf:.4f} | 音素列長: {len(ph)}"
        )
        return (SAMPLE_RATE, audio), status


def build_ui(
    engine: KotoLiteEngine,
    models: dict[str, Path],
    default_style: Path | None,
    default_vocab: Path | None,
    default_threads: int,
) -> gr.Blocks:
    model_names = list(models.keys())
    initial_model = model_names[0] if model_names else None

    def _resolve_style_choices(model_label: str | None, uploaded_style: str | None):
        sp = Path(uploaded_style) if uploaded_style else None
        if sp is None and model_label and model_label in models:
            sp = find_matching_style_file(models[model_label])
        if sp is None:
            sp = default_style
        if sp is None or not sp.exists():
            return gr.update(choices=[], value=None), None
        _, labels = engine.get_styles(sp)
        return gr.update(choices=labels, value=labels[0]), str(sp)

    init_style_labels: list[str] = []
    init_style_path: str | None = None
    if initial_model:
        auto_sp = find_matching_style_file(models[initial_model]) or default_style
        if auto_sp and auto_sp.exists():
            _, init_style_labels = engine.get_styles(auto_sp)
            init_style_path = str(auto_sp)
    elif default_style and default_style.exists():
        _, init_style_labels = engine.get_styles(default_style)
        init_style_path = str(default_style)

    def _on_generate(
        text: str,
        model_label: str | None,
        style_label: str | None,
        uploaded_onnx: str | None,
        uploaded_style: str | None,
        uploaded_vocab: str | None,
        resolved_style_path: str | None,
        sdp_ratio: float,
        noise_scale: float,
        noise_scale_w: float,
        length_scale: float,
        threads: int,
    ):
        try:
            if uploaded_onnx:
                onnx_p = Path(uploaded_onnx)
            elif model_label and model_label in models:
                onnx_p = models[model_label]
            else:
                raise ValueError("ONNX モデルを選択するかアップロードしてください。")

            if uploaded_style:
                style_p = Path(uploaded_style)
            elif resolved_style_path:
                style_p = Path(resolved_style_path)
            else:
                auto = find_matching_style_file(onnx_p) or default_style
                if auto is None:
                    raise ValueError("スタイルベクトル (.npy / .npz) を指定してください。")
                style_p = auto

            if uploaded_vocab:
                vocab_p = Path(uploaded_vocab)
            elif default_vocab is not None and default_vocab.exists():
                vocab_p = default_vocab
            else:
                cand = onnx_p.parent / "char_vocab.json"
                if cand.exists():
                    vocab_p = cand
                else:
                    raise ValueError("char_vocab.json を指定してください。")

            _, labels = engine.get_styles(style_p)
            style_idx = labels.index(style_label) if style_label in labels else 0
            return engine.synthesize(
                text=text,
                onnx_path=onnx_p,
                style_path=style_p,
                vocab_path=vocab_p,
                style_index=style_idx,
                sdp_ratio=sdp_ratio,
                noise_scale=noise_scale,
                noise_scale_w=noise_scale_w,
                length_scale=length_scale,
                threads=int(threads),
            )
        except Exception as e:
            return None, f"エラー: {e}"

    with gr.Blocks(title="KotoLite") as demo:
        gr.Markdown(
            "# KotoLite\n"
            "単一ファイル ONNX・BERT 不要・44.1 kHz 日本語音声合成（CPU / ONNX Runtime）"
        )
        style_path_state = gr.State(value=init_style_path)

        with gr.Row():
            with gr.Column(scale=3):
                model_dd = gr.Dropdown(
                    label="モデル（.onnx）",
                    choices=model_names,
                    value=initial_model,
                    interactive=True,
                )
                text_in = gr.Textbox(
                    label="入力テキスト（日本語）",
                    value=PRESET_SENTENCES["挨拶・会話"],
                    lines=3,
                    placeholder="日本語テキストを入力...",
                )
                with gr.Row():
                    for btn_label, preset_text in PRESET_SENTENCES.items():
                        b = gr.Button(btn_label, size="sm")
                        b.click(fn=lambda t=preset_text: t, outputs=text_in)

                style_dd = gr.Dropdown(
                    label="スタイルアンカー",
                    choices=init_style_labels,
                    value=init_style_labels[0] if init_style_labels else None,
                    interactive=True,
                )

                with gr.Accordion("詳細パラメータ / ファイル指定", open=False):
                    with gr.Row():
                        sdp_ratio = gr.Slider(0.0, 1.0, value=0.2, step=0.05, label="sdp_ratio")
                        noise_scale = gr.Slider(0.0, 1.5, value=0.5, step=0.05, label="noise_scale")
                    with gr.Row():
                        noise_scale_w = gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="noise_scale_w")
                        length_scale = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="length_scale")
                    threads_sl = gr.Slider(1, 16, value=default_threads, step=1, label="CPU スレッド数")
                    up_onnx = gr.File(label="ONNX アップロード (.onnx)", file_types=[".onnx"], type="filepath")
                    up_style = gr.File(label="スタイルベクトル (.npy / .npz)", file_types=[".npy", ".npz"], type="filepath")
                    up_vocab = gr.File(label="文字語彙 (char_vocab.json)", file_types=[".json"], type="filepath")

                gen_btn = gr.Button("音声生成", variant="primary")

            with gr.Column(scale=2):
                audio_out = gr.Audio(label="出力音声（44.1 kHz）", type="numpy")
                status_out = gr.Textbox(label="実行ステータス / 計測", interactive=False, lines=2)

        model_dd.change(
            fn=_resolve_style_choices,
            inputs=[model_dd, up_style],
            outputs=[style_dd, style_path_state],
        )
        up_style.change(
            fn=_resolve_style_choices,
            inputs=[model_dd, up_style],
            outputs=[style_dd, style_path_state],
        )
        gen_btn.click(
            fn=_on_generate,
            inputs=[
                text_in, model_dd, style_dd,
                up_onnx, up_style, up_vocab, style_path_state,
                sdp_ratio, noise_scale, noise_scale_w, length_scale, threads_sl,
            ],
            outputs=[audio_out, status_out],
        )

    return demo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Launch minimal KotoLite ONNX Gradio WebUI")
    p.add_argument("--models-dir", type=Path, default=None, help="Directory to scan for *.onnx models")
    p.add_argument("--onnx", type=Path, default=None, help="Optional single .onnx model path")
    p.add_argument("--style-vectors", type=Path, default=None, help="Default style_vectors.npy / anchors.npy / .npz")
    p.add_argument("--char-vocab", type=Path, default=None, help="Path to char_vocab.json")
    p.add_argument("--sbv2-dir", type=Path, default=None, help="Optional Style-Bert-VITS2 override")
    p.add_argument("--threads", type=int, default=4, help="Default ORT CPU threads (default: 4)")
    p.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    p.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    default_vocab = args.char_vocab
    if default_vocab is None and (REPO_ROOT / "char_vocab.json").exists():
        default_vocab = REPO_ROOT / "char_vocab.json"
    models = discover_models(args.models_dir, args.onnx)
    engine = KotoLiteEngine(sbv2_dir=args.sbv2_dir)
    demo = build_ui(
        engine=engine,
        models=models,
        default_style=args.style_vectors,
        default_vocab=default_vocab,
        default_threads=args.threads,
    )
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
