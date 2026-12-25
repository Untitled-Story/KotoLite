"""
Lightweight PyTorch-free / BERT-free ONNX Runtime inference engine for KotoLite (~73 MB single file).
Requires only: numpy, onnxruntime, soundfile (and Japanese G2P frontend).
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

from kotolite.vocab import load_char_vocab

REQUIRED_ONNX_INPUTS = {
    "x",
    "x_lengths",
    "tone",
    "char_ids",
    "sid",
    "style_vec",
    "sdp_ratio",
    "noise_scale",
    "noise_scale_w",
    "length_scale",
}


class KotoLiteEngine:
    """Self-contained ONNX Runtime inference wrapper for KotoLite mobile models."""

    def __init__(
        self,
        onnx_path: str | Path,
        style_vectors_path: str | Path,
        char_vocab_path: str | Path | None = None,
        num_threads: int = 4,
        providers: list[str] | None = None,
    ):
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        missing = REQUIRED_ONNX_INPUTS - self.input_names
        if missing:
            raise ValueError(
                f"ONNX model {onnx_path} is missing required KotoLite inputs: {sorted(missing)} "
                f"(found: {sorted(self.input_names)})"
            )

        sv_path = Path(style_vectors_path)
        self.style_vectors: np.ndarray | None = None
        self.emotion_anchors: dict[str, np.ndarray] | None = None
        if sv_path.suffix == ".npz":
            with np.load(str(sv_path)) as data:
                self.emotion_anchors = {k: data[k].astype(np.float32) for k in data.files}
        else:
            arr = np.load(str(sv_path)).astype(np.float32)
            self.style_vectors = arr[None, :] if arr.ndim == 1 else arr

        self.char_vocab = load_char_vocab(char_vocab_path) if char_vocab_path else None

    def get_style_vector(
        self,
        speaker_id: int = 0,
        speaker_name: str | None = None,
        anchor_idx: int = 0,
    ) -> np.ndarray:
        """Resolve a [1, 256] float32 style vector from either .npy or .npz emotion anchors."""
        if self.emotion_anchors is not None:
            if speaker_name is not None:
                anchors = self.emotion_anchors[speaker_name]
            else:
                keys = list(self.emotion_anchors.keys())
                anchors = self.emotion_anchors[keys[speaker_id]]
            vec = anchors[anchor_idx] if anchors.ndim == 2 else anchors
            return vec[None, :].astype(np.float32)
        assert self.style_vectors is not None
        vec = self.style_vectors[speaker_id]
        return (vec[None, :] if vec.ndim == 1 else vec).astype(np.float32)

    def synthesize_from_ids(
        self,
        phone_ids: list[int],
        tone_ids: list[int],
        char_ids: list[int] | None = None,
        speaker_id: int = 0,
        speaker_name: str | None = None,
        anchor_idx: int = 0,
        style_vec: np.ndarray | None = None,
        sdp_ratio: float = 0.2,
        noise_scale: float = 0.5,
        noise_scale_w: float = 0.8,
        length_scale: float = 1.0,
    ) -> np.ndarray:
        """Run single-file ONNX inference and return 1D 44.1 kHz float32 waveform in [-1, 1]."""
        if style_vec is None:
            sv = self.get_style_vector(
                speaker_id=speaker_id, speaker_name=speaker_name, anchor_idx=anchor_idx
            )
        else:
            sv = np.asarray(style_vec, dtype=np.float32)
            if sv.ndim == 1:
                sv = sv[None, :]

        if char_ids is None:
            char_ids = [0] * len(phone_ids)

        feed = {
            "x": np.array([phone_ids], dtype=np.int64),
            "x_lengths": np.array([len(phone_ids)], dtype=np.int64),
            "tone": np.array([tone_ids], dtype=np.int64),
            "char_ids": np.array([char_ids], dtype=np.int64),
            "sid": np.array([speaker_id], dtype=np.int64),
            "style_vec": sv.astype(np.float32),
            "sdp_ratio": np.array([sdp_ratio], dtype=np.float32),
            "noise_scale": np.array([noise_scale], dtype=np.float32),
            "noise_scale_w": np.array([noise_scale_w], dtype=np.float32),
            "length_scale": np.array([length_scale], dtype=np.float32),
        }

        wav = self.session.run(None, feed)[0]
        wav = np.squeeze(wav).astype(np.float32)
        return np.clip(wav, -1.0, 1.0)

    def save_wav(self, wav: np.ndarray, out_path: str | Path, sample_rate: int = 44100) -> None:
        sf.write(str(out_path), np.squeeze(wav).astype(np.float32), sample_rate, subtype="PCM_16")
