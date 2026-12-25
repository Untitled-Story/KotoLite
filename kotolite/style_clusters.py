"""
Unsupervised emotion/style anchor extraction using K-Means over per-utterance 256-dim
WeSpeaker style vectors. Enables zero-label, zero-compute emotion switching & interpolation
in on-device character TTS.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans


def extract_emotion_anchors(
    speaker_wav_dirs: dict[str, str | Path],
    n_clusters: int = 5,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """
    For each speaker directory containing `*.wav.npy` (256-dim WeSpeaker style vectors),
    clusters utterances into `n_clusters` representative style anchors plus the global
    mean vector.

    Returns:
        dict mapping speaker_name -> float32 array of shape [n_clusters + 1, 256],
        where index 0 is the global mean (`mean`) and indices 1..K are K-Means centroids
        (`cluster_0` .. `cluster_{K-1}`) ordered by cluster size descending.
    """
    anchors: dict[str, np.ndarray] = {}
    for spk, dir_path in speaker_wav_dirs.items():
        npys = sorted(Path(dir_path).glob("*.wav.npy"))
        if not npys:
            continue
        vecs = np.stack([np.load(p).astype(np.float32) for p in npys], axis=0)  # [N, 256]
        mean_vec = vecs.mean(axis=0, keepdims=True)  # [1, 256]

        k = min(n_clusters, len(vecs))
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(vecs)
        centers = km.cluster_centers_.astype(np.float32)  # [K, 256]

        # Sort clusters deterministically by size descending (neutral cluster_0..cluster_{K-1})
        counts = np.bincount(labels, minlength=k)
        order = np.argsort(-counts, kind="stable")
        anchors[spk] = np.concatenate([mean_vec, centers[order]], axis=0)
    return anchors


def interpolate_style(anchor_a: np.ndarray, anchor_b: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Linearly interpolate between two 256-dim style anchors."""
    return ((1.0 - alpha) * anchor_a + alpha * anchor_b).astype(np.float32)


def save_emotion_anchors(anchors: dict[str, np.ndarray], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "emotion_anchors.npz", **anchors)
    meta = {
        spk: {
            "num_anchors": int(arr.shape[0]),
            "dim": int(arr.shape[1]),
            "anchor_names": ["mean"] + [f"cluster_{i}" for i in range(arr.shape[0] - 1)],
        }
        for spk, arr in anchors.items()
    }
    (out_dir / "emotion_anchors.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
