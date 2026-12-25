"""
Lightweight ITU-R BS.1770 K-weighted LUFS loudness normalization for KotoLite preprocessing.
Zero external dependencies beyond numpy + scipy.
Eliminates multi-speaker loudness imbalance (e.g. loud energetic anime voices vs soft whispers)
and prevents loud clips from dominating Mel/GAN gradients during fine-tuning.
"""
import numpy as np
from scipy.signal import lfilter


def _k_weighting_filters(sr: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Compute ITU-R BS.1770-4 Stage 1 (pre-filter shelf) and Stage 2 (RLB high-pass) coefficients."""
    # Stage 1: High-shelf (+4 dB above ~1.68 kHz)
    f0 = 1681.974450955533
    G = 3.999843853973347
    Q = 0.7071752369554196
    K = np.tan(np.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b1 = np.array([(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0])
    a1 = np.array([1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0])

    # Stage 2: RLB high-pass (~38 Hz)
    f0_2 = 38.13547087602444
    Q_2 = 0.5003270373238773
    K2 = np.tan(np.pi * f0_2 / sr)
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0 + K2 / Q_2 + K2 * K2, 2.0 * (K2 * K2 - 1.0), 1.0 - K2 / Q_2 + K2 * K2])
    b2 = b2 / a2[0]
    a2 = a2 / a2[0]
    return (b1, a1), (b2, a2)


def measure_lufs(audio: np.ndarray, sr: int = 44100) -> float:
    """
    Measure integrated K-weighted loudness in LUFS per ITU-R BS.1770-4:
    400 ms gating blocks with 75% overlap (100 ms hop) and two-stage gating
    (-70 LUFS absolute gate, then -10 LU relative gate).
    """
    x = np.asarray(audio, dtype=np.float64)
    if x.size < int(sr * 0.05):
        return -70.0
    (b1, a1), (b2, a2) = _k_weighting_filters(sr)
    y = lfilter(b2, a2, lfilter(b1, a1, x))

    win = max(1, int(round(sr * 0.4)))
    hop = max(1, int(round(sr * 0.1)))
    if len(y) < win:
        ms = float(np.mean(y * y))
        return -0.691 + 10.0 * np.log10(max(ms, 1e-12))

    sq = y * y
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, len(y) - win + 1, hop)
    z = (cs[starts + win] - cs[starts]) / float(win)
    block_lufs = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-12))

    # Stage 1: absolute gate (-70 LUFS)
    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        return -70.0
    ungated_lufs = -0.691 + 10.0 * np.log10(max(float(np.mean(z[abs_mask])), 1e-12))

    # Stage 2: relative gate (-10 LU below Stage-1 average)
    rel_mask = abs_mask & (block_lufs > (ungated_lufs - 10.0))
    gated = z[rel_mask] if np.any(rel_mask) else z[abs_mask]
    return -0.691 + 10.0 * np.log10(max(float(np.mean(gated)), 1e-12))


def normalize_lufs(
    audio: np.ndarray,
    sr: int = 44100,
    target_lufs: float = -18.0,
    peak_limit_db: float = -1.0,
) -> np.ndarray:
    """Normalize mono float32 waveform to target LUFS with soft peak ceiling (default -1 dBFS)."""
    x = np.asarray(audio, dtype=np.float32)
    cur_lufs = measure_lufs(x, sr=sr)
    if cur_lufs <= -60.0:
        return x
    gain_db = np.clip(target_lufs - cur_lufs, -18.0, 18.0)
    y = x * float(10.0 ** (gain_db / 20.0))
    peak_lin = float(10.0 ** (peak_limit_db / 20.0))
    max_abs = float(np.max(np.abs(y)))
    if max_abs > peak_lin:
        y = y * (peak_lin / max_abs)
    return y.astype(np.float32)
