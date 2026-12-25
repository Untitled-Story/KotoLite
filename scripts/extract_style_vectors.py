"""
Standalone pure-PyTorch extractor for `pyannote/wespeaker-voxceleb-resnet34-LM`
256-dim WeSpeaker style vectors (`<wav>.npy`).

Avoids installing `pyannote.audio` into the training venv (which would replace
PyTorch/Triton versions such as `torch 2.11.0+cu128` on RTX 5090). The model is
public (`gated: false`) on Hugging Face, so no token is required.
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from tqdm import tqdm


class _BasicBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class _WeSpeakerResNet(nn.Module):
    def __init__(self, feat_dim: int = 80, embed_dim: int = 256, m_channels: int = 32):
        super().__init__()
        self.in_planes = m_channels
        self.conv1 = nn.Conv2d(1, m_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(m_channels, 3, stride=1)
        self.layer2 = self._make_layer(m_channels * 2, 4, stride=2)
        self.layer3 = self._make_layer(m_channels * 4, 6, stride=2)
        self.layer4 = self._make_layer(m_channels * 8, 3, stride=2)
        stats_dim = (feat_dim // 8) * (m_channels * 8) * 2
        self.seg_1 = nn.Linear(stats_dim, embed_dim)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(_BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F]
        out = x.permute(0, 2, 1).unsqueeze(1)  # [B, 1, F, T]
        out = F.relu(self.bn1(self.conv1(out)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)  # [B, C, F/8, T/8]
        out = out.reshape(out.shape[0], -1, out.shape[-1])
        mean = out.mean(dim=-1)
        std = out.std(dim=-1, unbiased=True)
        pooled = torch.cat([mean, std], dim=1)
        return self.seg_1(pooled)


class WeSpeakerResNet34(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = _WeSpeakerResNet(feat_dim=80, embed_dim=256, m_channels=32)

    @torch.no_grad()
    def embed_waveform(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """waveform: [1, T] float32 in [-1, 1] -> embedding [256] float32."""
        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        fbank = torchaudio.compliance.kaldi.fbank(
            waveform * (1 << 15),
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            dither=0.0,
            sample_frequency=16000,
            window_type="hamming",
            use_energy=False,
        )
        fbank = fbank - fbank.mean(dim=0, keepdim=True)
        return self.resnet(fbank.unsqueeze(0)).squeeze(0)


def _load_pyannote_state_dict(ckpt_path: Path) -> dict[str, torch.Tensor]:
    """Load `state_dict` from a `.safetensors` or pyannote Lightning `.bin` without importing pyannote."""
    if ckpt_path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(ckpt_path), device="cpu")

    import pickle

    class _Stub:
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, state):
            pass

    class _SafeUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if module.startswith("pyannote."):
                return _Stub
            return super().find_class(module, name)

    class _PickleModule:
        Unpickler = _SafeUnpickler
        load = staticmethod(lambda f: _SafeUnpickler(f).load())

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False, pickle_module=_PickleModule)
    return raw.get("state_dict", raw)


def load_wespeaker(ckpt_path: Path, device: torch.device) -> WeSpeakerResNet34:
    model = WeSpeakerResNet34()
    sd = _load_pyannote_state_dict(ckpt_path)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Weight mismatch: missing={missing}, unexpected={unexpected}")
    return model.to(device).eval()


def extract_for_dirs(
    dirs: list[Path],
    ckpt_path: Path,
    device: torch.device,
    overwrite: bool = False,
) -> int:
    model = load_wespeaker(ckpt_path, device)
    wavs: list[Path] = []
    for d in dirs:
        for w in sorted(d.glob("*.wav")):
            if overwrite or not Path(f"{w}.npy").exists():
                wavs.append(w)

    if not wavs:
        print("All style vectors already exist.", flush=True)
        return 0

    for w in tqdm(wavs, desc="WeSpeaker style vectors"):
        audio, sr = sf.read(str(w), dtype="float32")
        if audio.ndim == 1:
            wav = torch.from_numpy(audio).unsqueeze(0)
        else:
            wav = torch.from_numpy(audio.T)
        wav = wav.to(device)
        vec = model.embed_waveform(wav, sr).cpu().numpy().astype(np.float32)
        if np.isnan(vec).any() or np.isinf(vec).any():
            raise ValueError(f"Invalid style vector (NaN/Inf) for {w}")
        np.save(f"{w}.npy", vec)
    return len(wavs)


def verify_against_reference(wav_path: Path, ref_npy_path: Path, ckpt_path: Path, device: torch.device) -> None:
    model = load_wespeaker(ckpt_path, device)
    audio, sr = sf.read(str(wav_path), dtype="float32")
    wav = torch.from_numpy(audio).unsqueeze(0) if audio.ndim == 1 else torch.from_numpy(audio.T)
    pred = model.embed_waveform(wav.to(device), sr).cpu().numpy().astype(np.float32)
    ref = np.load(str(ref_npy_path)).astype(np.float32)
    cos = float(np.dot(pred, ref) / (np.linalg.norm(pred) * np.linalg.norm(ref) + 1e-12))
    max_diff = float(np.abs(pred - ref).max())
    print(f"Verify {wav_path.name}: cos={cos:.6f} max_abs_diff={max_diff:.6e} norm_pred={np.linalg.norm(pred):.4f} norm_ref={np.linalg.norm(ref):.4f}")
    if cos < 0.9999:
        raise AssertionError(f"Parity check failed: cos={cos:.6f} (expected >= 0.9999)")


def main() -> None:
    p = argparse.ArgumentParser(description="Extract WeSpeaker ResNet34-LM style vectors (*.wav.npy)")
    p.add_argument("--ckpt", type=Path, required=True, help="Path to pytorch_model.bin")
    p.add_argument("--dirs", type=Path, nargs="*", default=[], help="Directories containing *.wav")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--verify-wav", type=Path, default=None)
    p.add_argument("--verify-ref", type=Path, default=None)
    args = p.parse_args()

    device = torch.device(args.device)
    if args.verify_wav is not None and args.verify_ref is not None:
        verify_against_reference(args.verify_wav, args.verify_ref, args.ckpt, device)
    if args.dirs:
        n = extract_for_dirs(args.dirs, args.ckpt, device, overwrite=args.overwrite)
        print(f"Done: wrote {n} style vectors.", flush=True)


if __name__ == "__main__":
    main()
