"""
KotoLite End-to-End BERT-Free Fine-Tuning Script (train_kotolite.py)

Fine-tunes a Style-Bert-VITS2 (JP-Extra) model directly from the universal
BERT-free base model `G_0_lite.safetensors` — ZERO DeBERTa download or `.bert.pt`
extraction required!

Included KotoLite training optimizations:
  1. End-to-end joint fine-tuning of welded `KotoContextNet` + VITS2 acoustic backbone
     (separate gentler LR multiplier `--ctx-lr-scale 0.25` for `KotoContextNet`)
  2. Exponential Moving Average (EMA) weights for both `net_g` and `KotoContextNet`
  3. Sparse WavLM discriminator updates (every `--wavlm-every N` steps, ~1.5x faster)
  4. Style-vector Gaussian noise regularization (`--style-noise 0.02`) for smooth emotion blending
  5. Direct welded `.safetensors` checkpoint saving -> one-step `export_mobile_onnx.py` export
  6. Optional `torch.compile` (`--compile`, disabled by default)
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors_raw
from safetensors.torch import save_file as save_safetensors_raw
from torch.utils.data import DataLoader, Dataset

try:
    import transformers
    transformers.PreTrainedModel.set_use_kernels = lambda *a, **kw: None
except Exception:
    pass

from kotolite.audio_norm import normalize_lufs
from kotolite.context_net import KotoContextNet
from kotolite.lr_schedule import decoder_lr_factor, resolve_decay_bounds
from kotolite.vocab import expand_char_ids


def _stack_wavlm_hidden(hidden_states) -> torch.Tensor:
    return torch.stack(hidden_states, dim=1).transpose(-1, -2).flatten(start_dim=1, end_dim=2)


def wavlm_extract_2pass(wl, y_real: torch.Tensor, y_fake: torch.Tensor):
    """
    Mathematically identical 2-pass replacement for Style-Bert-VITS2's 5-pass WavLMLoss:
    - Pass 1 (no_grad): real audio -> 13 hidden states
    - Pass 2 (with_grad): fake audio -> 13 hidden states (reused for disc, fm, and gen!)
    Cuts WavLM compute by 60% and halves WavLM backward activation VRAM with 0 quality loss.
    """
    with torch.no_grad():
        real_16 = wl.resample(y_real)
        real_hs = wl.wavlm(input_values=real_16, output_hidden_states=True).hidden_states
    fake_16 = wl.resample(y_fake)
    fake_hs = wl.wavlm(input_values=fake_16, output_hidden_states=True).hidden_states
    return real_hs, fake_hs


class ModelEMA:
    """
    Exponential Moving Average wrapper.
    Optionally skips keys matching `exclude_prefixes` (e.g. `("dec.",)` for weight_norm HiFi-GAN
    to avoid blurring 3-8 kHz harmonic phase while keeping EMA on prosody/encoder/flow!).
    """

    def __init__(self, model: nn.Module, decay: float = 0.995, exclude_prefixes: tuple[str, ...] = ()):
        self.decay = decay
        self.exclude_prefixes = exclude_prefixes
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for k, v in model.state_dict().items():
            if self.exclude_prefixes and k.startswith(self.exclude_prefixes):
                self.shadow[k].copy_(v.detach().float() if v.dtype.is_floating_point else v.detach())
            elif v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}


def load_welded_g0_lite(
    net_g: nn.Module,
    context_net: KotoContextNet,
    g0_lite_path: Path,
) -> None:
    """Load welded G_0_lite.safetensors into SynthesizerTrn + KotoContextNet."""
    raw_sd = load_safetensors_raw(str(g0_lite_path))
    ctx_sd = {
        k[len("enc_p.koto_context.") :]: v
        for k, v in raw_sd.items()
        if k.startswith("enc_p.koto_context.")
    }
    base_sd = {k: v for k, v in raw_sd.items() if not k.startswith("enc_p.koto_context.")}
    net_g.load_state_dict(base_sd, strict=False)
    if not ctx_sd:
        raise ValueError(f"No enc_p.koto_context.* weights found in {g0_lite_path}")
    context_net.load_state_dict(ctx_sd, strict=True)
    # Bypass legacy 1024->192 DeBERTa projection
    net_g.enc_p.bert_proj = nn.Identity()


def save_welded_checkpoint(
    net_g_sd: dict[str, torch.Tensor],
    ctx_sd: dict[str, torch.Tensor],
    out_path: Path,
    for_infer: bool = True,
) -> None:
    """Save SynthesizerTrn + KotoContextNet into a single welded .safetensors file."""
    merged: dict[str, torch.Tensor] = {}
    for k, v in net_g_sd.items():
        clean_k = k.replace("_orig_mod.", "")
        if for_infer and clean_k.startswith("enc_q."):
            continue
        if clean_k.startswith("enc_p.bert_proj."):
            continue
        merged[clean_k] = v.detach().cpu().contiguous()
    for k, v in ctx_sd.items():
        clean_k = k.replace("_orig_mod.", "")
        merged[f"enc_p.koto_context.{clean_k}"] = v.detach().cpu().contiguous()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors_raw(merged, str(out_path))


class KotoDataset(Dataset):
    """BERT-free dataset loader: reads train.list/val.list and computes char_ids inline (no .bert.pt needed)."""

    def __init__(
        self,
        list_path: str | Path,
        hps,
        char_vocab: dict[str, int],
        cache_ram: bool = False,
        target_lufs: float | None = -18.0,
    ):
        from mel_processing import spectrogram_torch
        from style_bert_vits2.constants import Languages
        from style_bert_vits2.models import commons
        from style_bert_vits2.nlp import cleaned_text_to_sequence

        self.hps = hps
        self.char_vocab = char_vocab
        self.spectrogram_torch = spectrogram_torch
        self.Languages = Languages
        self.commons = commons
        self.cleaned_text_to_sequence = cleaned_text_to_sequence
        self.spk2id = hps.data.spk2id
        self.add_blank = hps.data.add_blank
        self.max_wav_value = hps.data.max_wav_value
        self.sampling_rate = hps.data.sampling_rate
        self.filter_length = hps.data.filter_length
        self.hop_length = hps.data.hop_length
        self.win_length = hps.data.win_length
        self.cache_ram = cache_ram
        self.target_lufs = target_lufs
        self._cache: dict[int, tuple] = {}

        raw_lines = [l.strip() for l in Path(list_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        self.items = []
        self.lengths = []
        for line in raw_lines:
            parts = line.split("|")
            if len(parts) < 7:
                continue
            wav_path, spk, lang_str, text, phones, tones, word2ph = parts[:7]
            if not os.path.exists(wav_path):
                continue
            size = os.path.getsize(wav_path)
            approx_frames = size // (2 * self.hop_length)
            if approx_frames < 35:
                continue
            self.items.append((wav_path, spk, lang_str, text, phones, tones, word2ph))
            self.lengths.append(approx_frames)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        if self.cache_ram and idx in self._cache:
            return self._cache[idx]
        wav_path, spk, lang_str, text, phones_s, tones_s, w2p_s = self.items[idx]
        phones = phones_s.split(" ")
        tones = [int(i) for i in tones_s.split(" ")]
        w2p = [int(i) for i in w2p_s.split(" ")]
        ph, tn, lg = self.cleaned_text_to_sequence(phones, tones, self.Languages[lang_str])
        c_ids = expand_char_ids(text, w2p, self.char_vocab, add_blank=self.add_blank)
        if self.add_blank:
            ph = self.commons.intersperse(ph, 0)
            tn = self.commons.intersperse(tn, 0)
            lg = self.commons.intersperse(lg, 0)
        if len(c_ids) != len(ph):
            # Fallback alignment pad/trim
            c_ids = (c_ids + [0] * len(ph))[: len(ph)]

        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != self.sampling_rate:
            g = math.gcd(sr, self.sampling_rate)
            audio = resample_poly(audio, self.sampling_rate // g, sr // g).astype(np.float32)
        if self.target_lufs is not None and self.target_lufs < 0:
            audio = normalize_lufs(audio, sr=self.sampling_rate, target_lufs=self.target_lufs)
        wav = torch.from_numpy(audio).unsqueeze(0)  # [1, T_wav]

        spec_path = wav_path.replace(".wav", ".spec.pt")
        if (self.target_lufs is None or self.target_lufs >= 0) and os.path.exists(spec_path):
            spec = torch.load(spec_path, map_location="cpu", weights_only=True)
        else:
            spec = self.spectrogram_torch(
                wav, self.filter_length, self.sampling_rate, self.hop_length, self.win_length, center=False
            ).squeeze(0)

        style_path = wav_path + ".npy"
        if os.path.exists(style_path):
            style_vec = torch.from_numpy(np.load(style_path).astype(np.float32))
        else:
            style_vec = torch.zeros(256, dtype=torch.float32)

        sid = self.spk2id[spk] if spk in self.spk2id else int(spk)
        sample = (
            torch.LongTensor(ph),
            spec,
            wav,
            torch.LongTensor([sid]),
            torch.LongTensor(tn),
            torch.LongTensor(lg),
            torch.LongTensor(c_ids),
            style_vec,
        )
        if self.cache_ram:
            self._cache[idx] = sample
        return sample


def koto_collate(batch):
    b = len(batch)
    max_text = max(x[0].shape[0] for x in batch)
    max_spec = max(x[1].shape[1] for x in batch)
    max_wav = max(x[2].shape[1] for x in batch)
    spec_dim = batch[0][1].shape[0]

    ph = torch.zeros((b, max_text), dtype=torch.long)
    tn = torch.zeros((b, max_text), dtype=torch.long)
    lg = torch.zeros((b, max_text), dtype=torch.long)
    ch = torch.zeros((b, max_text), dtype=torch.long)
    x_len = torch.zeros(b, dtype=torch.long)

    spec = torch.zeros((b, spec_dim, max_spec), dtype=torch.float32)
    spec_len = torch.zeros(b, dtype=torch.long)
    wav = torch.zeros((b, 1, max_wav), dtype=torch.float32)
    wav_len = torch.zeros(b, dtype=torch.long)
    sid = torch.zeros(b, dtype=torch.long)
    style_vec = torch.zeros((b, 256), dtype=torch.float32)

    for i, (p, s, w, spk, t, l, c, sv) in enumerate(batch):
        ph[i, : p.shape[0]] = p
        tn[i, : t.shape[0]] = t
        lg[i, : l.shape[0]] = l
        ch[i, : c.shape[0]] = c
        x_len[i] = p.shape[0]

        spec[i, :, : s.shape[1]] = s
        spec_len[i] = s.shape[1]
        wav[i, :, : w.shape[1]] = w
        wav_len[i] = w.shape[1]
        sid[i] = spk[0]
        style_vec[i] = sv

    return ph, x_len, spec, spec_len, wav, wav_len, sid, tn, lg, ch, style_vec


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KotoLite BERT-free end-to-end fine-tuning from G_0_lite.safetensors")
    p.add_argument("--sbv2-dir", type=Path, default=None, help="Optional Style-Bert-VITS2 repo override (defaults to bundled kotolite/vendor/sbv2)")
    p.add_argument("--config", type=Path, required=True, help="Dataset config.json")
    p.add_argument("--g0-lite", type=Path, required=True, help="Path to universal G_0_lite.safetensors")
    p.add_argument("--char-vocab", type=Path, required=True, help="Path to 6,000-char char_vocab.json")
    p.add_argument("--d0", type=Path, default=None, help="Path to pretrained D_0.safetensors")
    p.add_argument("--wd0", type=Path, default=None, help="Path to pretrained WD_0.safetensors")
    p.add_argument("--out-dir", type=Path, required=True, help="Output checkpoint directory")
    p.add_argument("--model-name", type=str, default="kotolite_ft", help="Checkpoint filename prefix")
    p.add_argument("--max-steps", type=int, default=3000, help="Total training steps (default: 3000)")
    p.add_argument("--schedule-steps", type=int, default=0, help="Cosine T_max steps (0 = use --max-steps)")
    p.add_argument("--batch-size", type=int, default=16, help="Training batch size")
    p.add_argument("--lr", type=float, default=1.2e-4, help="Base learning rate for VITS2 (cosine decays to 0.25x)")
    p.add_argument("--ctx-lr-scale", type=float, default=0.25, help="LR multiplier for KotoContextNet")
    p.add_argument("--dec-decay-start", type=int, default=None, help="Step to start extra linear decoder LR decay")
    p.add_argument("--dec-decay-end", type=int, default=None, help="Step where extra decoder LR decay reaches min factor")
    p.add_argument("--dec-decay-start-epoch", type=float, default=None, help="Epoch to start extra decoder LR decay")
    p.add_argument("--dec-decay-end-epoch", type=float, default=None, help="Epoch where extra decoder LR decay reaches min factor")
    p.add_argument("--dec-min-factor", type=float, default=0.1, help="Minimum decoder LR multiplier in [0.0, 1.0]")
    p.add_argument("--dec-freeze-at-zero", action="store_true", help="Set dec.* requires_grad=False and remove from optimizer once factor hits 0.0")
    p.add_argument("--ema-decay", type=float, default=0.995, help="EMA decay (0 to disable)")
    p.add_argument("--wavlm-every", type=int, default=1, help="Run WavLM discriminator every N steps (default: 1)")
    p.add_argument("--style-noise", type=float, default=0.02, help="Gaussian noise std added to style_vec")
    p.add_argument("--save-every", type=int, default=1000, help="Save welded checkpoint every N steps")
    p.add_argument("--lufs-norm", type=float, default=-18.0, help="Target LUFS loudness normalization (set 0 to disable)")
    p.add_argument("--cache-ram", action="store_true", help="Cache waveforms/specs in RAM (fast for small datasets)")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on KotoContextNet")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    from kotolite.vendor import ensure_sbv2_path
    sbv2_dir = ensure_sbv2_path(args.sbv2_dir)
    if args.sbv2_dir is not None:
        os.chdir(sbv2_dir)

    from data_utils import DistributedBucketSampler
    from losses import WavLMLoss, discriminator_loss, feature_loss, generator_loss, kl_loss
    from mel_processing import mel_spectrogram_torch, spec_to_mel_torch
    from style_bert_vits2.models import commons, utils
    from style_bert_vits2.models.hyper_parameters import HyperParameters
    from style_bert_vits2.models.models_jp_extra import (
        MultiPeriodDiscriminator,
        SynthesizerTrn,
        WavLMDiscriminator,
    )
    from style_bert_vits2.nlp.symbols import NUM_TONES, SYMBOLS

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hps = HyperParameters.load_from_json(str(args.config))
    char_vocab = json.loads(args.char_vocab.read_text(encoding="utf-8"))
    torch.manual_seed(hps.train.seed)

    target_lufs = args.lufs_norm if args.lufs_norm < 0 else None
    train_dataset = KotoDataset(hps.data.training_files, hps, char_vocab, cache_ram=args.cache_ram, target_lufs=target_lufs)
    train_sampler = DistributedBucketSampler(
        train_dataset, args.batch_size, [32, 300, 400, 500, 600, 700, 800, 900, 1000],
        num_replicas=1, rank=0, shuffle=True,
    )
    train_loader = DataLoader(
        train_dataset, num_workers=4, shuffle=False, pin_memory=True,
        collate_fn=koto_collate, batch_sampler=train_sampler, persistent_workers=True,
    )

    net_g = SynthesizerTrn(
        len(SYMBOLS), hps.data.filter_length // 2 + 1, hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        mas_noise_scale_initial=0.01, noise_scale_delta=2e-6,
        use_spk_conditioned_encoder=hps.model.use_spk_conditioned_encoder,
        use_noise_scaled_mas=hps.model.use_noise_scaled_mas,
        use_mel_posterior_encoder=hps.model.use_mel_posterior_encoder,
        use_duration_discriminator=False, use_wavlm_discriminator=True,
        inter_channels=hps.model.inter_channels, hidden_channels=hps.model.hidden_channels,
        filter_channels=hps.model.filter_channels, n_heads=hps.model.n_heads, n_layers=hps.model.n_layers,
        kernel_size=hps.model.kernel_size, p_dropout=hps.model.p_dropout, resblock=hps.model.resblock,
        resblock_kernel_sizes=hps.model.resblock_kernel_sizes, resblock_dilation_sizes=hps.model.resblock_dilation_sizes,
        upsample_rates=hps.model.upsample_rates, upsample_initial_channel=hps.model.upsample_initial_channel,
        upsample_kernel_sizes=hps.model.upsample_kernel_sizes, n_layers_q=hps.model.n_layers_q,
        use_spectral_norm=hps.model.use_spectral_norm, gin_channels=hps.model.gin_channels, slm=hps.model.slm,
    ).to(device)

    context_net = KotoContextNet(
        n_vocab=len(SYMBOLS), n_tones=NUM_TONES, n_chars=len(char_vocab),
        char_emb_dim=64, d_model=384, out_dim=192,
    ).to(device)
    load_welded_g0_lite(net_g, context_net, args.g0_lite)

    net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm).to(device)
    net_wd = WavLMDiscriminator(hps.model.slm.hidden, hps.model.slm.nlayers, hps.model.slm.initial_channel).to(device)

    d0_path = args.d0 or (sbv2_dir / "pretrained_jp_extra" / "D_0.safetensors")
    wd0_path = args.wd0 or (sbv2_dir / "pretrained_jp_extra" / "WD_0.safetensors")
    disc_hint = (
        "Download official JP-Extra discriminators with:\n"
        "  hf download litagin/Style-Bert-VITS2-2.0-base-JP-Extra D_0.safetensors WD_0.safetensors --local-dir ./runs/sbv2_disc"
    )
    for flag, path, mod in (("--d0", d0_path, net_d), ("--wd0", wd0_path, net_wd)):
        explicit = (args.d0 if flag == "--d0" else args.wd0) is not None
        if path.exists():
            utils.safetensors.load_safetensors(str(path), mod)
        elif explicit:
            raise FileNotFoundError(f"Discriminator checkpoint not found for {flag}: {path}\n{disc_hint}")
        else:
            print(f"[WARNING] {path} not found; initializing {flag[2:].upper()} from scratch.\n{disc_hint}", flush=True)

    wl = WavLMLoss(hps.model.slm.model, net_wd, hps.data.sampling_rate, hps.model.slm.sr).to(device)

    if args.compile:
        context_net = torch.compile(context_net)

    # Keep EMA on enc_p / dp / flow / KotoContextNet, but exclude weight_norm HiFi-GAN dec.* to preserve crisp 3-8kHz harmonics
    ema_g = ModelEMA(net_g, decay=args.ema_decay, exclude_prefixes=("dec.",)) if args.ema_decay > 0 else None
    ema_ctx = ModelEMA(context_net, decay=args.ema_decay) if args.ema_decay > 0 else None

    dec_params = list(net_g.dec.parameters())
    dec_ids = {id(p) for p in dec_params}
    other_g_params = [p for p in net_g.parameters() if id(p) not in dec_ids]
    ctx_params = list(context_net.parameters())

    decay_bounds = resolve_decay_bounds(
        steps_per_epoch=len(train_loader),
        decay_start=args.dec_decay_start,
        decay_end=args.dec_decay_end,
        decay_start_epoch=args.dec_decay_start_epoch,
        decay_end_epoch=args.dec_decay_end_epoch,
    )
    if decay_bounds is not None and not (0.0 <= args.dec_min_factor <= 1.0):
        raise ValueError(f"--dec-min-factor must be in [0.0, 1.0], got {args.dec_min_factor}")
    t_max = args.schedule_steps if args.schedule_steps > 0 else args.max_steps

    use_fused = device.type == "cuda"
    optim_g = torch.optim.AdamW(
        [
            {"params": other_g_params, "lr": args.lr},
            {"params": ctx_params, "lr": args.lr * args.ctx_lr_scale},
            {"params": dec_params, "lr": args.lr},
        ],
        betas=hps.train.betas,
        eps=hps.train.eps,
        fused=use_fused,
    )
    optim_d = torch.optim.AdamW(net_d.parameters(), lr=args.lr, betas=hps.train.betas, eps=hps.train.eps, fused=use_fused)
    optim_wd = torch.optim.AdamW(net_wd.parameters(), lr=args.lr, betas=hps.train.betas, eps=hps.train.eps, fused=use_fused)

    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(optim_g, T_max=t_max, eta_min=args.lr * 0.25)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(optim_d, T_max=t_max, eta_min=args.lr * 0.25)
    sched_wd = torch.optim.lr_scheduler.CosineAnnealingLR(optim_wd, T_max=t_max, eta_min=args.lr * 0.25)

    decoder_frozen = False
    args.out_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    t0 = time.time()
    dec_msg = (
        f"dec_decay={decay_bounds[0]}->{decay_bounds[1]} (min={args.dec_min_factor}, freeze={args.dec_freeze_at_zero})"
        if decay_bounds is not None
        else "dec_decay=off"
    )
    print(
        f"Starting KotoLite BERT-free joint fine-tuning: {len(train_dataset)} clips, "
        f"bs={args.batch_size}, max_steps={args.max_steps}, t_max={t_max}, wavlm_every={args.wavlm_every}, "
        f"ema={args.ema_decay}, style_noise={args.style_noise}, {dec_msg}",
        flush=True,
    )

    for epoch in range(1, 200):
        net_g.train()
        context_net.train()
        net_d.train()
        net_wd.train()

        for batch in train_loader:
            x, x_lengths, spec, spec_lengths, y, y_lengths, speakers, tone, language, char_ids, style_vec = [
                t.to(device, non_blocking=True) for t in batch
            ]
            net_g.current_mas_noise_scale = max(0.01 - 2e-6 * global_step, 0.0)

            if args.style_noise > 0:
                style_in = style_vec + torch.randn_like(style_vec) * args.style_noise
                style_in = F.normalize(style_in, dim=-1) * style_vec.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            else:
                style_in = style_vec

            x_mask_1d = commons.sequence_mask(x_lengths, x.size(1)).float()
            use_wavlm = (global_step % max(1, args.wavlm_every) == 0)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                bert_192 = context_net(x, tone, char_ids, mask=x_mask_1d).transpose(1, 2)
                (
                    y_hat, l_length, attn, ids_slice, x_mask, z_mask,
                    (z, z_p, m_p, logs_p, m_q, logs_q),
                    (hidden_x, logw, logw_), g,
                ) = net_g(x, x_lengths, spec, spec_lengths, speakers, tone, language, bert_192, style_in)

                mel = spec_to_mel_torch(
                    spec, hps.data.filter_length, hps.data.n_mel_channels,
                    hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax,
                )
                y_mel = commons.slice_segments(mel, ids_slice, hps.train.segment_size // hps.data.hop_length)
                y_hat_mel = mel_spectrogram_torch(
                    y_hat.squeeze(1).float(), hps.data.filter_length, hps.data.n_mel_channels,
                    hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length,
                    hps.data.mel_fmin, hps.data.mel_fmax,
                )
                y_slice = commons.slice_segments(y, ids_slice * hps.data.hop_length, hps.train.segment_size)

                y_d_hat_r, y_d_hat_g, _, _ = net_d(y_slice, y_hat.detach())
                loss_disc, _, _ = discriminator_loss(y_d_hat_r, y_d_hat_g)

                loss_slm_val = 0.0
                real_hs = fake_hs = None
                if use_wavlm:
                    real_hs, fake_hs = wavlm_extract_2pass(wl, y_slice.detach().squeeze(1), y_hat.squeeze(1))
                    y_d_r_slm = wl.wd(_stack_wavlm_hidden([h.detach() for h in real_hs]))
                    y_d_g_slm = wl.wd(_stack_wavlm_hidden([h.detach() for h in fake_hs]))
                    loss_slm = (torch.mean((1.0 - y_d_r_slm) ** 2) + torch.mean(y_d_g_slm ** 2)).mean()
                    loss_slm_val = float(loss_slm.item())

            optim_d.zero_grad(set_to_none=True)
            loss_disc.backward()
            torch.nn.utils.clip_grad_norm_(net_d.parameters(), 200.0)
            optim_d.step()

            if use_wavlm:
                optim_wd.zero_grad(set_to_none=True)
                loss_slm.backward()
                optim_wd.step()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y_slice, y_hat)
                loss_dur = torch.sum(l_length.float())
                loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
                loss_fm = feature_loss(fmap_r, fmap_g)
                loss_gen, _ = generator_loss(y_d_hat_g)
                loss_gen_all = loss_gen + loss_fm + loss_mel + loss_dur + loss_kl
                if use_wavlm and real_hs is not None and fake_hs is not None:
                    loss_lm = sum(torch.mean(torch.abs(er - eg)) for er, eg in zip(real_hs, fake_hs))
                    y_df_hat_g = wl.wd(_stack_wavlm_hidden(fake_hs))
                    loss_lm_gen = torch.mean((1.0 - y_df_hat_g) ** 2)
                    loss_gen_all = loss_gen_all + loss_lm + loss_lm_gen

            optim_g.zero_grad(set_to_none=True)
            loss_gen_all.backward()
            clip_params = other_g_params + ctx_params + ([] if decoder_frozen else dec_params)
            torch.nn.utils.clip_grad_norm_(clip_params, 500.0)
            optim_g.step()

            # Restore unscaled cosine LR on the decoder group before stepping the scheduler,
            # then apply the clamped three-stage multiplier once.
            main_group, _, dec_group = optim_g.param_groups
            dec_group["lr"] = main_group["lr"]
            sched_g.step()
            sched_d.step()
            if use_wavlm:
                sched_wd.step()

            global_step += 1
            if decay_bounds is not None:
                dec_factor = decoder_lr_factor(
                    global_step, decay_bounds[0], decay_bounds[1], args.dec_min_factor
                )
                dec_group["lr"] = main_group["lr"] * dec_factor
                if (
                    args.dec_freeze_at_zero
                    and not decoder_frozen
                    and dec_factor == 0.0
                    and global_step >= decay_bounds[1]
                ):
                    for p in dec_params:
                        p.requires_grad_(False)
                        p.grad = None
                    dec_group["params"] = []
                    decoder_frozen = True
                    print(f"[decoder-frozen] step={global_step}", flush=True)
            if ema_g is not None and ema_ctx is not None:
                ema_g.update(net_g, global_step)
                ema_ctx.update(context_net, global_step)

            if global_step == 1 or global_step % 100 == 0:
                el = time.time() - t0
                print(
                    f"Epoch {epoch:2d} Step {global_step:4d}/{args.max_steps} ({el:5.1f}s, {global_step/el:.1f} it/s) | "
                    f"mel={loss_mel.item():.2f} dur={loss_dur.item():.2f} kl={loss_kl.item():.2f} "
                    f"gen={loss_gen.item():.2f} d={loss_disc.item():.2f} slm={loss_slm_val:.2f}",
                    flush=True,
                )

            if global_step % args.save_every == 0 or global_step == args.max_steps:
                g_sd = ema_g.state_dict() if ema_g is not None else net_g.state_dict()
                c_sd = ema_ctx.state_dict() if ema_ctx is not None else context_net.state_dict()
                ckpt_path = args.out_dir / f"{args.model_name}_e{epoch}_s{global_step}_ema.safetensors"
                save_welded_checkpoint(g_sd, c_sd, ckpt_path, for_infer=True)
                print(f"[Saved welded EMA checkpoint] {ckpt_path}", flush=True)

            if global_step >= args.max_steps:
                break

        if global_step >= args.max_steps:
            break

    print(f"ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
