"""
KotoLite LoRA Character Cartridge CLI (`scripts/train_lora.py`).

Trains a compact FP16 hot-swappable speaker cartridge on top of a frozen
`G_0_lite.safetensors` base model, or runs hot-swap inference with an existing
cartridge.

Profiles:
  - `full` (default, ~13.6 MiB FP16): rank-8 adapters on enc_p/flow/dp/sdp,
    rank-4 adapters on dec.conv_pre/cond/ups.0..2/resblocks.0..5, unfrozen
    direct prosody/style params, and KotoContextNet prosody core (char_emb frozen).
    Matches the `kotolite_lora` configuration in docs/benchmarks.md.
  - `lite` (~3.7 MiB FP16): LoRA adapters on enc_p/flow/dp/sdp and
    dec.conv_pre/cond/ups.0..2 plus emb_g only.

Example (train):
    python scripts/train_lora.py \
      --config /path/to/dataset/config.json \
      --g0-lite ./runs/g0_lite/G_0_lite.safetensors \
      --char-vocab ./runs/g0_lite/char_vocab.json \
      --d0 ./runs/sbv2_disc/D_0.safetensors \
      --wd0 ./runs/sbv2_disc/WD_0.safetensors \
      --out ./runs/my_voice/my_voice_lora.safetensors

Example (hot-swap inference):
    python scripts/train_lora.py --infer-only \
      --config /path/to/dataset/config.json \
      --g0-lite ./runs/g0_lite/G_0_lite.safetensors \
      --char-vocab ./runs/g0_lite/char_vocab.json \
      --cartridge ./runs/my_voice/my_voice_lora.safetensors \
      --text "こんにちは、KotoLiteです。" \
      --out-wav ./runs/my_voice/sample.wav
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from kotolite.context_net import KotoContextNet
from kotolite.lora import (
    inject_kotolite_lora,
    load_cartridge,
    save_cartridge,
    unfreeze_context_prosody,
)
from kotolite.lr_schedule import decoder_lr_factor, resolve_decay_bounds
from kotolite.style_clusters import extract_emotion_anchors
from kotolite.vendor import ensure_sbv2_path
from kotolite.vocab import expand_char_ids
from scripts.train_kotolite import (
    KotoDataset,
    _stack_wavlm_hidden,
    koto_collate,
    load_welded_g0_lite,
    wavlm_extract_2pass,
)

DISC_HINT = (
    "Download official JP-Extra discriminators with:\n"
    "  hf download litagin/Style-Bert-VITS2-2.0-base-JP-Extra "
    "D_0.safetensors WD_0.safetensors --local-dir ./runs/sbv2_disc"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train or run inference with a KotoLite LoRA cartridge.")
    p.add_argument("--sbv2-dir", type=Path, default=None, help="Optional Style-Bert-VITS2 override")
    p.add_argument("--config", type=Path, required=True, help="Single-speaker dataset config.json")
    p.add_argument("--g0-lite", type=Path, required=True, help="Path to G_0_lite.safetensors")
    p.add_argument("--char-vocab", type=Path, required=True, help="Path to char_vocab.json")
    p.add_argument("--profile", choices=("full", "lite"), default="full", help="LoRA cartridge profile (default: full)")
    p.add_argument("--rank", type=int, default=8, help="LoRA rank for enc_p/flow/dp/sdp (default: 8)")
    p.add_argument("--dec-rank", type=int, default=4, help="LoRA rank for decoder layers (default: 4)")
    p.add_argument("--sid", type=int, default=0, help="Speaker ID slot inside config.json (default: 0)")
    p.add_argument("--seed", type=int, default=1234, help="Random seed")

    # Training arguments
    p.add_argument("--d0", type=Path, default=None, help="Path to D_0.safetensors")
    p.add_argument("--wd0", type=Path, default=None, help="Path to WD_0.safetensors")
    p.add_argument("--out", type=Path, default=None, help="Output cartridge .safetensors path (training)")
    p.add_argument("--max-steps", type=int, default=1000, help="Total training steps (default: 1000)")
    p.add_argument("--schedule-steps", type=int, default=1200, help="Cosine T_max steps (default: 1200)")
    p.add_argument("--batch-size", type=int, default=16, help="Training batch size")
    p.add_argument("--lora-lr", type=float, default=3e-4, help="LR for LoRA adapters and emb_g")
    p.add_argument("--direct-lr", type=float, default=1.2e-4, help="LR for unfrozen direct params (full profile)")
    p.add_argument("--ctx-lr", type=float, default=3e-5, help="LR for KotoContextNet prosody core (full profile)")
    p.add_argument("--dec-decay-start", type=int, default=400, help="Step to start decoder LoRA LR decay")
    p.add_argument("--dec-decay-end", type=int, default=844, help="Step where decoder LoRA LR reaches min factor")
    p.add_argument("--dec-min-factor", type=float, default=0.0, help="Minimum decoder LR multiplier")
    p.add_argument("--style-noise", type=float, default=0.02, help="Gaussian noise std added to style_vec")
    p.add_argument("--lufs-norm", type=float, default=-18.0, help="Target LUFS normalization (0 to disable)")
    p.add_argument("--n-style-clusters", type=int, default=4, help="K-Means style clusters stored in cartridge")
    p.add_argument("--wavlm-every", type=int, default=1, help="Run WavLM discriminator every N steps")
    p.add_argument("--cache-ram", action="store_true", help="Cache audio/specs in RAM")

    # Inference arguments
    p.add_argument("--infer-only", action="store_true", help="Skip training and synthesize using --cartridge")
    p.add_argument("--cartridge", type=Path, default=None, help="Cartridge .safetensors for --infer-only")
    p.add_argument("--text", type=str, default=None, help="Japanese text to synthesize")
    p.add_argument("--out-wav", type=Path, default=None, help="Output WAV path for synthesis")
    p.add_argument("--anchor-idx", type=int, default=0, help="Style anchor index stored in cartridge")
    p.add_argument("--sdp-ratio", type=float, default=0.2)
    p.add_argument("--noise-scale", type=float, default=0.5)
    p.add_argument("--noise-scale-w", type=float, default=0.8)
    p.add_argument("--length-scale", type=float, default=1.0)
    return p.parse_args()


def _profile_options(profile: str) -> tuple[tuple[int, ...], bool, bool]:
    if profile == "full":
        return (0, 1, 2, 3, 4, 5), True, True
    return (), False, False


def _build_models(hps, char_vocab: dict[str, int], g0_lite: Path, device: torch.device):
    from style_bert_vits2.models.models_jp_extra import SynthesizerTrn
    from style_bert_vits2.nlp.symbols import NUM_TONES, SYMBOLS

    net_g = SynthesizerTrn(
        len(SYMBOLS),
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=max(1, hps.data.n_speakers),
        mas_noise_scale_initial=0.01,
        noise_scale_delta=2e-6,
        use_spk_conditioned_encoder=hps.model.use_spk_conditioned_encoder,
        use_noise_scaled_mas=hps.model.use_noise_scaled_mas,
        use_mel_posterior_encoder=hps.model.use_mel_posterior_encoder,
        use_duration_discriminator=False,
        use_wavlm_discriminator=False,
        inter_channels=hps.model.inter_channels,
        hidden_channels=hps.model.hidden_channels,
        filter_channels=hps.model.filter_channels,
        n_heads=hps.model.n_heads,
        n_layers=hps.model.n_layers,
        kernel_size=hps.model.kernel_size,
        p_dropout=hps.model.p_dropout,
        resblock=hps.model.resblock,
        resblock_kernel_sizes=hps.model.resblock_kernel_sizes,
        resblock_dilation_sizes=hps.model.resblock_dilation_sizes,
        upsample_rates=hps.model.upsample_rates,
        upsample_initial_channel=hps.model.upsample_initial_channel,
        upsample_kernel_sizes=hps.model.upsample_kernel_sizes,
        n_layers_q=hps.model.n_layers_q,
        use_spectral_norm=hps.model.use_spectral_norm,
        gin_channels=hps.model.gin_channels,
        slm=hps.model.slm,
    ).to(device)
    ctx = KotoContextNet(len(SYMBOLS), NUM_TONES, len(char_vocab), 64, 384, 192).to(device)
    load_welded_g0_lite(net_g, ctx, g0_lite)
    return net_g, ctx


def _synthesize(
    net_g,
    ctx,
    hps,
    char_vocab: dict[str, int],
    anchors: torch.Tensor,
    text: str,
    out_wav: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    from style_bert_vits2.constants import Languages
    from style_bert_vits2.models import commons
    from style_bert_vits2.nlp import clean_text, cleaned_text_to_sequence

    net_g.eval()
    ctx.eval()
    norm_text, phones, tones, word2ph = clean_text(text, Languages.JP, use_jp_extra=True, raise_yomi_error=False)
    ph, tn, lg = cleaned_text_to_sequence(phones, tones, Languages.JP)
    c_ids = expand_char_ids(norm_text, list(word2ph), char_vocab, hps.data.add_blank)
    if hps.data.add_blank:
        ph = commons.intersperse(ph, 0)
        tn = commons.intersperse(tn, 0)
        lg = commons.intersperse(lg, 0)

    x_t = torch.tensor([ph], dtype=torch.long, device=device)
    x_len = torch.tensor([len(ph)], dtype=torch.long, device=device)
    tn_t = torch.tensor([tn], dtype=torch.long, device=device)
    lg_t = torch.tensor([lg], dtype=torch.long, device=device)
    ch_t = torch.tensor([c_ids], dtype=torch.long, device=device)
    sid_t = torch.tensor([args.sid], dtype=torch.long, device=device)
    idx = max(0, min(args.anchor_idx, anchors.shape[0] - 1))
    sv = anchors[idx : idx + 1].to(device)

    with torch.no_grad():
        bert_192 = ctx(x_t, tn_t, ch_t).transpose(1, 2)
        wav = net_g.infer(
            x_t,
            x_len,
            sid_t,
            tn_t,
            lg_t,
            bert_192,
            sv,
            sdp_ratio=args.sdp_ratio,
            noise_scale=args.noise_scale,
            noise_scale_w=args.noise_scale_w,
            length_scale=args.length_scale,
        )[0]
    audio = np.clip(wav[0, 0].float().cpu().numpy(), -1.0, 1.0)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio, hps.data.sampling_rate, subtype="PCM_16")
    print(f"[infer] Wrote {out_wav} ({len(audio) / hps.data.sampling_rate:.2f}s)", flush=True)


def _compute_style_anchors(list_path: str | Path, n_clusters: int) -> torch.Tensor:
    lines = [l.strip() for l in Path(list_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    wav_dirs = sorted({Path(l.split("|")[0]).parent for l in lines if "|" in l})
    if not wav_dirs:
        return torch.zeros((1, 256), dtype=torch.float32)
    by_spk = extract_emotion_anchors({"speaker": wav_dirs[0]}, n_clusters=n_clusters)
    if "speaker" not in by_spk:
        print("[WARNING] No *.wav.npy style vectors found; storing zero style anchor.", flush=True)
        return torch.zeros((1, 256), dtype=torch.float32)
    return torch.from_numpy(by_spk["speaker"]).float()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    sbv2_dir = ensure_sbv2_path(args.sbv2_dir)
    if args.sbv2_dir is not None:
        os.chdir(sbv2_dir)

    from style_bert_vits2.models.hyper_parameters import HyperParameters

    hps = HyperParameters.load_from_json(str(args.config))
    char_vocab = json.loads(args.char_vocab.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dec_resblocks, unfreeze_direct, unfreeze_ctx = _profile_options(args.profile)

    net_g, ctx = _build_models(hps, char_vocab, args.g0_lite, device)
    inject_kotolite_lora(
        net_g,
        rank=args.rank,
        dec_rank=args.dec_rank,
        dec_resblocks=dec_resblocks,
        unfreeze_direct=unfreeze_direct,
    )
    if unfreeze_ctx:
        ctx_params = unfreeze_context_prosody(ctx)
    else:
        ctx.eval()
        for p in ctx.parameters():
            p.requires_grad = False
        ctx_params = []
    net_g.to(device)
    ctx.to(device)

    if args.infer_only:
        if args.cartridge is None or not args.text or args.out_wav is None:
            raise SystemExit("--infer-only requires --cartridge, --text, and --out-wav.")
        anchors = load_cartridge(net_g, args.cartridge, sid=args.sid, context_net=ctx)
        _synthesize(net_g, ctx, hps, char_vocab, anchors, args.text, args.out_wav, args, device)
        return

    if args.out is None:
        raise SystemExit("Training mode requires --out /path/to/speaker_lora.safetensors.")

    from data_utils import DistributedBucketSampler
    from losses import WavLMLoss, discriminator_loss, feature_loss, generator_loss, kl_loss
    from mel_processing import mel_spectrogram_torch, spec_to_mel_torch
    from style_bert_vits2.models import commons, utils
    from style_bert_vits2.models.models_jp_extra import MultiPeriodDiscriminator, WavLMDiscriminator

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm).to(device)
    net_wd = WavLMDiscriminator(
        hps.model.slm.hidden, hps.model.slm.nlayers, hps.model.slm.initial_channel
    ).to(device)

    d0_path = args.d0 or (sbv2_dir / "pretrained_jp_extra" / "D_0.safetensors")
    wd0_path = args.wd0 or (sbv2_dir / "pretrained_jp_extra" / "WD_0.safetensors")
    for flag, path, mod in (("--d0", d0_path, net_d), ("--wd0", wd0_path, net_wd)):
        explicit = (args.d0 if flag == "--d0" else args.wd0) is not None
        if path.exists():
            utils.safetensors.load_safetensors(str(path), mod)
        elif explicit:
            raise FileNotFoundError(f"Discriminator checkpoint not found for {flag}: {path}\n{DISC_HINT}")
        else:
            print(f"[WARNING] {path} not found; initializing {flag[2:].upper()} from scratch.\n{DISC_HINT}", flush=True)

    wl = WavLMLoss(hps.model.slm.model, net_wd, hps.data.sampling_rate, hps.model.slm.sr).to(device)

    # Split trainable parameters into distinct LR groups matching benchmarked `kotolite_lora`.
    dec_lora_params, main_lora_params, direct_params = [], [], []
    for name, p in net_g.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("dec."):
            dec_lora_params.append(p)
        elif ".lora_a" in name or ".lora_b" in name or name == "emb_g.weight":
            main_lora_params.append(p)
        else:
            direct_params.append(p)

    param_groups = [
        {"params": main_lora_params, "lr": args.lora_lr, "base_lr": args.lora_lr, "is_dec": False},
        {"params": dec_lora_params, "lr": args.lora_lr, "base_lr": args.lora_lr, "is_dec": True},
    ]
    if direct_params:
        param_groups.append(
            {"params": direct_params, "lr": args.direct_lr, "base_lr": args.direct_lr, "is_dec": False}
        )
    if ctx_params:
        param_groups.append(
            {"params": ctx_params, "lr": args.ctx_lr, "base_lr": args.ctx_lr, "is_dec": False}
        )
    all_trainable = main_lora_params + dec_lora_params + direct_params + ctx_params
    n_params = sum(p.numel() for p in all_trainable)
    print(
        f"[LoRA] profile={args.profile} rank={args.rank} dec_rank={args.dec_rank} "
        f"trainable={n_params/1e6:.2f}M (~{n_params*2/1024/1024:.2f} MiB FP16)",
        flush=True,
    )

    target_lufs = args.lufs_norm if args.lufs_norm < 0 else None
    dataset = KotoDataset(hps.data.training_files, hps, char_vocab, cache_ram=args.cache_ram, target_lufs=target_lufs)
    sampler = DistributedBucketSampler(
        dataset,
        args.batch_size,
        [32, 300, 400, 500, 600, 700, 800, 900, 1000],
        num_replicas=1,
        rank=0,
        shuffle=True,
    )
    loader = DataLoader(
        dataset,
        num_workers=0,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
        collate_fn=koto_collate,
        batch_sampler=sampler,
    )

    fused = device.type == "cuda"
    optim_g = torch.optim.AdamW(param_groups, betas=hps.train.betas, eps=hps.train.eps, fused=fused)
    optim_d = torch.optim.AdamW(net_d.parameters(), lr=1.5e-4, betas=hps.train.betas, eps=hps.train.eps, fused=fused)
    optim_wd = torch.optim.AdamW(net_wd.parameters(), lr=1.5e-4, betas=hps.train.betas, eps=hps.train.eps, fused=fused)
    t_max = args.schedule_steps if args.schedule_steps > 0 else args.max_steps
    decay_bounds = resolve_decay_bounds(
        steps_per_epoch=max(1, len(loader)),
        decay_start=args.dec_decay_start,
        decay_end=args.dec_decay_end,
    )
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(optim_d, T_max=t_max, eta_min=3e-5)
    sched_wd = torch.optim.lr_scheduler.CosineAnnealingLR(optim_wd, T_max=t_max, eta_min=3e-5)

    step = 0
    t0 = time.time()
    use_amp = device.type == "cuda"
    amp_ctx = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.enable_grad()

    while step < args.max_steps:
        net_g.train()
        net_d.train()
        net_wd.train()
        if unfreeze_ctx:
            ctx.train()
        for batch in loader:
            x, x_lengths, spec, spec_lengths, y, y_lengths, speakers, tone, language, char_ids, style_vec = [
                t.to(device, non_blocking=True) for t in batch
            ]
            if args.style_noise > 0:
                style_vec = style_vec + torch.randn_like(style_vec) * args.style_noise
            net_g.current_mas_noise_scale = max(0.01 - 5e-6 * step, 0.0)
            x_mask_1d = commons.sequence_mask(x_lengths, x.size(1)).float()

            cos_mul = 0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * min(step, t_max) / max(1, t_max)))
            dec_mul = (
                decoder_lr_factor(step, decay_bounds[0], decay_bounds[1], args.dec_min_factor)
                if decay_bounds is not None
                else 1.0
            )
            for pg in optim_g.param_groups:
                pg["lr"] = pg["base_lr"] * cos_mul * (dec_mul if pg["is_dec"] else 1.0)
            if dec_mul == 0.0 and dec_lora_params:
                for p in dec_lora_params:
                    p.requires_grad = False

            use_wavlm = step % max(1, args.wavlm_every) == 0
            with amp_ctx():
                if unfreeze_ctx:
                    bert_192 = ctx(x, tone, char_ids, mask=x_mask_1d).transpose(1, 2)
                else:
                    with torch.no_grad():
                        bert_192 = ctx(x, tone, char_ids, mask=x_mask_1d).transpose(1, 2)
                (
                    y_hat, l_length, attn, ids_slice, x_mask, z_mask,
                    (z, z_p, m_p, logs_p, m_q, logs_q),
                    _, _,
                ) = net_g(x, x_lengths, spec, spec_lengths, speakers, tone, language, bert_192, style_vec)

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
                loss_disc = discriminator_loss(y_d_hat_r, y_d_hat_g)[0]
                real_hs = fake_hs = None
                if use_wavlm:
                    real_hs, fake_hs = wavlm_extract_2pass(wl, y_slice.detach().squeeze(1), y_hat.squeeze(1))
                    y_d_r_slm = wl.wd(_stack_wavlm_hidden([h.detach() for h in real_hs]))
                    y_d_g_slm = wl.wd(_stack_wavlm_hidden([h.detach() for h in fake_hs]))
                    loss_slm = (torch.mean((1.0 - y_d_r_slm) ** 2) + torch.mean(y_d_g_slm ** 2)).mean()

            optim_d.zero_grad(set_to_none=True)
            loss_disc.backward()
            torch.nn.utils.clip_grad_norm_(net_d.parameters(), 200.0)
            optim_d.step()
            if use_wavlm:
                optim_wd.zero_grad(set_to_none=True)
                loss_slm.backward()
                optim_wd.step()

            with amp_ctx():
                _, y_d_hat_g, fmap_r, fmap_g = net_d(y_slice, y_hat)
                loss_dur = torch.sum(l_length.float())
                loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
                loss_fm = feature_loss(fmap_r, fmap_g)
                loss_gen = generator_loss(y_d_hat_g)[0]
                loss_gen_all = loss_gen + loss_fm + loss_mel + loss_dur + loss_kl
                if use_wavlm and real_hs is not None and fake_hs is not None:
                    loss_lm = sum(torch.mean(torch.abs(er - eg)) for er, eg in zip(real_hs, fake_hs))
                    loss_lm_gen = torch.mean((1.0 - wl.wd(_stack_wavlm_hidden(fake_hs))) ** 2)
                    loss_gen_all = loss_gen_all + loss_lm + loss_lm_gen

            optim_g.zero_grad(set_to_none=True)
            loss_gen_all.backward()
            torch.nn.utils.clip_grad_norm_(all_trainable, 200.0)
            optim_g.step()
            sched_d.step()
            if use_wavlm:
                sched_wd.step()

            step += 1
            if step == 1 or step % 100 == 0 or step == args.max_steps:
                el = time.time() - t0
                print(
                    f"[step {step:4d}/{args.max_steps}] {el:5.1f}s ({step/el:.2f} it/s) "
                    f"mel={loss_mel.item():.2f} kl={loss_kl.item():.2f} d={loss_disc.item():.2f}",
                    flush=True,
                )
            if step >= args.max_steps:
                break

    anchors = _compute_style_anchors(hps.data.training_files, args.n_style_clusters)
    size_mb = save_cartridge(
        net_g,
        anchors,
        args.out,
        sid=args.sid,
        dtype=torch.float16,
        context_net=(ctx if unfreeze_ctx else None),
        include_direct=unfreeze_direct,
    )
    print(f"[saved] {args.out} ({size_mb:.2f} MiB FP16)", flush=True)

    if args.text and args.out_wav is not None:
        _synthesize(net_g, ctx, hps, char_vocab, anchors, args.text, args.out_wav, args, device)


if __name__ == "__main__":
    main()
