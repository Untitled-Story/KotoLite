"""
Export a KotoLite (BERT-free Style-Bert-VITS2 JP-Extra) model to a single ~82-85 MB
mobile-ready ONNX file using frequency-aware mixed precision:
  - INT8 dynamic quantization for KotoContextNet + TextEncoder + Flow + DurationPredictor
  - FP16 weight storage (with Cast->FP32) for the HiFi-GAN waveform decoder (/dec/)
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors_raw

from kotolite.context_net import KotoContextNet
from kotolite.onnx_export import quantize_mixed_int8_fp16dec
from kotolite.vendor import ensure_sbv2_path


class KotoLiteONNXWrapper(nn.Module):
    """Wraps SynthesizerTrn + KotoContextNet into a single BERT-free ONNX graph."""

    def __init__(self, net_g: nn.Module, context_net: KotoContextNet):
        super().__init__()
        self.net_g = net_g
        self.context_net = context_net
        # Bypass the legacy 1024->192 DeBERTa projection since KotoContextNet outputs 192-dim directly
        self.net_g.enc_p.bert_proj = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        tone: torch.Tensor,
        char_ids: torch.Tensor,
        sid: torch.Tensor,
        style_vec: torch.Tensor,
        sdp_ratio: torch.Tensor,
        noise_scale: torch.Tensor,
        noise_scale_w: torch.Tensor,
        length_scale: torch.Tensor,
    ) -> torch.Tensor:
        ja_bert_192 = self.context_net(x, tone, char_ids).transpose(1, 2)  # [B, 192, T]
        lang = torch.zeros_like(x)
        audio = self.net_g.infer(
            x=x,
            x_lengths=x_lengths,
            sid=sid,
            tone=tone,
            language=lang,
            bert=ja_bert_192,
            style_vec=style_vec,
            sdp_ratio=sdp_ratio,
            noise_scale=noise_scale,
            noise_scale_w=noise_scale_w,
            length_scale=length_scale,
        )[0]
        return audio


def main() -> None:
    parser = argparse.ArgumentParser(description="Export KotoLite model to mixed-precision mobile ONNX.")
    parser.add_argument("--sbv2-dir", type=Path, default=None, help="Optional Style-Bert-VITS2 repo override (defaults to bundled kotolite/vendor/sbv2)")
    parser.add_argument("--model", type=Path, required=True, help="Path to G_*.safetensors (welded or standard)")
    parser.add_argument("--config", type=Path, required=True, help="Path to model config.json")
    parser.add_argument("--char-vocab", type=Path, required=True, help="Path to char_vocab.json")
    parser.add_argument("--context-ckpt", type=Path, default=None, help="Optional standalone koto_context.pt if not welded")
    parser.add_argument("--out", type=Path, required=True, help="Output mobile .onnx path")
    parser.add_argument("--dec-precision", choices=["tiered", "fp16"], default="tiered", help="Decoder quantization mode: tiered (~73MB) or fp16 (~84MB)")
    parser.add_argument("--keep-fp32", action="store_true", help="Keep intermediate FP32 .onnx file")
    args = parser.parse_args()

    ensure_sbv2_path(args.sbv2_dir)
    from style_bert_vits2.models.hyper_parameters import HyperParameters
    from style_bert_vits2.models.models_jp_extra import SynthesizerTrn
    from style_bert_vits2.nlp.symbols import NUM_TONES, SYMBOLS

    hps = HyperParameters.load_from_json(str(args.config))
    char_vocab = json.loads(args.char_vocab.read_text(encoding="utf-8"))

    net_g = SynthesizerTrn(
        len(SYMBOLS),
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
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
    )

    def _strip_compile_prefix(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}

    raw_sd = _strip_compile_prefix(load_safetensors_raw(str(args.model)))
    context_sd = {
        k[len("enc_p.koto_context.") :]: v
        for k, v in raw_sd.items()
        if k.startswith("enc_p.koto_context.")
    }
    base_sd = {k: v for k, v in raw_sd.items() if not k.startswith("enc_p.koto_context.")}
    incompat = net_g.load_state_dict(base_sd, strict=False)
    real_missing = [
        k for k in incompat.missing_keys
        if not k.startswith(("enc_q.", "enc_p.bert_proj."))
    ]
    if real_missing:
        raise RuntimeError(f"Unexpected missing SynthesizerTrn keys: {real_missing[:10]}")
    if incompat.unexpected_keys:
        print(f"[Warning] Unexpected keys ignored in --model: {incompat.unexpected_keys[:10]}")
    if hasattr(net_g.dec, "remove_weight_norm"):
        net_g.dec.remove_weight_norm()
    net_g.eval()

    context_net = KotoContextNet(
        n_vocab=len(SYMBOLS),
        n_tones=NUM_TONES,
        n_chars=len(char_vocab),
        char_emb_dim=64,
        d_model=384,
        out_dim=192,
    )
    if args.context_ckpt is not None:
        context_sd = _strip_compile_prefix(
            torch.load(args.context_ckpt, map_location="cpu", weights_only=True)
        )
    if not context_sd:
        raise ValueError("No KotoContextNet weights found in --model or --context-ckpt.")
    context_net.load_state_dict(context_sd, strict=True)
    context_net.eval()

    wrapper = KotoLiteONNXWrapper(net_g, context_net).eval()

    # Dummy inputs for dynamic-axis ONNX tracing
    t_len = 48
    dummy_inputs = (
        torch.randint(0, len(SYMBOLS), (1, t_len), dtype=torch.long),
        torch.tensor([t_len], dtype=torch.long),
        torch.randint(0, NUM_TONES, (1, t_len), dtype=torch.long),
        torch.randint(0, len(char_vocab), (1, t_len), dtype=torch.long),
        torch.tensor([0], dtype=torch.long),
        torch.zeros((1, 256), dtype=torch.float32),
        torch.tensor([0.2], dtype=torch.float32),
        torch.tensor([0.6], dtype=torch.float32),
        torch.tensor([0.8], dtype=torch.float32),
        torch.tensor([1.0], dtype=torch.float32),
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fp32_path = args.out.with_suffix(".fp32.onnx")

    print(f"[1/2] Exporting FP32 ONNX graph -> {fp32_path} ...")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy_inputs,
            str(fp32_path),
            opset_version=17,
            dynamo=False,
            input_names=[
                "x", "x_lengths", "tone", "char_ids", "sid", "style_vec",
                "sdp_ratio", "noise_scale", "noise_scale_w", "length_scale",
            ],
            output_names=["audio"],
            dynamic_axes={
                "x": {1: "seq_len"},
                "tone": {1: "seq_len"},
                "char_ids": {1: "seq_len"},
                "audio": {2: "audio_len"},
            },
        )

    print(f"[2/2] Applying INT8 + {args.dec_precision} /dec/ mixed quantization -> {args.out} ...")
    stats = quantize_mixed_int8_fp16dec(fp32_path, args.out, dec_precision=args.dec_precision)
    if not args.keep_fp32:
        fp32_path.unlink(missing_ok=True)
    print(f"Done! {json.dumps(stats, indent=2)}")


if __name__ == "__main__":
    main()
