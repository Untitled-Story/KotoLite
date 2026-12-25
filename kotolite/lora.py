"""
KotoLite Micro-LoRA Character Cartridge (`kotolite/lora.py`):
Enables 1 shared ~73 MB mobile base model + ~2-3 MB hot-swappable character cartridges!

Supports:
- `LoRALinear` & `LoRAConv1d` & `LoRAConvTranspose1d` wrappers (zero base weight modification)
- `inject_kotolite_lora(net_g, rank=16, dec_rank=8)` to attach adapters to enc_p, flow, dp, sdp, and dec
- `extract_cartridge_state_dict(...)` to save ONLY the ~2-3 MB FP16 cartridge (LoRA A/B + emb_g + style anchors)
- `load_and_merge_cartridge(net_g, cartridge_path)` for zero-overhead inference hot-swapping
"""
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        self.rank = rank
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return out + delta


class LoRAConv1d(nn.Module):
    def __init__(self, base: nn.Conv1d, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / rank
        self.lora_a = nn.Conv1d(
            base.in_channels, rank, kernel_size=base.kernel_size,
            stride=base.stride, padding=base.padding, dilation=base.dilation,
            groups=1, bias=False,
        )
        self.lora_b = nn.Conv1d(rank, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale


class LoRAConvTranspose1d(nn.Module):
    def __init__(self, base: nn.ConvTranspose1d, rank: int = 8, alpha: float = 8.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / rank
        self.lora_a = nn.Conv1d(base.in_channels, rank, kernel_size=1, bias=False)
        self.lora_b = nn.ConvTranspose1d(
            rank, base.out_channels, kernel_size=base.kernel_size,
            stride=base.stride, padding=base.padding, output_padding=base.output_padding,
            dilation=base.dilation, bias=False,
        )
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale


def _set_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _is_direct_cartridge_param(name: str) -> bool:
    """Return True for small prosody/style direct parameters unfrozen in the `kotolite_lora` (13.6 MiB) recipe."""
    if name in (
        "enc_p.emb.weight",
        "enc_p.tone_emb.weight",
        "enc_p.style_proj.base.weight",
        "enc_p.style_proj.base.bias",
        "dp.proj.bias",
        "sdp.post_pre.bias",
    ):
        return True
    if name.startswith("sdp.") and (
        ".convs_sep." in name or name.endswith((".pre.bias", ".proj.bias"))
    ):
        return True
    return False


def inject_kotolite_lora(
    net_g: nn.Module,
    rank: int = 16,
    dec_rank: int = 8,
    dec_resblocks: tuple[int, ...] = (),
    unfreeze_direct: bool = False,
) -> list[nn.Parameter]:
    """
    Freeze all parameters of `net_g` and inject lightweight LoRA adapters into:
    - `enc_p` (attention & FFN convs/linears)
    - `flow` (WaveNet coupling layers)
    - `dp` / `sdp` (duration predictors)
    - `dec.conv_pre`, `dec.cond`, `dec.ups.0..2` (and optional `dec.resblocks.<idx>` for `kotolite_lora`)
    - `emb_g` (speaker embedding)
    When `unfreeze_direct=True`, also unfreezes `enc_p.emb`, `enc_p.tone_emb`, `enc_p.style_proj.base`,
    and small `dp`/`sdp` biases and depthwise `convs_sep` weights (matching the 13.60 MiB benchmark).
    Returns the list of trainable parameters in `net_g`.
    """
    if dec_resblocks and hasattr(net_g, "dec") and hasattr(net_g.dec, "remove_weight_norm"):
        try:
            net_g.dec.remove_weight_norm()
        except Exception:
            pass

    for p in net_g.parameters():
        p.requires_grad = False

    resblock_prefixes = tuple(f"dec.resblocks.{i}." for i in dec_resblocks)
    targets: list[tuple[str, nn.Module, int]] = []
    for name, mod in net_g.named_modules():
        if isinstance(mod, nn.Conv1d) and mod.groups == 1:
            if name.startswith(("enc_p.", "flow.", "dp.", "sdp.")):
                if min(mod.in_channels, mod.out_channels) >= 32:
                    targets.append((name, mod, rank))
            elif name in ("dec.conv_pre", "dec.cond"):
                targets.append((name, mod, dec_rank))
            elif resblock_prefixes and name.startswith(resblock_prefixes):
                if min(mod.in_channels, mod.out_channels) >= 32:
                    targets.append((name, mod, dec_rank))
        elif isinstance(mod, nn.Linear):
            if name.startswith(("enc_p.", "flow.", "dp.", "sdp.")):
                if min(mod.in_features, mod.out_features) >= 32:
                    targets.append((name, mod, rank))
        elif isinstance(mod, nn.ConvTranspose1d):
            if name in ("dec.ups.0", "dec.ups.1", "dec.ups.2"):
                targets.append((name, mod, dec_rank))

    for name, mod, r in targets:
        if isinstance(mod, nn.Linear):
            _set_submodule(net_g, name, LoRALinear(mod, rank=r, alpha=float(r)))
        elif isinstance(mod, nn.Conv1d):
            _set_submodule(net_g, name, LoRAConv1d(mod, rank=r, alpha=float(r)))
        elif isinstance(mod, nn.ConvTranspose1d):
            _set_submodule(net_g, name, LoRAConvTranspose1d(mod, rank=r, alpha=float(r)))

    if unfreeze_direct:
        for name, p in net_g.named_parameters():
            if _is_direct_cartridge_param(name):
                p.requires_grad = True

    # Unfreeze speaker embedding for the target character
    if hasattr(net_g, "emb_g") and net_g.emb_g is not None:
        net_g.emb_g.weight.requires_grad = True

    return [p for p in net_g.parameters() if p.requires_grad]


def unfreeze_context_prosody(context_net: nn.Module) -> list[nn.Parameter]:
    """Unfreeze `KotoContextNet` prosody layers while keeping `char_emb` frozen for OOV alignment."""
    trainable: list[nn.Parameter] = []
    for name, p in context_net.named_parameters():
        if name.startswith("char_emb."):
            p.requires_grad = False
        else:
            p.requires_grad = True
            trainable.append(p)
    return trainable


def save_cartridge(
    net_g: nn.Module,
    style_anchors: torch.Tensor,
    out_path: str | Path,
    sid: int = 0,
    dtype: torch.dtype = torch.float16,
    context_net: nn.Module | None = None,
    include_direct: bool = False,
) -> float:
    """Save trainable LoRA adapters (plus optional direct prosody params and `KotoContextNet` core) + `emb_g` + style anchors."""
    sd: dict[str, torch.Tensor] = {}
    for k, v in net_g.state_dict().items():
        if ".lora_a" in k or ".lora_b" in k or (include_direct and _is_direct_cartridge_param(k)):
            sd[k] = v.detach().cpu().to(dtype).contiguous()
    if context_net is not None:
        for k, v in context_net.state_dict().items():
            if k.startswith("char_emb."):
                continue
            sd[f"enc_p.koto_context.{k}"] = v.detach().cpu().to(dtype).contiguous()
    if hasattr(net_g, "emb_g") and net_g.emb_g is not None:
        sd["cartridge.emb_g"] = net_g.emb_g.weight[sid : sid + 1].detach().cpu().to(dtype).contiguous()
    sd["cartridge.style_anchors"] = style_anchors.detach().cpu().to(dtype).contiguous()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out_path))
    return out_path.stat().st_size / (1024 * 1024)


def load_cartridge(
    net_g: nn.Module,
    cartridge_path: str | Path,
    sid: int = 0,
    context_net: nn.Module | None = None,
) -> torch.Tensor:
    """Hot-swap a character cartridge into a LoRA-injected `net_g` (and optional `context_net`) and return its style anchors [K, 256]."""
    sd = load_file(str(cartridge_path))
    ctx_prefix = "enc_p.koto_context."
    net_sd = {
        k: v
        for k, v in sd.items()
        if not k.startswith("cartridge.") and not k.startswith(ctx_prefix)
    }
    net_g.load_state_dict(net_sd, strict=False)
    if context_net is not None:
        ctx_sd = {k[len(ctx_prefix) :]: v for k, v in sd.items() if k.startswith(ctx_prefix)}
        if ctx_sd:
            context_net.load_state_dict(ctx_sd, strict=False)
    if "cartridge.emb_g" in sd and hasattr(net_g, "emb_g") and net_g.emb_g is not None:
        with torch.no_grad():
            net_g.emb_g.weight[sid : sid + 1].copy_(sd["cartridge.emb_g"].to(net_g.emb_g.weight.dtype))
    return sd["cartridge.style_anchors"].float()
