"""
KotoLite G_0_lite.safetensors (v3 Final Release Contract) Builder:
Locks the permanent public contract for KotoLite v1.0:
  1. Guaranteed 6,000-char modern Japanese `char_vocab.json`:
     - Full Hiragana + Full Katakana + modern punctuation/dialogue symbols + digits/ASCII
     - Remaining slots filled to exact 6,000 from ALL modern 新字新仮名 Aozora books + Wiki-ja
     - Any reserve char with 0 occurrences in the distill set is initialized to the learned `<unk>` vector
  2. Internal Japanese character-onset boundary embedding (`char_ids[t] != char_ids[t-2] & char_ids[t] > 0`,
     zero extra ONNX inputs, pure static ONNX ops) + BiGRU `pack_padded_sequence`
  3. 2x ConvNeXtV2 blocks with Global Response Normalization (GRN1d) + 3x BiGRU + 1x RoPE/SwiGLU Attention
  4. Trained with bs=64 full-random shuffle + 1-epoch linear warmup + character/span-level `char_dropout`
     + Task-Aware frozen G_0.enc_p prior alignment (`m_p` & `logs_p`)
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors_raw
from safetensors.torch import save_file as save_safetensors_raw
from tqdm import tqdm

try:
    import transformers
    transformers.PreTrainedModel.set_use_kernels = lambda *a, **kw: None
except Exception:
    pass

from kotolite.context_net import KotoContextNet
from kotolite.vocab import expand_char_ids, guaranteed_modern_japanese_chars


def build_release_char_vocab(
    train_texts: list[str],
    raw_corpus_dir: Path | None = None,
    max_chars: int = 6000,
) -> tuple[dict[str, int], set[int]]:
    print("[1/4] Building guaranteed 6,000-char modern Japanese release vocab...", flush=True)
    train_counter: Counter[str] = Counter()
    for t in train_texts:
        train_counter.update(t)

    broad_counter: Counter[str] = Counter(train_counter)
    if raw_corpus_dir is not None and raw_corpus_dir.exists():
        aozora_gz = raw_corpus_dir / "aozorabunko-dedupe-clean.jsonl.gz"
        if aozora_gz.exists():
            with gzip.open(aozora_gz, "rt", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    if (obj.get("meta") or {}).get("文字遣い種別") == "新字新仮名":
                        broad_counter.update(obj.get("text", "")[:4000])

        for wiki_pq in sorted(raw_corpus_dir.glob("**/*.parquet")):
            import pyarrow.parquet as pq
            table = pq.read_table(wiki_pq, columns=["text"])
            for doc in table["text"].to_pylist():
                if doc:
                    broad_counter.update(doc[:1000])

    vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1}
    for ch in guaranteed_modern_japanese_chars():
        if ch not in vocab and len(vocab) < max_chars:
            vocab[ch] = len(vocab)

    for ch, _ in broad_counter.most_common():
        if len(vocab) >= max_chars:
            break
        if ch not in vocab and not ch.isspace() and ord(ch) >= 0x20:
            vocab[ch] = len(vocab)

    unseen_ids = {cid for ch, cid in vocab.items() if cid >= 2 and train_counter[ch] == 0}
    print(
        f"Release char_vocab locked: {len(vocab)} chars "
        f"(seen_in_train={len(vocab) - 2 - len(unseen_ids)}, reserve_init_to_unk={len(unseen_ids)})",
        flush=True,
    )
    return vocab, unseen_ids


_WORKER_VOCAB: dict[str, int] = {}
_WORKER_ADD_BLANK: bool = True
_WORKER_SBV2_DIR: str = ""


def _init_g2p_worker(vocab: dict[str, int], add_blank: bool, sbv2_dir: str) -> None:
    global _WORKER_VOCAB, _WORKER_ADD_BLANK, _WORKER_SBV2_DIR
    _WORKER_VOCAB = vocab
    _WORKER_ADD_BLANK = add_blank
    _WORKER_SBV2_DIR = sbv2_dir
    if sbv2_dir not in sys.path:
        sys.path.insert(0, sbv2_dir)


def _g2p_one(text: str):
    from style_bert_vits2.constants import Languages
    from style_bert_vits2.models import commons
    from style_bert_vits2.nlp import clean_text, cleaned_text_to_sequence
    from style_bert_vits2.nlp.japanese.g2p import text_to_sep_kata

    try:
        norm_text, phones, tones, word2ph = clean_text(
            text, Languages.JP, use_jp_extra=True, raise_yomi_error=True
        )
        bert_text = "".join(text_to_sep_kata(norm_text, raise_yomi_error=True)[0])
        w2p = list(word2ph)
        if len(w2p) != len(bert_text) + 2:
            return None
        ph, tn, _ = cleaned_text_to_sequence(phones, tones, Languages.JP)
        c_ids = expand_char_ids(norm_text, w2p, _WORKER_VOCAB, _WORKER_ADD_BLANK)
        if _WORKER_ADD_BLANK:
            ph = commons.intersperse(ph, 0)
            tn = commons.intersperse(tn, 0)
            w2p = [w * 2 for w in w2p]
            w2p[0] += 1
        if len(c_ids) != len(ph) or sum(w2p) != len(ph):
            return None
        return (bert_text, ph, tn, c_ids, w2p)
    except Exception:
        return None


def apply_span_char_dropout(ch: torch.Tensor, drop_prob: float) -> torch.Tensor:
    """
    Vectorized GPU-friendly whole-character span dropout:
    Drops all interleaved phoneme frames belonging to the same character to `<unk>` (id=1)
    so `is_new_char` never receives artificial mid-character boundaries.
    """
    if drop_prob <= 0.0:
        return ch
    prev2 = F.pad(ch, (2, 0), value=0)[:, :-2]
    is_start = (ch != prev2) & (ch > 0)
    span_id = is_start.cumsum(dim=1)  # [B, T], values in [0, T]
    span_drop = torch.rand((ch.size(0), ch.size(1) + 1), device=ch.device) < drop_prob
    span_drop[:, 0] = False  # never drop leading padding span 0
    pos_drop = span_drop.gather(1, span_id) & (ch > 1)
    return torch.where(pos_drop, torch.ones_like(ch), ch)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Distill KotoContextNet and weld universal G_0_lite.safetensors")
    p.add_argument("--sbv2-dir", type=Path, default=None, help="Optional Style-Bert-VITS2 repo override (defaults to bundled kotolite/vendor/sbv2)")
    p.add_argument("--corpus-json", type=Path, required=True, help="Path to clean_modern_corpus_50k.json")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for G_0_lite.safetensors & char_vocab.json")
    p.add_argument("--raw-corpus-dir", type=Path, default=None, help="Optional dir with Aozora/Wiki raw files to expand reserve vocab to 6,000")
    p.add_argument("--char-vocab", type=Path, default=None, help="Optional existing char_vocab.json to lock exact ID mapping")
    p.add_argument("--epochs", type=int, default=25, help="Distillation epochs (default: 25)")
    p.add_argument("--batch-size", type=int, default=64, help="Distillation batch size (default: 64)")
    p.add_argument("--lr", type=float, default=1.5e-3, help="Peak learning rate (default: 1.5e-3)")
    p.add_argument("--min-lr", type=float, default=5e-5, help="Cosine min learning rate (default: 5e-5)")
    p.add_argument("--char-dropout", type=float, default=0.15, help="Character/span-level dropout probability")
    p.add_argument("--workers", type=int, default=16, help="CPU G2P worker count")
    p.add_argument("--offline", action="store_true", help="Set HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    from kotolite.vendor import ensure_sbv2_path
    sbv2_dir = ensure_sbv2_path(args.sbv2_dir)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.sbv2_dir is not None:
        os.chdir(sbv2_dir)

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from style_bert_vits2.constants import Languages
    from style_bert_vits2.models import utils
    from style_bert_vits2.models.hyper_parameters import HyperParameters
    from style_bert_vits2.models.models_jp_extra import SynthesizerTrn
    from style_bert_vits2.nlp import bert_models
    from style_bert_vits2.nlp.symbols import NUM_TONES, SYMBOLS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = json.loads(args.corpus_json.read_text(encoding="utf-8"))
    train_texts, val_texts = corpus["train"], corpus["val"]
    print(f"Loaded clean modern corpus: train={len(train_texts)}, val={len(val_texts)}", flush=True)

    if args.char_vocab is not None:
        char_vocab = json.loads(args.char_vocab.read_text(encoding="utf-8"))
        train_counter: Counter[str] = Counter()
        for t in train_texts:
            train_counter.update(t)
        unseen_ids = {cid for ch, cid in char_vocab.items() if cid >= 2 and train_counter[ch] == 0}
        print(f"Loaded locked char_vocab ({len(char_vocab)} chars, unseen_in_train={len(unseen_ids)})", flush=True)
    else:
        char_vocab, unseen_ids = build_release_char_vocab(
            train_texts, raw_corpus_dir=args.raw_corpus_dir, max_chars=6000
        )
    (out_dir / "char_vocab.json").write_text(json.dumps(char_vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    hps = HyperParameters.load_from_json(str(sbv2_dir / "configs" / "config_jp_extra.json"))

    print("[2a/4] Parallel CPU G2P before CUDA init...", flush=True)
    t0 = time.time()
    n_workers = min(args.workers, max(4, os.cpu_count() or 8))

    def run_g2p(texts: list[str], desc: str):
        tg0 = time.time()
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_g2p_worker,
            initargs=(char_vocab, hps.data.add_blank, str(sbv2_dir)),
        ) as ex:
            g2p_raw = list(
                tqdm(ex.map(_g2p_one, texts, chunksize=64), total=len(texts), desc=f"{desc} G2P({n_workers}c)")
            )
        valid = [r for r in g2p_raw if r is not None]
        skip = len(texts) - len(valid)
        valid.sort(key=lambda r: len(r[0]))
        print(f"{desc} G2P done in {time.time()-tg0:.1f}s: valid={len(valid)}, skip={skip}", flush=True)
        return valid, skip

    tr_valid, tr_skip = run_g2p(train_texts, "Train")
    va_valid, va_skip = run_g2p(val_texts, "Val")

    net_g = SynthesizerTrn(
        len(SYMBOLS), hps.data.filter_length // 2 + 1, hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        use_spk_conditioned_encoder=hps.model.use_spk_conditioned_encoder,
        use_noise_scaled_mas=hps.model.use_noise_scaled_mas,
        use_mel_posterior_encoder=hps.model.use_mel_posterior_encoder,
        use_duration_discriminator=False, use_wavlm_discriminator=False,
        inter_channels=hps.model.inter_channels, hidden_channels=hps.model.hidden_channels,
        filter_channels=hps.model.filter_channels, n_heads=hps.model.n_heads, n_layers=hps.model.n_layers,
        kernel_size=hps.model.kernel_size, p_dropout=hps.model.p_dropout, resblock=hps.model.resblock,
        resblock_kernel_sizes=hps.model.resblock_kernel_sizes, resblock_dilation_sizes=hps.model.resblock_dilation_sizes,
        upsample_rates=hps.model.upsample_rates, upsample_initial_channel=hps.model.upsample_initial_channel,
        upsample_kernel_sizes=hps.model.upsample_kernel_sizes, n_layers_q=hps.model.n_layers_q,
        use_spectral_norm=hps.model.use_spectral_norm, gin_channels=hps.model.gin_channels, slm=hps.model.slm,
    ).to(device)
    utils.safetensors.load_safetensors("pretrained_jp_extra/G_0.safetensors", net_g)
    net_g.eval()
    for p in net_g.parameters():
        p.requires_grad = False

    enc_p = net_g.enc_p
    bert_proj = enc_p.bert_proj
    zero_g = torch.zeros((1, hps.model.gin_channels, 1), device=device)

    print("[2b/4] Extracting DeBERTa -> G_0.bert_proj targets (Batched bf16 GPU)...", flush=True)
    bert_model = bert_models.load_model(Languages.JP)
    bert_models.transfer_model(Languages.JP, "cuda")
    bert_model.eval()
    tokenizer = bert_models.load_tokenizer(Languages.JP)

    def extract_gpu(valid: list, init_skip: int, desc: str, gpu_batch_size: int = 128):
        items = []
        skip = init_skip
        tb0 = time.time()
        with torch.no_grad():
            for i in tqdm(range(0, len(valid), gpu_batch_size), desc=f"{desc} DeBERTa(bf16,bs={gpu_batch_size})"):
                chunk = valid[i : i + gpu_batch_size]
                batch_texts = [r[0] for r in chunk]
                inputs = tokenizer(batch_texts, return_tensors="pt", padding=True)
                att_lens = inputs["attention_mask"].sum(dim=1).tolist()
                inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hidden = bert_model(**inputs, output_hidden_states=True)["hidden_states"][-3]
                proj_char = bert_proj(hidden.float().transpose(1, 2)).transpose(1, 2)

                for j, (_, ph, tn, c_ids, w2p) in enumerate(chunk):
                    if int(att_lens[j]) != len(w2p):
                        skip += 1
                        continue
                    w2p_t = torch.tensor(w2p, device=device, dtype=torch.long)
                    tg = torch.repeat_interleave(proj_char[j, : len(w2p)], w2p_t, dim=0).half().cpu()
                    if tg.shape[0] != len(ph):
                        skip += 1
                        continue
                    items.append((
                        torch.tensor(ph, dtype=torch.int16),
                        torch.tensor(tn, dtype=torch.int16),
                        torch.tensor(c_ids, dtype=torch.int16),
                        tg,
                    ))
        print(f"{desc} DeBERTa GPU done in {time.time()-tb0:.1f}s: kept={len(items)}, total_skip={skip}", flush=True)
        return items

    tr_items = extract_gpu(tr_valid, tr_skip, "Train")
    va_items = extract_gpu(va_valid, va_skip, "Val")
    print(f"Total extraction finished in {time.time()-t0:.1f}s!", flush=True)

    del bert_model
    bert_models.__loaded_models.clear()
    torch.cuda.empty_cache()

    print("[3/4] Training KotoContextNet v3 Release (pack_padded BiGRU + span char_dropout + GRN)...", flush=True)
    torch.manual_seed(42)
    student = KotoContextNet(
        n_vocab=len(SYMBOLS), n_tones=NUM_TONES, n_chars=len(char_vocab),
        char_emb_dim=64, d_model=384, out_dim=192,
    ).to(device)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"KotoContextNet v3 params: {n_params/1e6:.2f}M ({n_params*4/1024/1024:.2f} MB FP32)", flush=True)

    orig_proj = enc_p.bert_proj
    enc_p.bert_proj = nn.Identity()

    def run_frozen_enc_p(ph, x_len, tn, bert_192):
        b = ph.shape[0]
        lang = torch.zeros_like(ph)
        g_in = zero_g.expand(b, -1, -1)
        style_zero = torch.zeros((b, 256), device=device, dtype=bert_192.dtype)
        _, m_p, logs_p, _ = enc_p(ph, x_len, tn, lang, bert_192.transpose(1, 2), style_zero, g=g_in)
        return m_p, logs_p

    epochs = args.epochs
    batch_size = args.batch_size
    steps_per_ep = math.ceil(len(tr_items) / batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = steps_per_ep

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    opt = torch.optim.AdamW(
        student.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda")
    )

    def set_lr(step: int) -> None:
        if step < warmup_steps:
            lr = args.lr * (step + 1) / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

    def make_batch(batch_items, char_dropout: float = 0.0):
        mt = max(x[0].shape[0] for x in batch_items)
        b = len(batch_items)
        ph = torch.zeros((b, mt), dtype=torch.int16)
        tn = torch.zeros((b, mt), dtype=torch.int16)
        ch = torch.zeros((b, mt), dtype=torch.int16)
        tg = torch.zeros((b, mt, 192), dtype=torch.float16)
        mk = torch.zeros((b, mt), dtype=torch.float32)
        xl_cpu = torch.zeros(b, dtype=torch.long)
        for i, (p, t, c, g) in enumerate(batch_items):
            n = p.shape[0]
            ph[i, :n] = p
            tn[i, :n] = t
            ch[i, :n] = c
            tg[i, :n] = g
            mk[i, :n] = 1.0
            xl_cpu[i] = n
        ph_g = ph.to(device, non_blocking=True).long()
        tn_g = tn.to(device, non_blocking=True).long()
        ch_g = ch.to(device, non_blocking=True).long()
        if char_dropout > 0.0:
            ch_g = apply_span_char_dropout(ch_g, char_dropout)
        tg_g = tg.to(device, non_blocking=True).float()
        mk_g = mk.to(device, non_blocking=True)
        xl_g = xl_cpu.to(device, non_blocking=True)
        return ph_g, tn_g, ch_g, tg_g, mk_g, xl_g, xl_cpu

    rng = np.random.default_rng(42)
    t1 = time.time()
    best_cos, best_state = -1.0, None
    history = []
    global_step = 0

    for ep in range(1, epochs + 1):
        student.train()
        order = rng.permutation(len(tr_items))
        for i in range(0, len(order), batch_size):
            set_lr(global_step)
            ph, tn, ch, tg, mk, xl, xl_cpu = make_batch(
                [tr_items[j] for j in order[i : i + batch_size]],
                char_dropout=args.char_dropout,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = student(ph, tn, ch, mask=mk, lengths=xl_cpu)
                mse = (((pred - tg) ** 2).mean(dim=-1) * mk).sum() / mk.sum()
                cos = ((1.0 - F.cosine_similarity(pred.float(), tg.float(), dim=-1)) * mk).sum() / mk.sum()

                mk_d = mk[:, 1:] * mk[:, :-1]
                d_pred = pred[:, 1:, :] - pred[:, :-1, :]
                d_tg = tg[:, 1:, :] - tg[:, :-1, :]
                delta_l1 = ((d_pred - d_tg).abs().mean(dim=-1) * mk_d).sum() / mk_d.sum().clamp(min=1.0)

                if global_step % 2 == 0:
                    with torch.no_grad():
                        m_tg, logs_tg = run_frozen_enc_p(ph, xl, tn, tg)
                    m_pr, logs_pr = run_frozen_enc_p(ph, xl, tn, pred)
                    mk_c = mk.unsqueeze(1)
                    prior_l1 = (
                        ((m_pr - m_tg).abs() * mk_c).sum() + ((logs_pr - logs_tg).abs() * mk_c).sum()
                    ) / (mk_c.sum() * 192.0 * 2.0)
                    loss = mse + 0.8 * cos + 0.3 * delta_l1 + 1.0 * prior_l1
                else:
                    loss = mse + 0.8 * cos + 0.3 * delta_l1

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            global_step += 1

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            student.eval()
            vmse_s, vcos_s, vprior_m_s, vprior_logs_s, vtok = 0.0, 0.0, 0.0, 0.0, 0.0
            with torch.no_grad():
                for i in range(0, len(va_items), 64):
                    ph, tn, ch, tg, mk, xl, xl_cpu = make_batch(va_items[i : i + 64], char_dropout=0.0)
                    pred = student(ph, tn, ch, mask=mk, lengths=xl_cpu)
                    tok = float(mk.sum().item())
                    vmse_s += float((((pred - tg) ** 2).mean(dim=-1) * mk).sum().item())
                    vcos_s += float((F.cosine_similarity(pred, tg, dim=-1) * mk).sum().item())
                    m_tg, logs_tg = run_frozen_enc_p(ph, xl, tn, tg)
                    m_pr, logs_pr = run_frozen_enc_p(ph, xl, tn, pred)
                    mk_c = mk.unsqueeze(1)
                    vprior_m_s += float(((m_pr - m_tg).abs() * mk_c).sum().item()) / 192.0
                    vprior_logs_s += float(((logs_pr - logs_tg).abs() * mk_c).sum().item()) / 192.0
                    vtok += tok
            vmse = vmse_s / vtok
            vcos = vcos_s / vtok
            vprior_m = vprior_m_s / vtok
            vprior_logs = vprior_logs_s / vtok
            print(
                f"Epoch {ep:2d}/{epochs} ({time.time()-t1:5.1f}s) | "
                f"val_mse={vmse:.4f} val_cos={vcos:.4f} "
                f"val_prior_m_l1={vprior_m:.4f} val_prior_logs_l1={vprior_logs:.4f}",
                flush=True,
            )
            history.append({
                "epoch": ep,
                "val_mse": round(vmse, 4),
                "val_cos": round(vcos, 4),
                "val_prior_m_l1": round(vprior_m, 4),
                "val_prior_logs_l1": round(vprior_logs, 4),
            })
            if vcos > best_cos:
                best_cos = vcos
                best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
                torch.save(best_state, out_dir / "koto_context_v3_release.pt")

    enc_p.bert_proj = orig_proj

    if unseen_ids and best_state is not None:
        emb_w = best_state["char_emb.weight"]
        unk_vec = emb_w[1].clone()
        for cid in unseen_ids:
            emb_w[cid] = unk_vec
        print(f"Initialized {len(unseen_ids)} unseen reserve vocab slots to learned <unk> vector.", flush=True)

    print("[4/4] Welding KotoContextNet v3 Release into universal G_0_lite.safetensors...", flush=True)
    torch.save(best_state, out_dir / "koto_context_v3_release.pt")

    g0_tensors = load_safetensors_raw("pretrained_jp_extra/G_0.safetensors")
    g0_lite = {k: v for k, v in g0_tensors.items() if not k.startswith("enc_p.bert_proj.")}
    for k, v in best_state.items():
        g0_lite[f"enc_p.koto_context.{k}"] = v.contiguous()

    g0_lite_path = out_dir / "G_0_lite.safetensors"
    save_safetensors_raw(g0_lite, str(g0_lite_path))

    metrics = {
        "version": "v3_release_6k_boundary_grn_packed_span",
        "train_sentences": len(tr_items),
        "val_sentences": len(va_items),
        "char_vocab_size": len(char_vocab),
        "unseen_reserve_chars_init_to_unk": len(unseen_ids),
        "koto_context_params": n_params,
        "koto_context_mb_fp32": round(n_params * 4 / (1024 * 1024), 2),
        "best_val_cos": round(best_cos, 4),
        "g0_lite_size_mb": round(g0_lite_path.stat().st_size / (1024 * 1024), 1),
        "history": history,
    }
    (out_dir / "distill_g0_lite_v3_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"ALL DONE! Saved {g0_lite_path} ({metrics['g0_lite_size_mb']} MB), best_val_cos={best_cos:.4f}", flush=True)


if __name__ == "__main__":
    main()
