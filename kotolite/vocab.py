"""
Zero-tokenizer Japanese character vocabulary and frontend word2ph expander.
Designed so mobile apps only need a tiny JSON lookup table (~50KB) and zero
dynamic gather/repeat ops inside the ONNX graph.
"""
from collections import Counter
import json
from pathlib import Path

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1


def guaranteed_modern_japanese_chars() -> list[str]:
    """
    Core modern Japanese character set guaranteed to exist in every KotoLite
    release char_vocab.json: full Hiragana, full Katakana, modern punctuation,
    expressive dialogue symbols, and ASCII/digits.
    """
    chars: list[str] = []
    # Hiragana (ぁ..ん + ゔ)
    chars.extend(chr(c) for c in range(0x3041, 0x3097))
    # Katakana (ァ..ヶ + ヴ)
    chars.extend(chr(c) for c in range(0x30A1, 0x30FB))
    # Modern Japanese punctuation, dialogue & expressive symbols
    chars.extend(
        list(
            "、。！？…〜ー・「」『』（）【】《》―‐－：；，．♪♡♥☆★"
            "!?.,-~:;()'\"/ "
            "0123456789０１２３４５６７８９"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        )
    )
    return chars


def build_char_vocab(
    texts: list[str],
    max_chars: int = 6000,
    extra_freq_counter: Counter[str] | None = None,
) -> dict[str, int]:
    """
    Build a fixed-size Japanese character vocabulary with guaranteed modern
    kana/punctuation/symbols first, then top-frequency modern kanji/chars up to max_chars.
    """
    counter: Counter[str] = Counter()
    for t in texts:
        counter.update(t)
    if extra_freq_counter is not None:
        counter.update(extra_freq_counter)

    vocab: dict[str, int] = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for ch in guaranteed_modern_japanese_chars():
        if ch not in vocab and len(vocab) < max_chars:
            vocab[ch] = len(vocab)
    for ch, _ in counter.most_common():
        if len(vocab) >= max_chars:
            break
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def save_char_vocab(vocab: dict[str, int], path: str | Path) -> None:
    Path(path).write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")


def load_char_vocab(path: str | Path) -> dict[str, int]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def intersperse(lst: list[int], item: int = 0) -> list[int]:
    result = [item] * (len(lst) * 2 + 1)
    result[1::2] = lst
    return result


def expand_char_ids(
    norm_text: str,
    word2ph: list[int],
    char_vocab: dict[str, int],
    add_blank: bool = True,
) -> list[int]:
    """
    Expand normalized Japanese characters to phoneme length using word2ph.
    Blank positions (when add_blank=True) are filled with PAD_ID=0 so the model
    cleanly distinguishes active phoneme frames from blank separators.
    """
    chars = list(norm_text)
    if len(word2ph) == len(chars) + 2:
        aligned_chars = [PAD_TOKEN] + chars + [PAD_TOKEN]
    elif len(word2ph) == len(chars):
        aligned_chars = chars
    else:
        aligned_chars = ([PAD_TOKEN] + chars + [PAD_TOKEN])[: len(word2ph)]
        while len(aligned_chars) < len(word2ph):
            aligned_chars.append(PAD_TOKEN)

    ids: list[int] = []
    for ch, rep in zip(aligned_chars, word2ph):
        cid = PAD_ID if ch == PAD_TOKEN else char_vocab.get(ch, UNK_ID)
        ids.extend([cid] * rep)

    if add_blank:
        ids = intersperse(ids, PAD_ID)
    return ids
