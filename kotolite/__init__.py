"""KotoLite: 73 MiB single-file Japanese character TTS — BERT-free, 44.1 kHz, and fast on CPU."""

from kotolite.vocab import build_char_vocab, expand_char_ids, load_char_vocab, save_char_vocab

__version__ = "1.0.0"

__all__ = [
    "KotoContextNet",
    "RoPESwiGLUBlock",
    "build_char_vocab",
    "expand_char_ids",
    "load_char_vocab",
    "save_char_vocab",
]


def __getattr__(name: str):
    if name in ("KotoContextNet", "RoPESwiGLUBlock"):
        from kotolite import context_net

        return getattr(context_net, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
