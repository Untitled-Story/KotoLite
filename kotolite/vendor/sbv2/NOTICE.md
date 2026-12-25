# Vendored Style-Bert-VITS2 Subset

This directory contains a minimal, unmodified subset of Python modules from:

- **Repository:** `https://github.com/litagin02/Style-Bert-VITS2`
- **Commit:** `66de777e06392c0f313600be03c43ef96658b244`
- **License:** AGPL-3.0 (see [`LICENSE`](LICENSE) in this directory)

Only the Japanese frontend (`style_bert_vits2/nlp/japanese/*`, `symbols.py`), model definitions (`models_jp_extra.py` and its dependencies), loss/mel/data utilities (`losses.py`, `mel_processing.py`, `data_utils.py`, `config.py`), and `bert_models.py` (for optional distillation reproduction) are included. Non-Japanese dictionaries, WebUI/API servers, and model weights are excluded.

All files are preserved verbatim from upstream except three minimal decoupling patches:
1. `style_bert_vits2/logging.py`: adds a stdlib `logging` fallback when `loguru` is not installed.
2. `style_bert_vits2/nlp/japanese/g2p.py`: loads `bert_models` lazily with a `list(word)` character-split fallback when `transformers` is not installed, enabling zero-`torch` / zero-`transformers` pure ONNX inference.
3. `config.py`: resolves `configs/default_paths.yml`, `configs/paths.yml`, `default_config.yml`, and `config.yml` relative to the vendored directory so standalone training works from any working directory (with `configs/default_paths.yml` and `default_config.yml` bundled verbatim from upstream).
