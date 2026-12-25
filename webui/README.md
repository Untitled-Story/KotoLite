# KotoLite WebUI

Minimal CPU-only Gradio inference WebUI for KotoLite ONNX models. Uses the bundled Japanese G2P frontend (`kotolite/vendor/sbv2/`), requiring no `torch`, `transformers`, `DeBERTa`, or external `Style-Bert-VITS2` checkout.

## Install Dependencies

Dependencies are isolated from the repository root. A dedicated virtual environment is recommended:

```bash
pip install -r webui/requirements.txt
```

## Launch

```bash
python webui/app.py \
  --models-dir /path/to/onnx_models \
  --char-vocab /path/to/char_vocab.json
```

### CLI Options

| Option | Description | Default |
| :--- | :--- | :--- |
| `--models-dir` | Directory scanned recursively for `*.onnx` models (excludes `*.fp32.onnx`) | `None` |
| `--onnx` | Explicit path to a single `.onnx` model | `None` |
| `--style-vectors` | Default style vector file (`.npy` / `.npz`) | Auto-detected next to `.onnx` (`*_anchors.npy`, `anchors.npy`, `style_vectors.npy`) |
| `--char-vocab` | Path to `char_vocab.json` | Auto-detected at repository root if present |
| `--threads` | ONNX Runtime CPU thread count | `4` |
| `--host` / `--port` | Bind host / port | `127.0.0.1` / `7860` |
| `--share` | Create a public Gradio share link | `False` |
| `--sbv2-dir` | Optional external `Style-Bert-VITS2` path overriding the bundled subset | `None` |

If `--models-dir` is omitted at startup, `.onnx`, style vector, and `char_vocab.json` files can be uploaded directly inside the UI under the collapsible parameters/files section.

## Output

Plays synthesized `44.1 kHz` audio and reports model size (`MiB`), audio duration, G2P time, inference latency, `RTF`, and phoneme sequence length.
