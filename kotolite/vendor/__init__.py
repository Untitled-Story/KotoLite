"""Helpers for resolving the vendored minimal Style-Bert-VITS2 subset."""
from __future__ import annotations

import sys
from pathlib import Path

SBV2_VENDOR_DIR = Path(__file__).resolve().parent / "sbv2"


def ensure_sbv2_path(sbv2_dir: Path | None = None) -> Path:
    """Insert an explicit Style-Bert-VITS2 override or the bundled vendor subset onto sys.path."""
    target = sbv2_dir.resolve() if sbv2_dir is not None else SBV2_VENDOR_DIR
    target_str = str(target)
    if target_str not in sys.path:
        sys.path.insert(0, target_str)
    return target
