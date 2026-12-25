"""Learning-rate helpers for KotoLite fine-tuning."""
from __future__ import annotations

import math


def decoder_lr_factor(
    step: int,
    decay_start: int,
    decay_end: int,
    min_factor: float = 0.1,
) -> float:
    """Clamped three-stage linear multiplier for decoder LR.

    - ``step <= decay_start``: returns ``1.0``.
    - ``step >= decay_end``: returns ``min_factor``.
    - In between: linearly interpolates from ``1.0`` down to ``min_factor``.

    Always clamped to ``[min_factor, 1.0]`` so it can never turn negative.
    """
    if not (0.0 <= min_factor <= 1.0):
        raise ValueError(f"min_factor must be in [0.0, 1.0], got {min_factor}")
    if decay_end < decay_start:
        raise ValueError(f"decay_end ({decay_end}) must be >= decay_start ({decay_start})")
    if step >= decay_end:
        return min_factor
    if step <= decay_start:
        return 1.0
    progress = (step - decay_start) / (decay_end - decay_start)
    return 1.0 - (1.0 - min_factor) * progress


def resolve_decay_bounds(
    *,
    steps_per_epoch: int,
    decay_start: int | None = None,
    decay_end: int | None = None,
    decay_start_epoch: float | None = None,
    decay_end_epoch: float | None = None,
) -> tuple[int, int] | None:
    """Resolve decoder decay bounds from either step counts or epochs.

    Returns ``None`` when no decay bounds are provided.
    """
    using_steps = (decay_start is not None) or (decay_end is not None)
    using_epochs = (decay_start_epoch is not None) or (decay_end_epoch is not None)
    if using_steps and using_epochs:
        raise ValueError("Specify decoder decay bounds using steps OR epochs, not both.")
    if not using_steps and not using_epochs:
        return None
    if using_epochs:
        if decay_start_epoch is None or decay_end_epoch is None:
            raise ValueError("Both decay_start_epoch and decay_end_epoch must be set.")
        if steps_per_epoch <= 0:
            raise ValueError(f"steps_per_epoch must be > 0, got {steps_per_epoch}")
        start = int(math.floor(decay_start_epoch * steps_per_epoch + 0.5))
        end = int(math.floor(decay_end_epoch * steps_per_epoch + 0.5))
    else:
        if decay_start is None or decay_end is None:
            raise ValueError("Both decay_start and decay_end must be set.")
        start, end = int(decay_start), int(decay_end)
    if start < 0:
        raise ValueError(f"decay_start must be >= 0, got {start}")
    if end < start:
        raise ValueError(f"decay_end ({end}) must be >= decay_start ({start})")
    return start, end
