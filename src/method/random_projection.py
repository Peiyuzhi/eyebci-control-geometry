"""Fixed-rank random projection control."""

from __future__ import annotations

import numpy as np


def fixed_rank_random_projection(
    n_channels: int,
    n_remove: int,
    *,
    seed: int,
) -> np.ndarray:
    """Return an orthogonal projector that removes exactly ``n_remove`` axes."""
    if n_channels < 2:
        raise ValueError("n_channels must be at least two")
    if not 0 < n_remove < n_channels:
        raise ValueError("n_remove must be between one and n_channels - 1")
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.standard_normal((n_channels, n_channels)))
    kept = basis[:, n_remove:]
    return kept @ kept.T
