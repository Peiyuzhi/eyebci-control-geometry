"""Random projection in the development covariance whitening metric."""
from __future__ import annotations
import numpy as np


def roots(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return symmetric square root and inverse square root of SPD covariance."""
    values, vectors = np.linalg.eigh(r)
    if np.any(values <= 0) or not np.all(np.isfinite(values)):
        raise ValueError('R must be positive definite')
    return ((vectors * np.sqrt(values)) @ vectors.T,
            (vectors * (1 / np.sqrt(values))) @ vectors.T)


def matched_random(r: np.ndarray, euclidean: np.ndarray) -> np.ndarray:
    """Map the same random orthogonal projector through development whitening."""
    sqrt, inverse = roots(r)
    return sqrt @ euclidean @ inverse


def diagnostics(m: np.ndarray, r: np.ndarray, k: int) -> dict:
    """Assert rank, idempotence and R-metric self-adjointness."""
    sqrt, inverse = roots(r)
    white = inverse @ m @ sqrt
    result = {
        'rank': int(np.linalg.matrix_rank(m)),
        'trace': float(np.trace(m)),
        'idempotence_relative': float(np.linalg.norm(m @ m - m) / np.linalg.norm(m)),
        'metric_relative': float(np.linalg.norm(m @ r - r @ m.T) / np.linalg.norm(m @ r)),
        'whitened_symmetry_relative': float(np.linalg.norm(white - white.T) / np.linalg.norm(white)),
        'spectral_norm': float(np.linalg.norm(m, 2)),
        'euclidean_asymmetry': float(np.linalg.norm(m - m.T)),
    }
    assert result['rank'] == len(r) - k
    assert abs(result['trace'] - (len(r) - k)) < 1e-8
    for name in ('idempotence_relative', 'metric_relative', 'whitened_symmetry_relative'):
        assert result[name] < 1e-8, (name, result[name])
    return result
