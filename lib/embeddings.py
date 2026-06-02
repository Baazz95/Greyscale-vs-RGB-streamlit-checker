"""Embedding parsing helpers (CSV strings and Supabase responses)."""

from __future__ import annotations

import json

import numpy as np

EXPECTED_DIM = 512


def parse_embedding(value: object) -> np.ndarray | None:
    """Parse a JSON-array string (or list) into a float32 numpy array, or None."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, list):
        if len(value) == 0:
            return None
        return np.asarray(value, dtype=np.float32)
    text = str(value).strip()
    if not text:
        return None
    try:
        arr = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(arr, list) or len(arr) == 0:
        return None
    return np.asarray(arr, dtype=np.float32)


def l2_normalize_rows(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2-normalize a (N, D) matrix in-place safe."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms < eps, 1.0, norms)
    return matrix / norms
