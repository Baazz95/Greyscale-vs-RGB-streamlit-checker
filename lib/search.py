"""Cosine-similarity top-k search over an in-memory gallery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TopMatch:
    gallery_index: int
    similarity: float


def top1_excluding_self(
    query_vec: np.ndarray,
    gallery_normalized: np.ndarray,
    gallery_asset_ids: np.ndarray,
    self_asset_id: str,
) -> TopMatch | None:
    """Return top-1 match by cosine similarity, skipping any row matching self_asset_id.

    `query_vec` must be already L2-normalized (1D, length D).
    `gallery_normalized` must be row-normalized (N, D).
    """
    if gallery_normalized.shape[0] == 0:
        return None

    sims = gallery_normalized @ query_vec
    order = np.argsort(-sims)
    for idx in order:
        if gallery_asset_ids[idx] == self_asset_id:
            continue
        return TopMatch(gallery_index=int(idx), similarity=float(sims[idx]))
    return None
