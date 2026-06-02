"""Paginated Supabase reads for gallery embeddings and asset metadata."""

from __future__ import annotations

import json
import os
import time
from typing import Iterable

import numpy as np

from .embeddings import EXPECTED_DIM, parse_embedding

GALLERY_TABLE = "product_image_embeddings_grayscale"
ASSETS_TABLE = "assets"


def get_supabase_client():
    try:
        from supabase import create_client
    except ImportError as exc:
        raise RuntimeError(
            "supabase package not installed. Run: pip install -r requirements.txt"
        ) from exc

    url = os.environ.get("SUPABASE_URL") or os.environ.get("NEXT_PUBLIC_SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError(
            "Missing SUPABASE_URL/NEXT_PUBLIC_SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY in env"
        )
    return create_client(url, key)


def _vectors_from_row(row: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
    rgb = parse_embedding(row.get("embedding"))
    gray = parse_embedding(row.get("grayscale_embedding"))
    if rgb is not None and rgb.shape[0] != EXPECTED_DIM:
        rgb = None
    if gray is not None and gray.shape[0] != EXPECTED_DIM:
        gray = None
    return rgb, gray


def fetch_gallery(
    client,
    page_size: int = 500,
    max_retries: int = 3,
    on_progress=None,
) -> dict[str, np.ndarray | list[str]]:
    """Fetch all reference-row gallery embeddings into memory.

    Returns dict with keys:
      asset_ids : np.ndarray[str] shape (N,)
      rgb       : np.ndarray[float32] shape (N, 512)
      gray      : np.ndarray[float32] shape (N, 512)
    """
    asset_ids: list[str] = []
    rgb_rows: list[np.ndarray] = []
    gray_rows: list[np.ndarray] = []
    dropped = 0

    offset = 0
    while True:
        attempt = 0
        while True:
            try:
                res = (
                    client.table(GALLERY_TABLE)
                    .select("asset_id, embedding, grayscale_embedding")
                    .eq("is_onboarding_asset", False)
                    .eq("embedding_type", "reference")
                    .eq("view_index", 0)
                    .order("asset_id")
                    .range(offset, offset + page_size - 1)
                    .execute()
                )
                break
            except Exception as exc:  # noqa: BLE001
                attempt += 1
                if attempt >= max_retries:
                    raise
                time.sleep(2 ** attempt)

        data = res.data or []
        if not data:
            break

        for row in data:
            rgb, gray = _vectors_from_row(row)
            aid = row.get("asset_id")
            if not aid or rgb is None or gray is None:
                dropped += 1
                continue
            asset_ids.append(str(aid))
            rgb_rows.append(rgb)
            gray_rows.append(gray)

        if on_progress:
            on_progress(len(asset_ids), dropped)

        if len(data) < page_size:
            break
        offset += page_size

    if not asset_ids:
        raise RuntimeError("Gallery fetch returned 0 valid rows")

    return {
        "asset_ids": np.asarray(asset_ids, dtype=object),
        "rgb": np.vstack(rgb_rows).astype(np.float32, copy=False),
        "gray": np.vstack(gray_rows).astype(np.float32, copy=False),
        "dropped": dropped,
    }


def _first_reference_url(raw: object) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str) and item.strip():
                return item.strip()
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, str) and item.strip():
                return item.strip()
    return None


def fetch_asset_metadata(
    client,
    asset_ids: Iterable[str],
    chunk_size: int = 200,
    max_retries: int = 3,
) -> dict[str, dict]:
    """Fetch product_name + first reference URL for the given asset ids.

    Tries the `assets` table first (gallery rows are completed products),
    then falls back to `onboarding_assets` for any still missing.
    """
    ids = [str(x) for x in asset_ids if x]
    ids = list(dict.fromkeys(ids))
    out: dict[str, dict] = {}

    ASSETS_COLS = "id, product_name, reference, preview_image, preview_images"
    ONBOARDING_COLS = "id, product_name, reference, preview_images"

    def _run(table: str, select_cols: str, missing: list[str]) -> None:
        for i in range(0, len(missing), chunk_size):
            chunk = missing[i : i + chunk_size]
            attempt = 0
            while True:
                try:
                    res = (
                        client.table(table)
                        .select(select_cols)
                        .in_("id", chunk)
                        .execute()
                    )
                    break
                except Exception:  # noqa: BLE001
                    attempt += 1
                    if attempt >= max_retries:
                        raise
                    time.sleep(2 ** attempt)
            for row in res.data or []:
                aid = str(row.get("id"))
                ref_url = _first_reference_url(row.get("reference"))
                if not ref_url:
                    preview = row.get("preview_image")
                    if preview:
                        ref_url = str(preview)
                    else:
                        previews = row.get("preview_images")
                        if isinstance(previews, list) and previews:
                            first = previews[0]
                            if isinstance(first, str):
                                ref_url = first
                out[aid] = {
                    "product_name": row.get("product_name"),
                    "image_url": ref_url,
                }

    _run(ASSETS_TABLE, ASSETS_COLS, ids)
    missing = [i for i in ids if i not in out]
    if missing:
        _run("onboarding_assets", ONBOARDING_COLS, missing)

    return out
