"""One-time online batch: RGB vs grayscale top-1 search against the full Supabase gallery.

Steps:
  1. Load 1,484 queries from assets300perclient.csv (embeddings + reference URL already present).
  2. Stream all gallery reference embeddings into RAM from Supabase (no images, no parquet by default).
  3. Cosine top-1 per query, separately for RGB and grayscale, excluding self.
  4. Enrich winning matches with product_name + first reference image URL.
  5. Write data/results.parquet (and a summary.json).

After this finishes you can run `streamlit run app.py` fully offline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from lib.embeddings import EXPECTED_DIM, l2_normalize_rows, parse_embedding  # noqa: E402
from lib.search import top1_excluding_self  # noqa: E402
from lib.supabase_fetch import (  # noqa: E402
    fetch_asset_metadata,
    fetch_gallery,
    get_supabase_client,
)

DEFAULT_CSV = THIS_DIR / "assets300perclient.csv"
DEFAULT_OUT = THIS_DIR / "data" / "results.parquet"
DEFAULT_SUMMARY = THIS_DIR / "data" / "summary.json"


def load_queries(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {
        "asset_id",
        "embedding_rgb_text",
        "embedding_gray_text",
        "asset_reference_raw",
        "asset_product_name",
    }
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"CSV missing required columns: {missing}")
    return df


def first_url(raw: object) -> str | None:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, str) and item.strip():
                return item.strip()
    return None


def build_query_matrices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[int]]:
    rgb_rows: list[np.ndarray] = []
    gray_rows: list[np.ndarray] = []
    valid_indices: list[int] = []

    for idx, row in df.iterrows():
        rgb = parse_embedding(row.get("embedding_rgb_text"))
        gray = parse_embedding(row.get("embedding_gray_text"))
        if rgb is None or gray is None:
            continue
        if rgb.shape[0] != EXPECTED_DIM or gray.shape[0] != EXPECTED_DIM:
            continue
        rgb_rows.append(rgb)
        gray_rows.append(gray)
        valid_indices.append(idx)

    if not valid_indices:
        raise RuntimeError("No valid query embeddings parsed from CSV")

    return (
        np.vstack(rgb_rows).astype(np.float32, copy=False),
        np.vstack(gray_rows).astype(np.float32, copy=False),
        valid_indices,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--page-size", type=int, default=500)
    parser.add_argument("--enrich-chunk-size", type=int, default=200)
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv(THIS_DIR / ".env")
    except ImportError:
        pass

    if not args.csv.is_file():
        print(f"Query CSV not found: {args.csv}", file=sys.stderr)
        return 1

    print(f"[1/5] Loading queries from {args.csv} ...")
    df = load_queries(args.csv)
    Q_rgb, Q_gray, valid_idx = build_query_matrices(df)
    Q_rgb = l2_normalize_rows(Q_rgb)
    Q_gray = l2_normalize_rows(Q_gray)
    print(f"      Parsed {len(valid_idx)} valid queries (of {len(df)} rows)")

    print("[2/5] Connecting to Supabase and fetching gallery (paginated) ...")
    client = get_supabase_client()
    t0 = time.time()

    def progress(n_ok: int, n_dropped: int) -> None:
        print(f"      gallery rows fetched: {n_ok}  (dropped: {n_dropped})", end="\r")

    gallery = fetch_gallery(client, page_size=args.page_size, on_progress=progress)
    print()
    n_gallery = gallery["asset_ids"].shape[0]
    print(f"      Gallery loaded: {n_gallery} rows in {time.time() - t0:.1f}s")

    G_rgb = l2_normalize_rows(gallery["rgb"])
    G_gray = l2_normalize_rows(gallery["gray"])
    gallery_ids = gallery["asset_ids"]

    print("[3/5] Running cosine top-1 (RGB and grayscale) ...")
    sims_rgb = Q_rgb @ G_rgb.T
    sims_gray = Q_gray @ G_gray.T

    results: list[dict] = []
    for local_i, df_idx in enumerate(valid_idx):
        query_row = df.iloc[df_idx]
        self_id = str(query_row["asset_id"])

        rgb_row = sims_rgb[local_i]
        gray_row = sims_gray[local_i]
        order_rgb = np.argsort(-rgb_row)
        order_gray = np.argsort(-gray_row)

        rgb_match = None
        for gi in order_rgb:
            if gallery_ids[gi] != self_id:
                rgb_match = (int(gi), float(rgb_row[gi]))
                break

        gray_match = None
        for gi in order_gray:
            if gallery_ids[gi] != self_id:
                gray_match = (int(gi), float(gray_row[gi]))
                break

        results.append(
            {
                "query_asset_id": self_id,
                "query_client": query_row.get("client"),
                "query_product_name": query_row.get("asset_product_name")
                or query_row.get("emb_product_name"),
                "query_image_url": first_url(query_row.get("asset_reference_raw")),
                "rgb_match_asset_id": str(gallery_ids[rgb_match[0]]) if rgb_match else None,
                "rgb_similarity": rgb_match[1] if rgb_match else None,
                "gray_match_asset_id": str(gallery_ids[gray_match[0]]) if gray_match else None,
                "gray_similarity": gray_match[1] if gray_match else None,
            }
        )

    print(f"      Search done for {len(results)} queries")

    checkpoint = args.out.with_suffix(".raw.parquet")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_parquet(checkpoint, index=False)
    print(f"      Checkpoint (pre-enrichment) written: {checkpoint}")

    print("[4/5] Enriching match metadata (names + image URLs) ...")
    winner_ids = set()
    for r in results:
        if r["rgb_match_asset_id"]:
            winner_ids.add(r["rgb_match_asset_id"])
        if r["gray_match_asset_id"]:
            winner_ids.add(r["gray_match_asset_id"])
    print(f"      Unique winner assets: {len(winner_ids)}")

    meta = fetch_asset_metadata(client, winner_ids, chunk_size=args.enrich_chunk_size)

    for r in results:
        rgb_id = r.get("rgb_match_asset_id")
        gray_id = r.get("gray_match_asset_id")
        rgb_meta = meta.get(rgb_id, {}) if rgb_id else {}
        gray_meta = meta.get(gray_id, {}) if gray_id else {}
        r["rgb_product_name"] = rgb_meta.get("product_name")
        r["rgb_image_url"] = rgb_meta.get("image_url")
        r["gray_product_name"] = gray_meta.get("product_name")
        r["gray_image_url"] = gray_meta.get("image_url")
        r["top1_agree"] = bool(rgb_id and gray_id and rgb_id == gray_id)

    print("[5/5] Writing results ...")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(results)
    out_df.to_parquet(args.out, index=False)

    rgb_sims = out_df["rgb_similarity"].dropna()
    gray_sims = out_df["gray_similarity"].dropna()
    summary = {
        "queries_total": int(len(df)),
        "queries_searched": int(len(results)),
        "gallery_rows": int(n_gallery),
        "top1_agreement_count": int(out_df["top1_agree"].sum()),
        "top1_agreement_pct": float(out_df["top1_agree"].mean()) if len(out_df) else 0.0,
        "disagreement_count": int((~out_df["top1_agree"]).sum()),
        "rgb_similarity_mean": float(rgb_sims.mean()) if len(rgb_sims) else None,
        "rgb_similarity_median": float(rgb_sims.median()) if len(rgb_sims) else None,
        "gray_similarity_mean": float(gray_sims.mean()) if len(gray_sims) else None,
        "gray_similarity_median": float(gray_sims.median()) if len(gray_sims) else None,
        "unique_winner_assets": int(len(winner_ids)),
        "metadata_resolved": int(len(meta)),
    }
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nDone.")
    print(f"  Results : {args.out}")
    print(f"  Summary : {args.summary}")
    print(f"  Agreement: {summary['top1_agreement_pct']*100:.1f}% "
          f"({summary['top1_agreement_count']}/{summary['queries_searched']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
