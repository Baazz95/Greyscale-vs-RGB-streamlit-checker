"""Join manual judgments with batch search results and produce anonymized summaries.

Inputs (from earlier steps):
  data/results.parquet  - one row per query with RGB and grayscale top-1 matches.
  data/labels.csv       - manual judgments (rgb_better / gray_better / tie / neither).

Outputs:
  data/judged_joined.csv      - full joined table with client_anon, ready for thesis appendix.
  data/judged_joined.parquet  - same as above, parquet for downstream pandas use.
  data/judgment_summary.json  - overall + per-client counts; contains private client_mapping.

The client_mapping field is for your records only. Cite client_anon (Client_A, Client_B, ...)
in the report; do not publish the mapping.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
DATA = THIS_DIR / "data"

RESULTS_PATH = DATA / "results.parquet"
LABELS_PATH = DATA / "labels.csv"
JOINED_CSV = DATA / "judged_joined.csv"
JOINED_PARQUET = DATA / "judged_joined.parquet"
SUMMARY_PATH = DATA / "judgment_summary.json"

LABEL_ORDER = ["rgb_better", "gray_better", "tie", "neither"]

EXPORT_COLS = [
    "query_asset_id",
    "client_anon",
    "query_product_name",
    "query_image_url",
    "rgb_match_asset_id",
    "rgb_similarity",
    "rgb_product_name",
    "rgb_image_url",
    "gray_match_asset_id",
    "gray_similarity",
    "gray_product_name",
    "gray_image_url",
    "top1_agree",
    "label",
]


def anonymize_clients(series: pd.Series) -> tuple[pd.Series, dict[str, str]]:
    """Map raw client names to stable Client_A, Client_B, ... in sorted order."""
    clients = sorted(series.dropna().unique().tolist())
    mapping: dict[str, str] = {}
    for i, name in enumerate(clients):
        if i < 26:
            tag = f"Client_{chr(65 + i)}"
        else:
            tag = f"Client_{i + 1}"
        mapping[name] = tag
    return series.map(mapping), mapping


def main() -> int:
    if not RESULTS_PATH.is_file():
        print(f"Missing {RESULTS_PATH}. Run batch_search.py first.", file=sys.stderr)
        return 1
    if not LABELS_PATH.is_file():
        print(f"Missing {LABELS_PATH}. Label some matches in the Streamlit app first.", file=sys.stderr)
        return 1

    results = pd.read_parquet(RESULTS_PATH)
    labels = pd.read_csv(LABELS_PATH)
    results["query_asset_id"] = results["query_asset_id"].astype(str)
    labels["query_asset_id"] = labels["query_asset_id"].astype(str)

    joined = results.merge(labels, on="query_asset_id", how="inner")
    joined["client_anon"], client_map = anonymize_clients(joined["query_client"])

    missing_cols = [c for c in EXPORT_COLS if c not in joined.columns]
    if missing_cols:
        print(f"Missing expected columns after join: {missing_cols}", file=sys.stderr)
        return 1

    export_df = joined[EXPORT_COLS].copy()
    export_df.to_csv(JOINED_CSV, index=False)
    export_df.to_parquet(JOINED_PARQUET, index=False)

    overall = (
        joined["label"]
        .value_counts()
        .reindex(LABEL_ORDER, fill_value=0)
        .astype(int)
    )
    total = int(overall.sum())

    print("=== Overall judged ===")
    print(f"Total judgments: {total}")
    for name, n in overall.items():
        pct = (100.0 * n / total) if total else 0.0
        print(f"  {name:<11} {n:>4} ({pct:5.1f}%)")

    print("\n=== By anonymized client (counts) ===")
    by_client_counts = (
        joined.groupby("client_anon")["label"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=LABEL_ORDER, fill_value=0)
        .sort_index()
    )
    by_client_counts["total"] = by_client_counts.sum(axis=1)
    print(by_client_counts.to_string())

    print("\n=== By anonymized client (% of judged rows in that client) ===")
    by_client_pct = by_client_counts[LABEL_ORDER].div(by_client_counts["total"], axis=0).mul(100).round(1)
    print(by_client_pct.to_string())

    disagreement_only = joined[~joined["top1_agree"]]
    disagree_overall = (
        disagreement_only["label"]
        .value_counts()
        .reindex(LABEL_ORDER, fill_value=0)
        .astype(int)
    )

    summary = {
        "judged_count": total,
        "overall_counts": overall.to_dict(),
        "overall_pct": {
            k: round(100.0 * v / total, 2) if total else 0.0
            for k, v in overall.to_dict().items()
        },
        "by_client_counts": by_client_counts.to_dict(orient="index"),
        "by_client_pct": by_client_pct.to_dict(orient="index"),
        "disagreements_only": {
            "count": int(len(disagreement_only)),
            "label_counts": disagree_overall.to_dict(),
        },
        "client_mapping_private": client_map,
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nWrote: {JOINED_CSV}")
    print(f"Wrote: {JOINED_PARQUET}")
    print(f"Wrote: {SUMMARY_PATH}")
    print("Note: client_mapping_private in the JSON is for your records only \u2014 cite client_anon in the report.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
