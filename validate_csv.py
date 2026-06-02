"""
Validate the query-sample CSV before RGB vs grayscale similarity analysis.

Checks structure, duplicates, embedding shape/dimension, and optional
Supabase coverage. Does not run similarity search.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_DIM = 512
EMBEDDING_COL_RGB = "embedding_rgb_text"
EMBEDDING_COL_GRAY = "embedding_gray_text"


def parse_embedding(value: object) -> np.ndarray | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        arr = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(arr, list) or len(arr) == 0:
        return None
    return np.asarray(arr, dtype=np.float64)


def first_reference_url(raw: object) -> str | None:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        refs = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(refs, list) and len(refs) > 0 and isinstance(refs[0], str):
        return refs[0]
    return None


def check_supabase_coverage(asset_ids: list[str]) -> dict[str, int | str]:
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        return {"status": "skipped", "reason": "SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY not set"}

    try:
        from supabase import create_client
    except ImportError:
        return {"status": "skipped", "reason": "supabase package not installed"}

    client = create_client(url, key)
    found: set[str] = set()
    chunk_size = 200
    errors: list[str] = []

    for i in range(0, len(asset_ids), chunk_size):
        chunk = asset_ids[i : i + chunk_size]
        try:
            res = (
                client.table("product_image_embeddings_grayscale")
                .select("asset_id")
                .in_("asset_id", chunk)
                .eq("embedding_type", "reference")
                .eq("view_index", 0)
                .execute()
            )
            for row in res.data or []:
                found.add(str(row["asset_id"]))
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))
            break

    if errors:
        return {"status": "error", "reason": errors[0]}

    missing = len(asset_ids) - len(found)
    return {
        "status": "ok",
        "csv_ids": len(asset_ids),
        "found_in_db": len(found),
        "missing_in_db": missing,
    }


def validate(df: pd.DataFrame) -> dict:
    report: dict = {"issues": [], "warnings": [], "stats": {}}

    report["stats"]["row_count"] = len(df)
    report["stats"]["columns"] = list(df.columns)

    if "asset_id" not in df.columns:
        report["issues"].append("Missing required column: asset_id")
        return report

    unique_assets = df["asset_id"].nunique()
    report["stats"]["unique_asset_id"] = int(unique_assets)
    dup_assets = df[df.duplicated(subset=["asset_id"], keep=False)]
    if len(dup_assets) > 0:
        report["issues"].append(
            f"Duplicate asset_id: {len(dup_assets)} rows ({unique_assets} unique)"
        )

    if "embedding_row_id" in df.columns:
        dup_emb_count = int(df.duplicated(subset=["embedding_row_id"], keep=False).sum())
        if dup_emb_count > 0:
            report["issues"].append(
                f"Duplicate embedding_row_id: {dup_emb_count} rows"
            )

    if "embedding_type" in df.columns:
        non_ref = df[df["embedding_type"] != "reference"]
        if len(non_ref) > 0:
            report["issues"].append(
                f"embedding_type != 'reference': {len(non_ref)} rows"
            )

    if "view_index" in df.columns:
        bad_view = df[df["view_index"] != 0]
        if len(bad_view) > 0:
            report["issues"].append(f"view_index != 0: {len(bad_view)} rows")

    if "model_version" in df.columns:
        bad_model = df[df["model_version"] != "clip-vit-base-patch32"]
        if len(bad_model) > 0:
            report["warnings"].append(
                f"Unexpected model_version on {len(bad_model)} rows"
            )

    rgb_ok = gray_ok = dim_rgb_wrong = dim_gray_wrong = 0
    rgb_missing = gray_missing = 0
    zero_norm_rgb = zero_norm_gray = 0

    for _, row in df.iterrows():
        rgb = parse_embedding(row.get(EMBEDDING_COL_RGB))
        gray = parse_embedding(row.get(EMBEDDING_COL_GRAY))

        if rgb is None:
            rgb_missing += 1
        else:
            if rgb.shape[0] != EXPECTED_DIM:
                dim_rgb_wrong += 1
            elif np.linalg.norm(rgb) < 1e-8:
                zero_norm_rgb += 1
            else:
                rgb_ok += 1

        if gray is None:
            gray_missing += 1
        else:
            if gray.shape[0] != EXPECTED_DIM:
                dim_gray_wrong += 1
            elif np.linalg.norm(gray) < 1e-8:
                zero_norm_gray += 1
            else:
                gray_ok += 1

    report["stats"]["embeddings"] = {
        "rgb_parse_ok": rgb_ok,
        "gray_parse_ok": gray_ok,
        "rgb_missing_or_invalid": rgb_missing,
        "gray_missing_or_invalid": gray_missing,
        "rgb_wrong_dim": dim_rgb_wrong,
        "gray_wrong_dim": dim_gray_wrong,
        "rgb_near_zero_norm": zero_norm_rgb,
        "gray_near_zero_norm": zero_norm_gray,
        "expected_dim": EXPECTED_DIM,
    }

    if rgb_missing or gray_missing or dim_rgb_wrong or dim_gray_wrong:
        report["issues"].append(
            "One or more rows have missing/invalid embeddings or wrong dimension"
        )

    if zero_norm_rgb or zero_norm_gray:
        report["warnings"].append(
            f"Near-zero norm vectors: rgb={zero_norm_rgb}, gray={zero_norm_gray}"
        )

    if "phash" in df.columns:
        phash_dupes = df["phash"].value_counts()
        phash_dupes = phash_dupes[phash_dupes > 1]
        report["stats"]["duplicate_phash_groups"] = int(len(phash_dupes))
        report["stats"]["rows_in_duplicate_phash_groups"] = int(phash_dupes.sum())
        if len(phash_dupes) > 0:
            report["warnings"].append(
                f"Duplicate phash values: {len(phash_dupes)} groups "
                f"({int(phash_dupes.sum())} rows) — may be same image, different asset"
            )

    if "asset_reference_raw" in df.columns:
        with_url = 0
        without_url = 0
        for raw in df["asset_reference_raw"]:
            if first_reference_url(raw):
                with_url += 1
            else:
                without_url += 1
        report["stats"]["reference_url"] = {
            "with_first_ref_url": with_url,
            "without_first_ref_url": without_url,
        }
        if without_url > 0:
            report["warnings"].append(
                f"No parseable first reference URL: {without_url} rows"
            )

    if "client" in df.columns:
        report["stats"]["clients"] = df["client"].value_counts().to_dict()

    asset_ids = df["asset_id"].dropna().astype(str).unique().tolist()
    report["stats"]["supabase"] = check_supabase_coverage(asset_ids)

    report["stats"]["gallery_size_note"] = (
        "You reported gallery count 20034 (is_onboarding_asset=false, reference, view_index=0). "
        "Queries in this CSV are searched against that gallery in the batch step, not against each other."
    )

    return report


def print_report(report: dict) -> None:
    stats = report.get("stats", {})
    print("=== Query sample validation ===\n")
    print(f"Rows: {stats.get('row_count')}")
    print(f"Unique asset_id: {stats.get('unique_asset_id')}")

    emb = stats.get("embeddings", {})
    if emb:
        print("\nEmbeddings (CLIP 512-d):")
        print(f"  RGB OK:   {emb.get('rgb_parse_ok')}")
        print(f"  Gray OK:  {emb.get('gray_parse_ok')}")
        print(f"  RGB bad/missing: {emb.get('rgb_missing_or_invalid')}")
        print(f"  Gray bad/missing: {emb.get('gray_missing_or_invalid')}")

    ref = stats.get("reference_url", {})
    if ref:
        print("\nFirst reference URL (from asset_reference_raw):")
        print(f"  With URL:    {ref.get('with_first_ref_url')}")
        print(f"  Without:   {ref.get('without_first_ref_url')}")

    if stats.get("clients"):
        print("\nRows per client:")
        for client, count in sorted(stats["clients"].items(), key=lambda x: -x[1]):
            print(f"  {client}: {count}")

    sb = stats.get("supabase", {})
    if sb.get("status") == "ok":
        print("\nSupabase coverage (reference rows for these asset_ids):")
        print(f"  CSV asset_ids: {sb.get('csv_ids')}")
        print(f"  Found in DB:   {sb.get('found_in_db')}")
        print(f"  Missing:       {sb.get('missing_in_db')}")
    elif sb.get("status") == "skipped":
        print(f"\nSupabase check skipped: {sb.get('reason')}")
    else:
        print(f"\nSupabase check failed: {sb.get('reason')}")

    if report.get("warnings"):
        print("\nWarnings:")
        for w in report["warnings"]:
            print(f"  - {w}")

    if report.get("issues"):
        print("\nISSUES (fix before analysis):")
        for issue in report["issues"]:
            print(f"  - {issue}")
        print("\nResult: FAIL")
    else:
        print("\nResult: PASS (no blocking issues)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate query-sample CSV")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).resolve().parent / "assets300perclient.csv",
        help="Path to assets300perclient.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "output" / "validation_report.json",
        help="Write JSON report here",
    )
    args = parser.parse_args()

    if not args.csv.is_file():
        print(f"CSV not found: {args.csv}", file=sys.stderr)
        return 1

    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass

    df = pd.read_csv(args.csv)
    report = validate(df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print_report(report)
    print(f"\nFull report written to: {args.output}")
    return 1 if report.get("issues") else 0


if __name__ == "__main__":
    sys.exit(main())
