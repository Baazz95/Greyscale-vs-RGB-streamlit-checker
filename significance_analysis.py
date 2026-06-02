"""Statistical tests: grayscale vs RGB preference on manual judgments.

Uses decisive judgments only (rgb_better vs gray_better), excluding tie and neither.
Overall and per anonymized client (client_anon).

Outputs:
  data/significance_summary.json  - machine-readable results for thesis tables
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
DATA = THIS_DIR / "data"
JOINED_PATH = DATA / "judged_joined.parquet"
LABELS_PATH = DATA / "labels.csv"
RESULTS_PATH = DATA / "results.parquet"
OUT_PATH = DATA / "significance_summary.json"
JUDGMENTS_CSV = DATA / "client_judgments_by_client.csv"
SIGNIFICANCE_CSV = DATA / "client_significance_by_client.csv"
TABLES_MD = DATA / "CLIENT_TABLES.md"

DECISIVE_LABELS = {"rgb_better", "gray_better"}
MIN_DECISIVE_N = 5


def cohens_h(p1: float, p2: float) -> float:
    """Effect size for difference in two proportions."""
    return 2.0 * (math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2)))


def load_judged() -> pd.DataFrame:
    if JOINED_PATH.is_file():
        return pd.read_parquet(JOINED_PATH)
    if not LABELS_PATH.is_file() or not RESULTS_PATH.is_file():
        raise FileNotFoundError(
            f"Need {JOINED_PATH} or both {LABELS_PATH} and {RESULTS_PATH}. "
            "Run analyze_labels.py first."
        )
    results = pd.read_parquet(RESULTS_PATH)
    labels = pd.read_csv(LABELS_PATH)
    results["query_asset_id"] = results["query_asset_id"].astype(str)
    labels["query_asset_id"] = labels["query_asset_id"].astype(str)
    df = results.merge(labels, on="query_asset_id", how="inner")
    clients = sorted(df["query_client"].dropna().unique())
    mapping = {c: f"Client_{chr(65 + i)}" for i, c in enumerate(clients)}
    df["client_anon"] = df["query_client"].map(mapping)
    return df


def binomial_gray_vs_rgb(gray_wins: int, rgb_wins: int) -> dict:
    n = gray_wins + rgb_wins
    if n == 0:
        return {
            "decisive_n": 0,
            "gray_better": gray_wins,
            "rgb_better": rgb_wins,
            "gray_win_rate": None,
            "note": "No decisive judgments (only tie/neither).",
        }

    rate = gray_wins / n
    test_two = stats.binomtest(gray_wins, n, p=0.5, alternative="two-sided")
    test_gray = stats.binomtest(gray_wins, n, p=0.5, alternative="greater")
    ci = test_two.proportion_ci(confidence_level=0.95, method="wilson")

    return {
        "decisive_n": n,
        "gray_better": gray_wins,
        "rgb_better": rgb_wins,
        "gray_win_rate": round(rate, 4),
        "rgb_win_rate": round(1.0 - rate, 4),
        "gray_win_rate_ci_95_low": round(ci.low, 4),
        "gray_win_rate_ci_95_high": round(ci.high, 4),
        "p_value_two_sided": round(float(test_two.pvalue), 6),
        "p_value_gray_greater_than_rgb": round(float(test_gray.pvalue), 6),
        "significant_0_05_two_sided": bool(test_two.pvalue < 0.05),
        "significant_0_05_gray_wins": bool(test_gray.pvalue < 0.05),
        "cohens_h_gray_vs_rgb": round(cohens_h(rate, 1.0 - rate), 4),
    }


def analyze_group(df: pd.DataFrame, name: str) -> dict:
    gray_wins = int((df["label"] == "gray_better").sum())
    rgb_wins = int((df["label"] == "rgb_better").sum())
    ties = int((df["label"] == "tie").sum())
    neither = int((df["label"] == "neither").sum())
    total = len(df)

    result = {
        "group": name,
        "judged_n": total,
        "tie": ties,
        "neither": neither,
        "tie_pct": round(100.0 * ties / total, 2) if total else None,
        "neither_pct": round(100.0 * neither / total, 2) if total else None,
    }
    result.update(binomial_gray_vs_rgb(gray_wins, rgb_wins))
    return result


def _fmt_p(p: float) -> str:
    if p < 0.0001:
        return "< 0.0001"
    return f"{p:.6f}"


def print_result(r: dict) -> None:
    print(f"--- {r['group']} ---")
    print(
        f"  Judged: {r['judged_n']}  |  tie: {r['tie']} ({r.get('tie_pct')}%)  "
        f"|  neither: {r['neither']} ({r.get('neither_pct')}%)"
    )
    if r.get("decisive_n", 0) == 0:
        print(f"  {r.get('note', 'No decisive cases.')}\n")
        return
    print(
        f"  Decisive: {r['decisive_n']}  "
        f"(gray: {r['gray_better']}, rgb: {r['rgb_better']})"
    )
    print(
        f"  Gray win rate: {r['gray_win_rate']:.1%}  "
        f"[95% CI: {r['gray_win_rate_ci_95_low']:.1%} - {r['gray_win_rate_ci_95_high']:.1%}]"
    )
    print(
        f"  p (two-sided): {_fmt_p(r['p_value_two_sided'])}  "
        f"|  p (gray > rgb): {_fmt_p(r['p_value_gray_greater_than_rgb'])}"
    )
    sig = "YES" if r["significant_0_05_two_sided"] else "no"
    print(
        f"  Significant at alpha=0.05 (two-sided): {sig}  "
        f"|  Cohen's h: {r['cohens_h_gray_vs_rgb']}"
    )
    if r.get("note"):
        print(f"  Note: {r['note']}")
    print()


def _pct(part: int, total: int) -> float | None:
    return round(100.0 * part / total, 1) if total else None


def _fmt_p_export(p: float | None) -> str:
    if p is None:
        return ""
    if p < 0.0001:
        return "<0.001"
    return f"{p:.6f}".rstrip("0").rstrip(".")


def export_client_tables(summary: dict) -> None:
    """Write CSV and Markdown tables for thesis (anonymized clients only)."""
    overall = summary["overall"]
    clients = summary["per_client"]

    rows_j = []
    for c in clients:
        n = c["judged_n"]
        rgb = c.get("rgb_better", 0)
        gray = c.get("gray_better", 0)
        tie = c.get("tie", 0)
        neither = c.get("neither", 0)
        rows_j.append(
            {
                "client_anon": c["group"],
                "judged_n": n,
                "rgb_better": rgb,
                "gray_better": gray,
                "tie": tie,
                "neither": neither,
                "rgb_pct": _pct(rgb, n),
                "gray_pct": _pct(gray, n),
                "tie_pct": _pct(tie, n),
                "neither_pct": _pct(neither, n),
            }
        )
    rows_j.append(
        {
            "client_anon": "Total",
            "judged_n": overall["judged_n"],
            "rgb_better": overall.get("rgb_better", 0),
            "gray_better": overall.get("gray_better", 0),
            "tie": overall["tie"],
            "neither": overall["neither"],
            "rgb_pct": _pct(overall.get("rgb_better", 0), overall["judged_n"]),
            "gray_pct": _pct(overall.get("gray_better", 0), overall["judged_n"]),
            "tie_pct": overall.get("tie_pct"),
            "neither_pct": overall.get("neither_pct"),
        }
    )
    pd.DataFrame(rows_j).to_csv(JUDGMENTS_CSV, index=False)

    rows_s = []
    for c in clients:
        decisive = c.get("decisive_n", 0)
        gray_w = c.get("gray_better", 0)
        rgb_w = c.get("rgb_better", 0)
        rate = c.get("gray_win_rate")
        ci_lo = c.get("gray_win_rate_ci_95_low")
        ci_hi = c.get("gray_win_rate_ci_95_high")
        p = c.get("p_value_two_sided")
        sig = c.get("significant_0_05_two_sided")
        if decisive == 0:
            rows_s.append(
                {
                    "client_anon": c["group"],
                    "decisive_n": 0,
                    "gray_wins": 0,
                    "rgb_wins": 0,
                    "gray_win_pct": "",
                    "ci_95_low_pct": "",
                    "ci_95_high_pct": "",
                    "p_two_sided": "",
                    "significant_alpha_0_05": "No test",
                    "note": c.get("note", "No decisive judgments"),
                }
            )
        else:
            rows_s.append(
                {
                    "client_anon": c["group"],
                    "decisive_n": decisive,
                    "gray_wins": gray_w,
                    "rgb_wins": rgb_w,
                    "gray_win_pct": round(rate * 100, 1) if rate is not None else "",
                    "ci_95_low_pct": round(ci_lo * 100, 1) if ci_lo is not None else "",
                    "ci_95_high_pct": round(ci_hi * 100, 1) if ci_hi is not None else "",
                    "p_two_sided": _fmt_p_export(p if isinstance(p, (int, float)) else None),
                    "significant_alpha_0_05": "Yes" if sig else "No",
                    "note": "",
                }
            )
    o = overall
    rows_s.append(
        {
            "client_anon": "Total",
            "decisive_n": o["decisive_n"],
            "gray_wins": o["gray_better"],
            "rgb_wins": o["rgb_better"],
            "gray_win_pct": round(o["gray_win_rate"] * 100, 1),
            "ci_95_low_pct": round(o["gray_win_rate_ci_95_low"] * 100, 1),
            "ci_95_high_pct": round(o["gray_win_rate_ci_95_high"] * 100, 1),
            "p_two_sided": _fmt_p_export(o["p_value_two_sided"]),
            "significant_alpha_0_05": "Yes" if o["significant_0_05_two_sided"] else "No",
            "note": "",
        }
    )
    pd.DataFrame(rows_s).to_csv(SIGNIFICANCE_CSV, index=False)

    jdf = pd.read_csv(JUDGMENTS_CSV)
    sdf = pd.read_csv(SIGNIFICANCE_CSV)

    md_lines = [
        "# Client breakdown tables (anonymized)",
        "",
        "Copy into Word/LaTeX or open the CSV files in Excel.",
        "",
        "- `client_judgments_by_client.csv` — all manual labels",
        "- `client_significance_by_client.csv` — decisive cases + binomial test",
        "",
        "Do not publish real client names; use Client_A–E only in the thesis.",
        "",
        "## Table 1 — Human judgments by client (n = 954 disagreements judged)",
        "",
        jdf.to_markdown(index=False),
        "",
        "## Table 2 — Decisive judgments and statistical test by client",
        "",
        "Decisive = grayscale better or RGB better only. Binomial test H0: equal preference.",
        "",
        sdf.to_markdown(index=False),
        "",
    ]
    TABLES_MD.write_text("\n".join(md_lines), encoding="utf-8")


def main() -> int:
    df = load_judged()
    if "client_anon" not in df.columns:
        print("Missing client_anon column. Re-run analyze_labels.py.", file=sys.stderr)
        return 1

    print("=== Grayscale vs RGB: statistical analysis ===\n")
    print(
        "Primary test: binomial test on decisive judgments only "
        "(gray_better vs rgb_better), H0: P(gray wins) = 0.5.\n"
    )

    overall = analyze_group(df, "overall")
    per_client: list[dict] = []

    for client in sorted(df["client_anon"].dropna().unique()):
        sub = df[df["client_anon"] == client]
        row = analyze_group(sub, client)
        if row.get("decisive_n", 0) < MIN_DECISIVE_N:
            row["note"] = (
                f"Skipped formal test: fewer than {MIN_DECISIVE_N} decisive judgments."
            )
        per_client.append(row)

    # Descriptive: top-1 agreement on full results if available
    top1_note = None
    if "top1_agree" in df.columns:
        agree = int(df["top1_agree"].sum())
        n = len(df)
        top1_note = {
            "queries_in_judged_set": n,
            "top1_agreement_count": agree,
            "top1_agreement_pct": round(100.0 * agree / n, 2) if n else None,
            "note": "Descriptive only; not a preference test.",
        }

    summary = {
        "method": {
            "test": "binomtest (scipy), Wilson 95% CI",
            "decisive_labels": sorted(DECISIVE_LABELS),
            "excluded_from_primary_test": ["tie", "neither"],
            "min_decisive_n_for_client_test": MIN_DECISIVE_N,
        },
        "overall": overall,
        "per_client": per_client,
        "top1_agreement_descriptive": top1_note,
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    export_client_tables(summary)

    print_result(overall)
    for r in per_client:
        print_result(r)

    print(f"Full results written to: {OUT_PATH}")
    print(f"Tables CSV: {JUDGMENTS_CSV}")
    print(f"Tables CSV: {SIGNIFICANCE_CSV}")
    print(f"Tables MD:  {TABLES_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
