"""Produce thesis figures from the per-client CSV tables.

Outputs PNG (300 DPI) and SVG to data/figures/:
  1. overall_label_distribution.png   - 954 judged disagreements, four label counts
  2. labels_by_client_stacked.png     - 100% stacked bar of labels per client
  3. gray_win_rate_by_client.png      - decisive cases only, gray win % with 95% CI
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
DATA = THIS_DIR / "data"
FIG_DIR = DATA / "figures"

JUDGMENTS_CSV = DATA / "client_judgments_by_client.csv"
SIGNIFICANCE_CSV = DATA / "client_significance_by_client.csv"

LABEL_ORDER = ["rgb_better", "gray_better", "tie", "neither"]
LABEL_DISPLAY = {
    "rgb_better": "RGB better",
    "gray_better": "Grayscale better",
    "tie": "Tie",
    "neither": "Neither",
}
LABEL_COLORS = {
    "rgb_better": "#1f77b4",
    "gray_better": "#7f7f7f",
    "tie": "#2ca02c",
    "neither": "#d62728",
}


def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = FIG_DIR / f"{name}.png"
    svg = FIG_DIR / f"{name}.svg"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    print(f"  wrote {png.name} and {svg.name}")


def figure_overall_distribution(judgments: pd.DataFrame) -> None:
    total_row = judgments[judgments["client_anon"] == "Total"].iloc[0]
    counts = [int(total_row[k]) for k in LABEL_ORDER]
    total = sum(counts)
    pcts = [100.0 * c / total for c in counts]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = [LABEL_DISPLAY[k] for k in LABEL_ORDER]
    colors = [LABEL_COLORS[k] for k in LABEL_ORDER]
    bars = ax.bar(labels, counts, color=colors, edgecolor="black", linewidth=0.5)

    for bar, c, p in zip(bars, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.01,
            f"{c}\n({p:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_ylabel("Number of judgments")
    ax.set_title(
        f"Overall label distribution on disagreement cases (n = {total})"
    )
    ax.set_ylim(0, max(counts) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    _save(fig, "overall_label_distribution")
    plt.close(fig)


def figure_labels_by_client_stacked(judgments: pd.DataFrame) -> None:
    df = judgments[judgments["client_anon"] != "Total"].copy()
    df = df.sort_values("client_anon").reset_index(drop=True)
    clients = df["client_anon"].tolist()
    judged = df["judged_n"].to_numpy(dtype=float)

    pct = {
        key: (df[key].to_numpy(dtype=float) / judged) * 100.0
        for key in LABEL_ORDER
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(len(clients))
    for key in LABEL_ORDER:
        values = pct[key]
        ax.bar(
            clients,
            values,
            bottom=bottom,
            label=LABEL_DISPLAY[key],
            color=LABEL_COLORS[key],
            edgecolor="black",
            linewidth=0.5,
        )
        for i, v in enumerate(values):
            if v >= 5:
                ax.text(
                    i,
                    bottom[i] + v / 2,
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if key in {"rgb_better", "neither"} else "black",
                )
        bottom += values

    for i, n in enumerate(judged.astype(int)):
        ax.text(
            i,
            101.5,
            f"n = {n}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="dimgray",
        )

    ax.set_ylabel("Share of judgments within client (%)")
    ax.set_xlabel("Client (anonymized)")
    ax.set_title("Label distribution by client (disagreement cases)")
    ax.set_ylim(0, 110)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    _save(fig, "labels_by_client_stacked")
    plt.close(fig)


def figure_gray_win_rate(significance: pd.DataFrame) -> None:
    df = significance[significance["client_anon"] != "Total"].copy()

    overall_row = significance[significance["client_anon"] == "Total"].iloc[0]
    overall_pct = float(overall_row["gray_win_pct"])

    df_test = df[df["decisive_n"].astype(int) > 0].copy()
    df_skip = df[df["decisive_n"].astype(int) == 0].copy()

    df_test["gray_win_pct"] = df_test["gray_win_pct"].astype(float)
    df_test["ci_95_low_pct"] = df_test["ci_95_low_pct"].astype(float)
    df_test["ci_95_high_pct"] = df_test["ci_95_high_pct"].astype(float)
    df_test["decisive_n"] = df_test["decisive_n"].astype(int)
    df_test["significant"] = df_test["significant_alpha_0_05"].astype(str).str.strip().str.lower() == "yes"

    df_test = df_test.sort_values("client_anon").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    x = np.arange(len(df_test))
    means = df_test["gray_win_pct"].to_numpy()
    ci_low = df_test["ci_95_low_pct"].to_numpy()
    ci_high = df_test["ci_95_high_pct"].to_numpy()
    err_low = means - ci_low
    err_high = ci_high - means
    colors = ["#444444" if s else "#999999" for s in df_test["significant"]]

    ax.bar(
        x,
        means,
        yerr=[err_low, err_high],
        capsize=6,
        color=colors,
        edgecolor="black",
        linewidth=0.5,
    )

    y_max = 115
    label_offset = 3.0
    for i, (m, n, sig, hi) in enumerate(
        zip(means, df_test["decisive_n"].to_numpy(), df_test["significant"].to_numpy(), ci_high)
    ):
        ax.text(
            i,
            min(hi + label_offset, y_max - 4),
            f"{m:.1f}%\nn={n}{'*' if sig else ''}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    skipped_clients = df_skip["client_anon"].tolist()
    if skipped_clients:
        for j, client in enumerate(skipped_clients):
            xpos = len(df_test) + j
            ax.text(
                xpos,
                25,
                "no decisive\ncases\n(all ties)",
                ha="center",
                va="center",
                fontsize=9,
                color="dimgray",
            )

    all_x = list(x) + list(range(len(df_test), len(df_test) + len(skipped_clients)))
    all_labels = df_test["client_anon"].tolist() + skipped_clients
    ax.set_xticks(all_x)
    ax.set_xticklabels(all_labels)

    ax.axhline(50.0, color="black", linestyle="--", linewidth=1, label="No preference (50%)")
    ax.axhline(
        overall_pct,
        color="#1f77b4",
        linestyle=":",
        linewidth=1.2,
        label=f"Overall = {overall_pct:.1f}%",
    )

    ax.set_ylabel("Grayscale win rate among decisive cases (%)")
    ax.set_xlabel("Client (anonymized)")
    ax.set_title("Grayscale preference vs RGB on decisive judgments (95% Wilson CI)")
    ax.set_ylim(0, y_max)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.legend(loc="upper left", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        0.01,
        -0.18,
        "* significant at α = 0.05 (two-sided binomial test)",
        transform=ax.transAxes,
        fontsize=8,
        color="dimgray",
    )
    fig.tight_layout()
    _save(fig, "gray_win_rate_by_client")
    plt.close(fig)


def main() -> int:
    if not JUDGMENTS_CSV.is_file() or not SIGNIFICANCE_CSV.is_file():
        print(
            "Missing CSV inputs. Run analyze_labels.py and significance_analysis.py first.",
            file=sys.stderr,
        )
        return 1

    judgments = pd.read_csv(JUDGMENTS_CSV)
    significance = pd.read_csv(SIGNIFICANCE_CSV)

    print("Generating figures into", FIG_DIR)
    figure_overall_distribution(judgments)
    figure_labels_by_client_stacked(judgments)
    figure_gray_win_rate(significance)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
