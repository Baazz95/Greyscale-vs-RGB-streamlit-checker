"""Streamlit review UI for RGB vs grayscale similarity matches.

Run:
    streamlit run app.py

Reads data/results.parquet (produced by batch_search.py) and lets you
label each query as rgb_better / gray_better / tie / neither. Labels are
appended/updated in data/labels.csv on every click.

Permanent offline use: no Supabase connection is opened here.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

THIS_DIR = Path(__file__).resolve().parent
RESULTS_PATH = THIS_DIR / "data" / "results.parquet"
LABELS_PATH = THIS_DIR / "data" / "labels.csv"

LABEL_OPTIONS = ["rgb_better", "gray_better", "tie", "neither"]

st.set_page_config(page_title="RGB vs Grayscale Similarity", layout="wide")


@st.cache_data(show_spinner=False)
def load_results(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df = df.reset_index(drop=True)
    return df


def load_labels() -> pd.DataFrame:
    if not LABELS_PATH.is_file():
        return pd.DataFrame(columns=["query_asset_id", "label"])
    return pd.read_csv(LABELS_PATH)


def save_label(query_asset_id: str, label: str) -> None:
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    labels = labels[labels["query_asset_id"] != query_asset_id]
    new_row = pd.DataFrame([{"query_asset_id": query_asset_id, "label": label}])
    labels = pd.concat([labels, new_row], ignore_index=True)
    labels.to_csv(LABELS_PATH, index=False)


def clear_label(query_asset_id: str) -> None:
    if not LABELS_PATH.is_file():
        return
    labels = load_labels()
    labels = labels[labels["query_asset_id"] != query_asset_id]
    labels.to_csv(LABELS_PATH, index=False)


def render_image_column(title: str, image_url: str | None, product_name: str | None,
                        similarity: float | None, caption_extra: str = "",
                        blind: bool = False) -> None:
    st.markdown(f"### {title}")
    if image_url:
        try:
            st.image(image_url, width="stretch")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Image failed to load: {exc}")
            st.text(image_url)
    else:
        st.info("No image URL")
    st.markdown(f"**{product_name or '(no name)'}**")
    if blind:
        return
    if similarity is not None:
        st.caption(f"cosine: `{similarity:.4f}`{(' · ' + caption_extra) if caption_extra else ''}")
    elif caption_extra:
        st.caption(caption_extra)


def ab_flip(query_asset_id: str) -> bool:
    """Deterministic per-query coin flip; True means A = Grayscale, B = RGB."""
    digest = hashlib.sha256(query_asset_id.encode("utf-8")).digest()
    return digest[0] & 1 == 1


def main() -> None:
    st.title("RGB vs Grayscale CLIP Similarity Review")

    results = load_results(RESULTS_PATH)
    if results.empty:
        st.error(
            f"No results found at `{RESULTS_PATH}`. Run `python batch_search.py` first."
        )
        return

    labels = load_labels()
    label_map = dict(zip(labels["query_asset_id"].astype(str), labels["label"]))

    with st.sidebar:
        st.header("Mode")
        blind_mode = st.checkbox(
            "Blind mode (hide which is RGB vs grayscale)",
            value=True,
            help="Randomizes A/B position per query and hides similarity scores to remove bias.",
        )

        st.divider()
        st.header("Filters")
        filter_choice = st.radio(
            "Show",
            ["Disagreements only", "All queries", "Unjudged only", "Judged only"],
            index=0,
        )
        client_options = ["(all)"] + sorted(
            [c for c in results.get("query_client", pd.Series(dtype=str)).dropna().unique()]
        )
        client_filter = st.selectbox("Client", client_options, index=0)

        st.divider()
        st.header("Progress")
        total = len(results)
        agree_count = int(results["top1_agree"].sum())
        disagree_count = total - agree_count
        st.metric("Queries (total)", total)
        st.metric("Top-1 agreement", f"{agree_count} ({agree_count / total * 100:.1f}%)")
        st.metric("Disagreements", disagree_count)

        st.divider()
        st.header("Judgments")
        counts = labels["label"].value_counts() if not labels.empty else pd.Series(dtype=int)
        for opt in LABEL_OPTIONS:
            st.metric(opt, int(counts.get(opt, 0)))
        st.metric("Total judged", int(len(labels)))

    view = results.copy()
    view["query_asset_id"] = view["query_asset_id"].astype(str)
    view["label"] = view["query_asset_id"].map(label_map)

    if filter_choice == "Disagreements only":
        view = view[~view["top1_agree"]]
    elif filter_choice == "Unjudged only":
        view = view[view["label"].isna()]
    elif filter_choice == "Judged only":
        view = view[view["label"].notna()]

    if client_filter != "(all)":
        view = view[view["query_client"] == client_filter]

    view = view.reset_index(drop=True)

    if view.empty:
        st.warning("No queries match the current filter.")
        return

    if "cursor" not in st.session_state:
        st.session_state.cursor = 0

    st.session_state.cursor = max(0, min(st.session_state.cursor, len(view) - 1))

    nav_col1, nav_col2, nav_col3, nav_col4 = st.columns([1, 1, 4, 1])
    with nav_col1:
        if st.button("← Prev", disabled=st.session_state.cursor == 0):
            st.session_state.cursor -= 1
            st.rerun()
    with nav_col2:
        if st.button("Next →", disabled=st.session_state.cursor >= len(view) - 1):
            st.session_state.cursor += 1
            st.rerun()
    with nav_col3:
        st.markdown(
            f"**Showing {st.session_state.cursor + 1} / {len(view)}**"
            f"  ·  filter: `{filter_choice}`  ·  client: `{client_filter}`"
        )
    with nav_col4:
        jump = st.number_input(
            "Go to",
            min_value=1,
            max_value=len(view),
            value=st.session_state.cursor + 1,
            label_visibility="collapsed",
        )
        if jump - 1 != st.session_state.cursor:
            st.session_state.cursor = int(jump) - 1
            st.rerun()

    row = view.iloc[st.session_state.cursor]
    query_id = str(row["query_asset_id"])
    current_label = label_map.get(query_id)

    def pick(label: str) -> None:
        save_label(query_id, label)
        st.session_state.cursor = min(st.session_state.cursor + 1, len(view) - 1)
        st.rerun()

    if blind_mode:
        flip = ab_flip(query_id)
        a_method = "gray" if flip else "rgb"
        b_method = "rgb" if flip else "gray"
    else:
        flip = False
        a_method = "rgb"
        b_method = "gray"

    def col_data(method: str) -> dict:
        if method == "rgb":
            return {
                "title": "Match A" if blind_mode else "RGB top-1 match",
                "image_url": row.get("rgb_image_url"),
                "product_name": row.get("rgb_product_name"),
                "similarity": row.get("rgb_similarity"),
                "asset_id": row.get("rgb_match_asset_id"),
                "label_value": "rgb_better",
            }
        return {
            "title": "Match B" if blind_mode else "Grayscale top-1 match",
            "image_url": row.get("gray_image_url"),
            "product_name": row.get("gray_product_name"),
            "similarity": row.get("gray_similarity"),
            "asset_id": row.get("gray_match_asset_id"),
            "label_value": "gray_better",
        }

    a = col_data(a_method)
    b = col_data(b_method)
    if blind_mode:
        a["title"] = "Match A"
        b["title"] = "Match B"

    pick_a_label = "Pick A" if blind_mode else "Pick RGB"
    pick_b_label = "Pick B" if blind_mode else "Pick Grayscale"

    a_selected = current_label == a["label_value"]
    b_selected = current_label == b["label_value"]

    st.markdown("---")
    cols = st.columns(3)
    with cols[0]:
        render_image_column(
            "Query",
            row.get("query_image_url"),
            row.get("query_product_name"),
            similarity=None,
            caption_extra=(
                "" if blind_mode
                else f"asset_id `{query_id}` · client `{row.get('query_client') or '-'}`"
            ),
            blind=blind_mode,
        )
    with cols[1]:
        render_image_column(
            a["title"],
            a["image_url"],
            a["product_name"],
            similarity=a["similarity"],
            caption_extra="" if blind_mode else f"asset_id `{a['asset_id'] or '-'}`",
            blind=blind_mode,
        )
        if st.button(
            pick_a_label,
            key=f"pick_a_{query_id}",
            use_container_width=True,
            type="primary" if a_selected else "secondary",
        ):
            pick(a["label_value"])
    with cols[2]:
        render_image_column(
            b["title"],
            b["image_url"],
            b["product_name"],
            similarity=b["similarity"],
            caption_extra="" if blind_mode else f"asset_id `{b['asset_id'] or '-'}`",
            blind=blind_mode,
        )
        if st.button(
            pick_b_label,
            key=f"pick_b_{query_id}",
            use_container_width=True,
            type="primary" if b_selected else "secondary",
        ):
            pick(b["label_value"])

    if not blind_mode:
        if row.get("top1_agree"):
            st.success("RGB and grayscale picked the same asset.")
        else:
            st.info("RGB and grayscale picked different assets.")

    if current_label:
        if blind_mode:
            if current_label == a["label_value"]:
                st.caption("Current label: **A**")
            elif current_label == b["label_value"]:
                st.caption("Current label: **B**")
            else:
                st.caption(f"Current label: **{current_label}**")
        else:
            st.caption(f"Current label: **{current_label}**")

    extra_cols = st.columns(3)
    with extra_cols[0]:
        if st.button("Tie", key=f"tie_{query_id}", use_container_width=True):
            pick("tie")
    with extra_cols[1]:
        if st.button("Neither", key=f"neither_{query_id}", use_container_width=True):
            pick("neither")
    with extra_cols[2]:
        if st.button(
            "Clear label",
            key=f"clear_{query_id}",
            use_container_width=True,
            disabled=current_label is None,
        ):
            clear_label(query_id)
            st.rerun()


if __name__ == "__main__":
    main()
