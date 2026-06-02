# Similarity Analysis (RGB vs Grayscale CLIP)

Standalone project for evaluating RGB-on-RGB vs grayscale-on-grayscale CLIP retrieval on a gallery.

It does one online fetch from Supabase to build local result files, then runs offline in Streamlit for manual labelling and significance analysis.

## What it does

1. Validates a query CSV containing asset IDs and RGB/grayscale embeddings.
2. Fetches gallery embeddings once from Supabase.
3. Computes top-1 cosine match per query for RGB and grayscale (excluding self-matches).
4. Saves local outputs for review and analysis.
5. Runs a Streamlit UI to judge disagreements (`rgb_better`, `gray_better`, `tie`, `neither`).

## Requirements

- Python 3.10+
- Pip dependencies in `requirements.txt`
- Supabase credentials (only needed for `batch_search.py`):
  - `SUPABASE_URL` (or `NEXT_PUBLIC_SUPABASE_URL`)
  - `SUPABASE_SERVICE_ROLE_KEY`
- Query CSV with required columns (see `validate_csv.py` checks)

## Install

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
python validate_csv.py
python batch_search.py --csv path\to\your_query.csv
streamlit run app.py
```

Optional after labelling:

```powershell
python significance_analysis.py
```

## Outputs

- `data/results.parquet` - top-1 RGB/grayscale matches
- `data/summary.json` - batch-level metrics
- `data/labels.csv` - manual judgments from Streamlit
- `data/significance_summary.json` - significance stats
