# CodeRush 2026 ML Competition - 1st Place Solution

Winning machine learning solution for the CodeRush 2026 ML Module hosted by Google Developers Group on Campus, Information Technology University, Pakistan.

**Team:** Wasif + Murtaza Khalid  
**Result:** 1st place out of 44 teams  
**Task:** Multiclass economic class classification at the household/bag level  
**Metric:** Macro-F1  
**Leaderboard:** 0.630 public, 0.622 private

## Problem

Each training example is a `bag_id`, but each bag contains 3 to 7 individual rows. The target is not an individual label. The model must predict one economic class for the whole household:

- `0`: lower
- `1`: middle
- `2`: upper

This made the central challenge representation learning: individual-level columns were weak on their own, while household-level structure carried the useful signal.

## Approach

The first baseline reached roughly `0.56` Macro-F1. The winning solution came from changing the unit of prediction from people to families:

1. Aggregate individual rows into bag-level household records.
2. Engineer household composition, wealth, education, work, and marital-status features.
3. Validate feature clusters with grouped permutation importance.
4. Train diverse tree ensembles that fail differently.
5. Blend out-of-fold probabilities for final predictions.

The final saved run uses `159` model feature columns after aggregation and encoded categorical summaries. The competition writeup describes the main `104` engineered feature ideas before final encoded expansion.

## Key Ideas

Raw individual features were statistically weak. No single categorical feature separated classes strongly, with Cramer's V below roughly `0.17` across categoricals.

The strongest signal came from household-level interactions, especially education and marital-status structure. Grouped permutation auditing showed that whole feature families mattered more than isolated columns:

| Feature cluster | Macro-F1 drop |
| --- | ---: |
| Marital cluster | 0.038 |
| Wealth cluster | 0.031 |
| Joint marital + wealth shuffle | 0.071 |

The final model combined:

- ExtraTrees for lower-variance randomized splits
- LightGBM for lower-bias nonlinear capture
- RandomForest for bagging diversity

## Repository Layout

```text
.
├── Coderush26_ML_ProblemStatement.pdf
├── data/
│   └── README.md
├── docs/
│   ├── GPU_SUPPORT.md
│   ├── helpful_instructions.txt
│   ├── kaggle_tuning_guide.md
│   └── problem_statement_extracted.txt
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 03_feature_engineering_v2.ipynb
│   └── 04_final_winning_pipeline.ipynb
├── outputs/
│   ├── README.md
│   ├── feature_columns.json
│   └── model_metadata.json
└── reports/
    ├── competition_writeup.md
    ├── feature_importance_summary.md
    ├── leaderboard_summary.md
    └── audits/
```

## Reproducing Locally

Raw competition CSVs are not committed to this repository. Place them in `data/`:

```text
data/Coderush-26-ML-Train.csv
data/Coderush-26-ML-test.csv
data/sample_submission.csv
```

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the final notebook:

```text
notebooks/04_final_winning_pipeline.ipynb
```

The notebook regenerates the trained model artifacts and `outputs/submission.csv` locally.

## Saved Run Metadata

The committed metadata documents the final local run:

- Raw train shape: `16776 x 29`
- Raw test shape: `1981 x 28`
- Bag-level train shape: `3360 x 161`
- Bag-level test shape: `400 x 160`
- Number of model features: `159`
- CV Macro-F1: `0.6962`
- CV stacked Macro-F1: `0.7030`
- Prediction strategy: `cv_stacking_meta`

## Notes

This repository is intentionally organized as a proof of work. It preserves the competition notebooks, audit artifacts, model metadata, and technical writeups while excluding raw data and large binary model files.
