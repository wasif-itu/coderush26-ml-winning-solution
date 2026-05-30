# Leaderboard Summary

| Metric | Score |
| --- | ---: |
| Public leaderboard Macro-F1 | 0.630 |
| Private leaderboard Macro-F1 | 0.622 |
| Public/private gap | 0.008 |
| Placement | 1st / 44 teams |

The small public/private gap was one of the most important signs that the final blend generalized well.

## Local Validation Metadata

From `outputs/model_metadata.json`:

| Item | Value |
| --- | ---: |
| Raw train rows | 16776 |
| Raw test rows | 1981 |
| Bag-level train rows | 3360 |
| Bag-level test rows | 400 |
| Model features | 159 |
| CV Macro-F1 | 0.6962 |
| CV stacked Macro-F1 | 0.7030 |

The local CV score is not directly comparable to the Kaggle private leaderboard, but it documents the final training run used during experimentation.
