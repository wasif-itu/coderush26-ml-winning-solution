# Feature Importance Summary

The main modeling insight was that individual-level features were weak, but household-level feature clusters were useful.

## Why Raw Features Were Weak

The competition data contained multiple people per `bag_id`. Since the label was assigned to the full bag, individual rows were noisy observations of a group-level class. A single person's occupation, education, marital status, or capital activity rarely explained the household label alone.

This matched the exploratory statistics: categorical association checks were weak, with Cramer's V below roughly `0.17` across categoricals.

## Useful Feature Families

The most useful engineered features came from aggregating and interacting:

- Education level and education-tier composition
- Marital-status distribution
- Workclass and occupation distribution
- Wealth proxies such as capital gain, capital loss, and net capital asset
- Adult composition and household size
- Frequency summaries for categorical columns

## Grouped Permutation Importance

Grouped permutation importance was used to evaluate families of features together. This was important because many engineered features only made sense as clusters.

| Shuffle group | Macro-F1 drop |
| --- | ---: |
| Marital features | 0.038 |
| Wealth features | 0.031 |
| Marital + wealth jointly | 0.071 |

The joint shuffle drop was slightly larger than the additive expectation, which suggested that interactions between these clusters carried real signal.

## Final Feature Matrix

The committed final run metadata records:

- Bag-level train shape: `3360 x 161`
- Bag-level test shape: `400 x 160`
- Model feature columns: `159`

The feature list is stored in `outputs/feature_columns.json`.
