# Competition Writeup

Murtaza Khalid and I won first place in the CodeRush 2026 Machine Learning Competition, competing against 44 teams from different universities at GDG on Campus Information Technology University.

The problem looked like a standard multiclass classification task at first, but the important detail was the unit of prediction. Each `bag_id` represented a household-like group of 3 to 7 people. The label belonged to the entire bag, not to any individual row.

Our first serious baseline reached about `0.56` Macro-F1 within the first few hours. That was useful because it quickly showed us that raw row-level modeling was not enough.

The dataset was genuinely difficult because individual columns were weak. Categorical association checks were low across the board, with Cramer's V below roughly `0.17`. No single raw column separated lower, middle, and upper classes cleanly.

The winning shift was to stop thinking in rows and start thinking in households.

We aggregated individual rows into bag-level records and engineered household-level signals:

- Education distribution inside the household
- Marital-status composition
- Work and occupation summaries
- Wealth and capital activity aggregates
- Adult composition
- Household interaction terms

The strongest signal came from engineered household interactions. Education multiplied with marital-status structure reached a much stronger relationship with the target than any single raw feature.

To avoid keeping features just because they looked clever, we used grouped permutation importance. Instead of shuffling one column at a time, we shuffled whole feature families and measured Macro-F1 drop. That let us audit feature groups in a way that matched how the features were designed.

The final model was not selected as one single "best" model. We blended three models with different failure modes:

- ExtraTrees
- LightGBM
- RandomForest

The final public leaderboard score was `0.630` Macro-F1 and the private leaderboard score was `0.622`, a gap of only `0.008`. The small gap mattered because it suggested the model generalized rather than simply overfitting the public split.

Feature engineering alone gave roughly `+0.06` Macro-F1 over the raw baseline.
