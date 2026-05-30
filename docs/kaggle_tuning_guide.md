# Kaggle Tuning Guide for Coderush 2026 (Bag-Level Macro F1)

This guide explains:
- Which parameters to tune first in Kaggle
- How to decide whether the model improved
- What your printed scores/logs mean
- A safe experiment workflow for leaderboard progress

## 1) What Success Means in This Competition

From your problem statement:
- Primary metric: **Macro F1**
- Tie-breaker: **Middle-class F1**

So your first target is higher **OOF/CV Macro F1**. If two models are close, prefer the one with better **Middle F1** and better stability across folds.

## 2) Metrics in Your Notebook: Meaning

Your notebook prints these values:

- `Fold k: Macro F1=... | Middle F1=...`
  - Per-fold validation performance
  - Helps detect unstable tuning

- `Macro F1 per fold: [...]`
  - Distribution across folds
  - If one fold is much lower, your model may be sensitive

- `OOF Macro F1: ...`
  - Most important local estimate for Kaggle rank
  - Computed on all training bags using out-of-fold predictions

- `OOF Middle F1: ...`
  - Tie-breaker proxy

Good signs:
- OOF Macro F1 increases
- Fold-to-fold spread is small
- OOF Middle F1 does not collapse

Risk signs:
- CV increases slightly but fold variance increases a lot
- Public LB increases but CV drops (possible overfitting to public split)

## 3) LightGBM Logs: What They Mean

You saw messages like:
- `No further splits with positive gain, best gain: -inf`

This is usually **not a crash**. It means for some trees/nodes, LightGBM cannot find a beneficial split under current constraints. Common causes:
- Depth/leaves too restrictive for that node
- Features in that node are nearly constant
- Regularization/min split constraints are strong

If scores are good, occasional warnings are acceptable. If warnings dominate and scores stagnate, tune split-related params (below).

## 4) Parameters You Should Tune First (Highest Impact)

Your current setup uses an ensemble:
- LightGBM
- HistGradientBoosting
- Probability averaging

Start with LightGBM first because it typically gives the biggest gain.

### A) Core LightGBM parameters (priority order)

1. `learning_rate`
- Try: `0.02, 0.03, 0.05, 0.07`
- Lower rate often generalizes better, but needs more trees

2. `num_leaves`
- Try: `15, 31, 63`
- Higher can capture more complexity but can overfit

3. `max_depth`
- Try: `5, 7, 9, -1`
- Use together with `num_leaves`

4. `min_child_samples`
- Try: `10, 20, 40, 60`
- Higher values regularize and reduce noisy splits

5. `min_gain_to_split`
- Try: `0.0, 1e-4, 1e-3, 1e-2`
- Can reduce meaningless splits and warning spam

6. `subsample` and `colsample_bytree`
- Try pairs: `(0.8,0.8), (0.9,0.8), (0.9,0.9), (1.0,0.9)`
- Useful for regularization

7. `reg_lambda` and `reg_alpha`
- Try: `reg_lambda: 0.0, 0.1, 1.0`
- Try: `reg_alpha: 0.0, 0.1, 0.5`

### B) Tree count with early stopping

- Keep high `n_estimators` (for example `1500-3000`)
- Let early stopping pick effective tree count
- This is usually better than hard-coding a low tree count

### C) HistGradientBoosting parameters (secondary)

1. `learning_rate`: `0.03, 0.05, 0.08`
2. `max_depth`: `6, 8, 10`
3. `max_iter`: `300, 500, 700`

### D) Feature-engineering knobs (often very impactful)

1. `top_k_categories`
- Try: `5, 8, 12, 20`
- More category frequency features can help, but too many can add noise

2. Numeric aggregation set
- Current: mean/std/min/max/sum
- Optionally test median or quantiles for robustness

## 5) How to Judge Improvement Correctly

Use this decision rule in order:

1. **Primary**: OOF Macro F1 must improve by at least `+0.003` to treat as meaningful
2. **Stability**: fold scores should not become much noisier
3. **Tie-breaker**: OOF Middle F1 should be flat or better
4. **Leaderboard check**: public LB should roughly agree with CV direction

Practical thresholds:
- Tiny change (`< 0.001`) = noise
- Moderate (`0.001 to 0.003`) = maybe; confirm with rerun
- Strong (`>= 0.003`) = likely real

## 6) Recommended Kaggle Experiment Workflow

1. Change only one group of params at a time
2. Run 5-fold CV in notebook
3. Save these in a results table:
   - run_name
   - lgb_params
   - hgb_params
   - OOF Macro F1
   - OOF Middle F1
   - fold scores
   - public LB score
4. Keep top 3 runs and ensemble them if close

Do not choose by public LB only. Trust CV first.

## 7) A Minimal Tuning Plan You Can Execute Fast

### Phase 1 (LightGBM core)
- Fix HGB params
- Grid over:
  - `learning_rate`: `[0.03, 0.05]`
  - `num_leaves`: `[31, 63]`
  - `max_depth`: `[7, 9]`

### Phase 2 (regularization)
- On best Phase-1 setting, tune:
  - `min_child_samples`: `[20, 40, 60]`
  - `min_gain_to_split`: `[0.0, 1e-4, 1e-3]`

### Phase 3 (feature knob)
- Tune `top_k_categories`: `[8, 12, 20]`

### Phase 4 (ensemble weight)
- Instead of 50/50 average, try weighted average:
  - `0.7 * LGBM + 0.3 * HGB`
  - `0.6 * LGBM + 0.4 * HGB`
  - `0.5 * LGBM + 0.5 * HGB`

Pick the one with best OOF Macro F1 and stable folds.

## 8) Why This Aligns With the Problem Statement

Your notebook strategy is aligned with competition goals:
- Bag-level prediction (not row-level)
- Numeric labels `0/1/2` in submission
- Macro F1 optimization focus
- Reproducible notebook with saved model artifacts
- Submission format checks against sample template

## 9) Quick Interpretation of Your Earlier Scores

Your earlier output around:
- OOF Macro F1 around `0.70`
- OOF Middle F1 around `0.65`

This is a solid baseline for this setup. The next gains usually come from:
- Better LGBM regularization balance
- Stronger feature statistics at bag level
- Slightly smarter ensemble weighting

## 10) Common Mistakes to Avoid

- Tuning many params at once (cannot tell what helped)
- Trusting public LB over CV
- Ignoring fold instability
- Breaking sample submission order/format
- Forgetting to save artifacts for reproducibility

---

If you want, the next step is to add an **automated mini-search cell** in your notebook that tests 8-12 parameter combinations and prints a ranked table by OOF Macro F1.