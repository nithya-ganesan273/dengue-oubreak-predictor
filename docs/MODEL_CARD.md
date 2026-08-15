# Model card: dengue outbreak risk classifier

Following the model-card conventions of Mitchell et al. (2019).

## Model details

| | |
|---|---|
| **Developed by** | Nithya Ganesan |
| **Version** | 1.0.0 |
| **Date** | 2026 |
| **Type** | Binary classifier — random forest (400 trees, max depth 6, balanced class weights) behind a `StandardScaler` |
| **Alternatives evaluated** | Logistic regression, gradient boosting |
| **Inputs** | 6 features: mean temperature, annual precipitation, log population, log median household income, percent urban, population density |
| **Output** | Probability that a state-year's dengue incidence reaches the 2018–2023 75th percentile (0.2124 cases per 100k) |
| **Code** | [`src/dengue/models.py`](../src/dengue/models.py) |
| **License** | MIT (code); source data is US Government public domain |

## Intended use

**Intended:** a teaching and portfolio artefact demonstrating a reproducible
public-health data pipeline — federal data extraction, unsupervised
characterisation, and interpretable classification. Useful for exploring which
state-level covariates track reported dengue burden.

**Not intended:** operational surveillance, resource allocation, travel advice,
or any clinical or policy decision. It has no access to case reports,
importation volume, vector surveillance, or serotype data — the inputs that
actual dengue forecasting requires. The dashboard states this on the prediction
page.

## Training data

300 state-years (50 states × 2018–2023) assembled from CDC NNDSS, NOAA nClimDiv
and US Census bulk files. Full provenance in [DATA.md](DATA.md).

Outbreak prevalence: 25.0% (75 positive rows).

Territories and DC are excluded — see [DATA.md](DATA.md) for why.

## Evaluation

5-fold stratified cross-validation, seed 42. All figures out-of-fold.

| Metric | Random Forest | Logistic Regression | Gradient Boosting |
|---|---|---|---|
| ROC-AUC | **0.785 ± 0.029** | 0.749 ± 0.054 | 0.746 ± 0.054 |
| Accuracy | 0.753 | 0.733 | 0.757 |
| Precision | 0.507 | 0.479 | 0.529 |
| Recall | 0.533 | 0.707 | 0.307 |
| F1 | 0.519 | 0.570 | 0.383 |

**Baseline:** always predicting "no outbreak" gives 75% accuracy and 0 recall.
Accuracy is therefore the least meaningful metric here.

At the default 0.5 threshold the deployed model catches roughly **half** of
high-incidence state-years and is right about **half** the time it fires. That is
better than chance and not close to reliable.

## What the model actually learned

Permutation importance (AUC lost when a column is shuffled, held-out folds):

| Feature | Random Forest |
|---|---|
| `log_income` | **+0.133** |
| `pct_urban` | +0.026 |
| `avg_temp_f` | +0.009 |
| `pop_density` | +0.007 |
| `avg_precip_inches` | −0.001 |
| `log_population` | −0.007 |

Income dominates; climate barely registers. Mainland US dengue is overwhelmingly
travel-associated, so income is functioning as a proxy for **international travel
propensity**, not for mosquito habitat. See [METHODS](METHODS.md#6-the-main-finding).

## Limitations

1. **Correlational, not causal.** Nothing here supports a claim that changing
   income changes dengue risk.
2. **Ascertainment is confounded with incidence.** Wealthier states test and
   report more thoroughly, so part of the income signal is surveillance
   intensity rather than infection.
3. **The target is population-normalised while population is a predictor.**
   Coefficients on population terms cannot be read causally.
4. **The threshold is derived from the evaluation data**, giving mildly
   optimistic CV estimates.
5. **Small states are structurally favoured** by an incidence-based label.
6. **No temporal validation.** Folds are random, not forward-chained, so these
   numbers do not estimate performance on a future year. Given that 2020–21
   collapsed and 2023 surged for reasons entirely outside the feature set, honest
   forward performance would be worse.
7. **No spatial resolution.** Dengue risk is neighbourhood-scale; states are far
   too coarse.
8. **Two predictors are time-invariant** (`pct_urban`, `land_sq_mi`).
9. **Small sample.** 75 positive rows caps justifiable model complexity.

## Ethical considerations

The strongest predictor is income, and the model is partly detecting who gets
tested rather than who gets infected. Any use that directs resources *toward*
high-scoring states would risk directing them toward the best-surveilled states
rather than the most affected ones — plausibly inverting the intended equity
effect. This is a further reason the model is unsuitable for allocation
decisions.

## Maintenance

NNDSS revises historical counts, so re-running `make data` in a later year will
change 2018–2023 figures. A weekly CI job runs live-source tests to detect
upstream schema drift.
