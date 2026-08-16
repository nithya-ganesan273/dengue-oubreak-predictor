# Methods

How the panel becomes a model, and why each choice was made. Every number below
is reproduced by `make all`.

---

## 1. Feature engineering

Six predictors, chosen to be interpretable rather than numerous — 300 rows with
75 positives does not support a wide feature set.

| Feature | Rationale |
|---|---|
| `avg_temp_f` | *Aedes* survival and replication are temperature-bounded |
| `avg_precip_inches` | Rainfall creates larval habitat |
| `log_population` | Exposure denominator and travel volume proxy |
| `log_income` | Proxy for international travel propensity |
| `pct_urban` | *Aedes aegypti* is a container-breeding urban vector |
| `pop_density` | Contact-rate proxy |

### Why logs

Population spans three orders of magnitude across states (California is ~68×
Wyoming). Unlogged, a handful of large states dominate the standardised feature
space and the PCA loadings describe "big vs small" rather than anything
epidemiological.

### Why raw income was dropped

The previous version fed both `median_household_income` and `log_income` to PCA
and to every model. They correlate at **r = 0.995**. Carrying both double-weights
income in the decomposition and makes linear coefficients uninterpretable, since
the model can split one effect arbitrarily across two near-identical columns.
Only `log_income` is kept.

### Missing values are dropped, never filled

The previous version ended with `df.fillna(0)`. A missing temperature is not
0 °F and a missing income is not $0 — that silently injects extreme outliers.
The loader validates every join, drops any state-year missing a predictor, and
prints what it dropped. Only *case counts* are filled with zero, because absence
from an NNDSS table genuinely means no cases were reported.

---

## 2. The outbreak label

A state-year is labelled `outbreak = 1` if its incidence reaches the panel's
**75th percentile**, which is 0.2124 cases per 100k. Prevalence is 25.0% by
construction (75 of 300 rows).

### What changed and why

The previous definition was *top quartile of incidence **OR** ≥ 5 absolute
cases*. That disjunction pushed prevalence to 48% and, more importantly, meant
any populous state cleared the bar on raw counts alone — so the label tracked
population rather than risk, and a model could score well by learning "is this a
big state".

### Honest caveats

- **The threshold is derived from the full panel**, so it is a data-dependent
  definition of the outcome rather than an externally published cutoff. This
  induces mild optimism in cross-validation. It is a definitional choice, not a
  fitted parameter, but it is not leak-free and should not be described as such.
- **Population appears on both sides.** The label is built from
  `cases / population`, and `log_population` and `pop_density` are predictors.
  Coefficients on population terms therefore cannot be read causally.
- **Small states are structurally advantaged.** Incidence per 100k rewards low
  denominators: Wyoming reaching the threshold on a handful of travel cases is
  arithmetic, not an epidemic. This is visible on the dashboard map, where
  Wyoming shades darker than Texas.

---

## 3. PCA

Features are standardised (`StandardScaler`), then decomposed into three
components.

| Component | Variance | Dominant loadings | Reading |
|---|---|---|---|
| PC1 | 38.2% | pct_urban (0.55), pop_density (0.50), log_population (0.46) | Urban scale |
| PC2 | 28.5% | log_income (0.56), −avg_temp_f (−0.56), −precip (−0.51) | Cool, wealthy vs warm, wet |
| PC3 | 17.9% | precip (0.59), pop_density (0.52), −log_population (−0.47) | Wet and dense vs large and dry |

Three components retain **84.6%** of total variance.

---

## 4. Clustering

KMeans on the three component scores. **k is selected by silhouette score**, not
fixed in advance — the previous version printed a silhouette scan and then fitted
k=4 regardless of the result.

Silhouette by k: k=2 0.294, k=3 0.341, k=4 0.366, **k=5 0.371**, k=6 0.366,
k=7 0.359. The scan is shallow between k=4 and k=6, so k=5 is a weak optimum
rather than a decisive structure — worth stating plainly.

| Cluster | State-years | Mean temp | % urban | Density | Mean cases | Incidence | Outbreak rate |
|---|---|---|---|---|---|---|---|
| 0 | 85 | 49.7 | 77.7 | 66 | 7.0 | 0.14 | 21% |
| 1 | 69 | 60.6 | 61.5 | 114 | 3.1 | 0.06 | 4% |
| 2 | 55 | 58.3 | 82.7 | 268 | **77.2** | **0.35** | **42%** |
| 3 | 50 | 41.6 | 54.4 | 38 | 0.9 | 0.10 | 22% |
| 4 | 41 | 55.3 | 88.1 | **771** | 12.7 | 0.30 | **49%** |

Cluster 2 (warm, urban, populous — Florida, California, Texas) carries the
highest case counts. Cluster 4 (extremely dense, wealthy Northeast corridor)
carries a comparable *outbreak rate* on far fewer cases, because incidence
normalises by population. Cluster 1 — warm and wet but less urban and less
wealthy — has the **lowest** incidence of all five, which is the first hint that
climate alone does not explain US dengue.

---

## 5. Models

Three classifiers, each behind a `StandardScaler` in a `Pipeline`, evaluated
with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.

### Class weighting

Outbreaks are 25% of the panel. Unweighted, every model maximised accuracy by
predicting "no outbreak" almost everywhere — recall sat at **0.28–0.31**, which
is useless for a screening task where a missed high-incidence state-year costs
far more than a false alarm. `class_weight="balanced"` is applied to logistic
regression and random forest (gradient boosting does not support it):

| | Recall before | Recall after | F1 before | F1 after |
|---|---|---|---|---|
| Logistic Regression | 0.280 | **0.707** | 0.378 | **0.570** |
| Random Forest | 0.293 | **0.533** | 0.375 | **0.519** |

### Results

| Model | ROC-AUC | AUC sd | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.785** | 0.029 | 0.753 | 0.519 | 0.507 | 0.533 |
| Logistic Regression | 0.749 | 0.054 | 0.733 | 0.570 | 0.479 | 0.707 |
| Gradient Boosting | 0.746 | 0.054 | 0.757 | 0.383 | 0.529 | 0.307 |

A majority-class baseline scores **75% accuracy** and 0 recall, which is why
accuracy is the least informative column here.

Random Forest has the best AUC and by far the most stable one (sd 0.029 against
0.054). Logistic regression trades precision for much higher recall and remains
the model to reason with, since its coefficients are directly interpretable.

### The evaluation was itself tested for leakage

`StratifiedKFold` with shuffling puts Florida 2019 in a training fold while
Florida 2020 is scored. Since `pct_urban` and `land_sq_mi` are constant within a
state, and income and population move slowly, a model could recover state
identity rather than risk — which would make the AUC meaningless.

`make robustness` refits everything under `StratifiedGroupKFold` grouped by
state, guaranteeing no state appears in both folds
([`robustness.py`](../src/dengue/robustness.py)):

| Model | Random folds | Grouped by state | Change |
|---|---|---|---|
| Logistic Regression | 0.7490 | 0.7387 | −0.0103 |
| Random Forest | 0.7855 | 0.7808 | −0.0047 |
| Gradient Boosting | 0.7461 | 0.7501 | +0.0040 |

The estimates are not leakage-driven. The underlying reason is that the label is
not a state-level constant:

| Quantity | Value |
|---|---|
| States always outbreak | **0 / 50** |
| States never outbreak | 15 / 50 |
| States mixed across years | **35 / 50** |
| Share of label variance *between* states | **30.4%** |

Two consequences, and the second is the important one:

1. There is little state identity to memorise, so random folds do not inflate the
   score much.
2. **69.6% of the label variance is within-state, year-to-year** — and the feature
   set is nearly time-invariant, with two features literally constant per state.
   The model is therefore *structurally incapable* of explaining most of the
   variation it is scored against. AUC ≈ 0.78 is close to this design's ceiling,
   not a hyperparameter problem. Improving it requires time-varying predictors
   (importation pressure, travel volume), not a better classifier.

### ROC curves are out-of-fold

Previously the curves were drawn by fitting on the full dataset and scoring the
same rows. That reported a random-forest AUC near 1.0 — a picture of
memorisation, not skill, published directly beneath an honest CV table that said
0.78. Curves now come from `cross_val_predict`, so every probability is from a
fold that never saw the row.

### Permutation importance, not mixed units

Comparing a logistic regression's `|coef|` against a tree's
`feature_importances_` puts three incompatible units on one axis. Importance is
now measured identically for all three: **AUC lost when a single column is
shuffled**, computed on held-out folds and averaged.

| Feature | Logistic | Random Forest | Gradient Boosting |
|---|---|---|---|
| `log_income` | **+0.249** | **+0.133** | **+0.168** |
| `pct_urban` | +0.002 | +0.026 | +0.010 |
| `avg_temp_f` | +0.007 | +0.009 | +0.027 |
| `pop_density` | +0.003 | +0.007 | +0.018 |
| `avg_precip_inches` | −0.005 | −0.001 | +0.014 |
| `log_population` | −0.004 | −0.007 | +0.007 |

---

## 6. The main finding

**Income dominates every model by an order of magnitude, and temperature barely
registers.** Shuffling `log_income` costs the logistic model 0.249 AUC;
shuffling temperature costs it 0.007.

This is the opposite of what the previous version claimed ("temperature and
urbanization are the strongest predictors") and it is the more defensible
result, because it matches the mechanism: **mainland US dengue is overwhelmingly
travel-associated.** Cases are imported by people returning from endemic regions,
and international travel propensity scales with income. Local climate matters for
onward transmission, which mostly does not happen in the continental US.

Two consequences worth being explicit about:

1. The model is best understood as detecting **importation pressure**, not
   habitat suitability. `log_income` is a proxy for travel volume, not a causal
   driver of mosquito ecology.
2. It is also partly detecting **surveillance intensity**: wealthier states test
   and report more thoroughly. Some of that 0.249 is ascertainment, not
   incidence, and this data cannot separate the two.

An AUC of 0.785 on 300 rows with six coarse predictors is a modest, believable
result for a genuinely hard cross-sectional problem — not a strong one.

---

## 7. Reproducibility

- Single seed (`RANDOM_SEED = 42` in [`config.py`](../src/dengue/config.py))
  threaded through every split, model and decomposition.
- `make all` rebuilds every figure and metric from the committed raw CSVs with
  no network access; CI runs exactly this on every push.
- `make data` re-extracts the raw CSVs from the live federal sources.
- A scheduled weekly CI job runs the `network`-marked tests against CDC, NOAA
  and Census to catch upstream schema drift.
