<h1 align="center">🦟 Dengue Outbreak Risk Predictor</h1>

<p align="center">
  <strong>A reproducible pipeline that reconstructs six years of US state-level dengue surveillance<br>
  from three federal sources, then asks what actually predicts outbreak risk.</strong>
</p>

<p align="center">
  <a href="https://github.com/nithya-ganesan273/dengue-outbreak-predictor/actions/workflows/ci.yml">
    <img alt="CI" src="https://github.com/nithya-ganesan273/dengue-outbreak-predictor/actions/workflows/ci.yml/badge.svg">
  </a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="Tests" src="https://img.shields.io/badge/tests-35%20passing-brightgreen">
  <img alt="Data" src="https://img.shields.io/badge/data-CDC%20%C2%B7%20NOAA%20%C2%B7%20Census-informational">
</p>

<p align="center">
  <a href="docs/INSTRUCTIONS.md">Run it</a> ·
  <a href="docs/DATA.md">Data provenance</a> ·
  <a href="docs/METHODS.md">Methods</a> ·
  <a href="docs/MODEL_CARD.md">Model card</a>
</p>

![Dashboard overview](assets/screenshots/overview.png)

---

## The finding

Across 300 state-years, the strongest predictor of dengue outbreak risk in the
United States is not temperature. It is **income**.

Shuffling `log(median household income)` costs the logistic model **0.249 AUC**.
Shuffling average temperature costs it **0.007** — a factor of 35.

That inversion is the point of the project, and it is the *expected* result once
you take the epidemiology seriously: **mainland US dengue is overwhelmingly
travel-associated.** Cases arrive with people returning from endemic regions, and
international travel propensity scales with income. Local climate governs onward
transmission, which largely does not happen in the continental US.

The national time series says the same thing more plainly than any model:

| Year | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|
| **Reported cases** | 460 | 1,151 | 426 | **180** | 1,453 | **1,952** |

Cases collapse through 2020–21 as international travel stops, then overshoot
their previous peak in 2023 during the global dengue surge. No climate variable
in this dataset moved that way.

> **A caveat stated up front:** part of that income signal is almost certainly
> *ascertainment* — wealthier states test and report more thoroughly — and this
> data cannot separate surveillance intensity from true incidence. See the
> [model card](docs/MODEL_CARD.md#ethical-considerations).

---

## Contents

- [The finding](#the-finding)
- [How it works](#how-it-works)
- [Quickstart](#quickstart)
- [Data](#data)
- [Results](#results)
- [Dashboard](#dashboard)
- [Engineering](#engineering)
- [What this project demonstrates](#what-this-project-demonstrates)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)

---

## How it works

```mermaid
flowchart TD
    subgraph sources["Federal sources (no API key required)"]
        CDC["<b>CDC NNDSS</b><br/>weekly surveillance tables<br/>Socrata API"]
        NOAA["<b>NOAA nClimDiv</b><br/>statewide monthly climate<br/>fixed-width archive"]
        CENSUS["<b>US Census</b><br/>PEP · SAIPE · 2020 UA<br/>bulk files"]
    end

    subgraph extraction["extract/ — refreshed by: make data"]
        E1["<b>cdc.py</b><br/>revised counts<br/>partial-year guard<br/>NYC folded into NY"]
        E2["<b>noaa.py</b><br/>discover current file<br/>annualise, reject gaps"]
        E3["<b>census.py</b><br/>two PEP vintages<br/>positional SAIPE parse"]
    end

    RAW[("<b>data/raw/</b><br/>4 CSVs + manifest")]

    LOADER["<b>data_loader.py</b><br/>validated joins, no imputation<br/>incidence · logs · outbreak label"]
    MASTER[("<b>data/processed/</b><br/>300 state-years")]

    FEATURES["<b>features.py</b><br/>PCA to 3 PCs (84.6%)<br/>KMeans, k by silhouette"]
    MODELS["<b>models.py</b><br/>LogReg · RF · GBM<br/>5-fold stratified CV"]

    ART[("<b>outputs/</b><br/>plots · metrics · model")]
    DASH["<b>dashboard/app.py</b><br/>Streamlit<br/>5 URL-addressable views"]

    CDC --> E1 --> RAW
    NOAA --> E2 --> RAW
    CENSUS --> E3 --> RAW
    RAW --> LOADER --> MASTER
    MASTER --> FEATURES --> ART
    MASTER --> MODELS --> ART
    ART --> DASH
    MASTER --> DASH

    classDef src fill:#E8F1F8,stroke:#0072B2,color:#112233
    classDef code fill:#FFF4E6,stroke:#D55E00,color:#221100
    classDef store fill:#EAF6F0,stroke:#009E73,color:#112233
    class CDC,NOAA,CENSUS src
    class E1,E2,E3,LOADER,FEATURES,MODELS,DASH code
    class RAW,MASTER,ART store
```

Each stage is a module you can run on its own, and `make all` runs the whole
chain from the committed raw data with no network access.

---

## Quickstart

```bash
git clone https://github.com/nithya-ganesan273/dengue-outbreak-predictor.git
cd dengue-outbreak-predictor
pip install -e ".[dev]"

make all          # merge → analyse → train → robustness  (~4 min, offline)
make dashboard    # http://localhost:8501
```

Optional:

```bash
make data           # re-extract everything from CDC / NOAA / Census
make test           # 35 offline tests
make test-network   # check whether upstream schemas have drifted
make lint
```

Full walkthrough with expected output at every step:
**[docs/INSTRUCTIONS.md](docs/INSTRUCTIONS.md)**

---

## Data

300 state-years — 50 states × 2018–2023. Every value is extracted by code in
[`src/dengue/extract/`](src/dengue/extract); nothing is hand-entered.

| Dataset | Source | Access |
|---|---|---|
| Dengue cases | [CDC NNDSS](https://data.cdc.gov) weekly tables | Socrata API |
| Temperature, precipitation | [NOAA nClimDiv](https://www.ncei.noaa.gov/pub/data/cirs/climdiv) statewide | Fixed-width archive |
| Population | Census Population Estimates Program | Bulk CSV |
| Median household income | Census SAIPE | Bulk fixed-width |
| Percent urban, land area | 2020 Census urban-area file | Bulk XLSX |

**No API keys.** The Census data API now requires one, which would make this
repo unreproducible for anyone cloning it — so the pipeline reads Census bulk
files instead.

### Three things about NNDSS that change the numbers

Reconstructing an annual series from NNDSS is the hardest part of this project,
and getting it wrong is silent.

**1. Counts are revised upward after the year closes.** Each weekly row carries
the previous year's cumulative total, and read at week 52 that is the settled
figure. For travel-associated dengue the revisions are large:

| | 2020 as published | 2020 revised |
|---|---|---|
| New York | 4 | **43** |
| National | 306 | **426** |

This project uses the revised figures and keeps the year-end figures as a
cross-check.

**2. Some published tables are frozen mid-year and were never withdrawn.**
`29js-qshz` stops at 2019 week 21; `nr42-fsyk` at 2022 week 5. Reading a
cumulative column from one returns a fraction of the year — Florida 2019 reads as
29 instead of 314. The extractor rejects any table that fails to reach week 52,
and [a test](tests/test_pipeline.py) covers it.

**3. Reporting areas are not states.** New York City reports separately from New
York State and must be summed. Census divisions, national aggregates and
territories have to be dropped.

Territories are excluded deliberately: they sustain *endemic local transmission*,
a different mechanism entirely. Puerto Rico reported 648 cases in 2022 from 6% of
Florida's population. Full reasoning in [docs/DATA.md](docs/DATA.md).

---

## Results

### Model performance

5-fold stratified cross-validation, all figures out-of-fold.

| Model | ROC-AUC | AUC sd | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.785** | **0.029** | 0.753 | 0.507 | 0.533 | 0.519 |
| Logistic Regression | 0.749 | 0.054 | 0.733 | 0.479 | **0.707** | **0.570** |
| Gradient Boosting | 0.746 | 0.054 | 0.757 | 0.529 | 0.307 | 0.383 |

A majority-class baseline scores **75% accuracy** and zero recall, which is why
accuracy is the least useful column here. Random Forest wins on AUC and is
markedly more stable (sd 0.029 vs 0.054); logistic regression trades precision
for much higher recall and stays the model to reason with.

Outbreaks are 25% of the panel, and unweighted the models simply predicted "no
outbreak" almost everywhere — recall 0.28–0.31. `class_weight="balanced"` lifted
logistic recall to **0.707**.

<p align="center">
  <img src="outputs/plots/roc_curves.png" alt="Out-of-fold ROC curves" width="52%">
</p>

These curves come from `cross_val_predict`, so every probability is from a fold
that never saw the row. An earlier version of this repo drew them by fitting and
scoring on the same data, which put a near-perfect random-forest curve directly
above an honest CV table reporting 0.78.

### Is that AUC just leakage?

Random folds let Florida 2019 train while Florida 2020 is scored — and
`pct_urban` is *constant* within a state, with income and population moving
slowly. So a model could plausibly learn "this row is Florida" and recover a
persistent label instead of learning anything about risk. That objection deserves
a measurement, not an argument, so `make robustness` refits everything under
`StratifiedGroupKFold` grouped by state, where no state appears in both folds:

| Model | Random folds | Grouped by state | Change |
|---|---|---|---|
| Logistic Regression | 0.749 | 0.739 | −0.010 |
| Random Forest | 0.785 | 0.781 | −0.005 |
| Gradient Boosting | 0.746 | 0.750 | +0.004 |

**Essentially no inflation.** The reason is checkable in the same artefact:
**zero of 50 states are always-outbreak**, 35 are mixed across years, and only
**30.4%** of label variance lies between states. The label is not a property of
the state, so there is little state identity to memorise — 70% of the variation
the model is scored on is year-to-year movement within a state.

That cuts both ways, and the second half is the more important half: because the
feature set is nearly time-invariant, the model is **structurally unable** to
explain that 70%. An AUC near 0.78 is close to the ceiling this design can reach,
not a tuning problem. Two tests enforce both halves of this
([`test_pipeline.py`](tests/test_pipeline.py)).

### What the models rely on

![Permutation importance](outputs/plots/feature_importance.png)

Importance is **AUC lost when a single column is shuffled**, measured on held-out
folds — the same unit for all three models, unlike comparing `|coef|` against
`feature_importances_`.

| Feature | Logistic | Random Forest | Gradient Boosting |
|---|---|---|---|
| `log_income` | **+0.249** | **+0.133** | **+0.168** |
| `pct_urban` | +0.002 | +0.026 | +0.010 |
| `avg_temp_f` | +0.007 | +0.009 | +0.027 |
| `pop_density` | +0.003 | +0.007 | +0.018 |
| `avg_precip_inches` | −0.005 | −0.001 | +0.014 |
| `log_population` | −0.004 | −0.007 | +0.007 |

### Structure in the data

![PCA](outputs/plots/pca_analysis.png)

Three components retain **84.6%** of variance: PC1 is urban scale (38.2%), PC2
separates cool-and-wealthy from warm-and-wet (28.5%), PC3 is wet-and-dense
(17.9%).

![Clustering](outputs/plots/clustering.png)

KMeans on the component scores, with **k chosen by silhouette score** (k=5,
0.371) rather than fixed in advance:

| Cluster | State-years | Mean temp | % urban | Density | Mean cases | Incidence | Outbreak rate |
|---|---|---|---|---|---|---|---|
| 2 | 55 | 58.3 | 82.7 | 268 | **77.2** | **0.35** | 42% |
| 4 | 41 | 55.3 | 88.1 | **771** | 12.7 | 0.30 | **49%** |
| 0 | 85 | 49.7 | 77.7 | 66 | 7.0 | 0.14 | 21% |
| 3 | 50 | 41.6 | 54.4 | 38 | 0.9 | 0.10 | 22% |
| 1 | 69 | 60.6 | 61.5 | 114 | 3.1 | 0.06 | 4% |

Cluster 1 is the interesting one: **warm and wet, but with the lowest dengue
incidence of all five.** Warmth without wealth and urbanisation produces almost
no reported dengue — the same conclusion the importance table reaches, arrived at
without a model.

---

## Dashboard

Five views, each addressable by URL (`?page=models&year=2023`) so any state can
be linked or bookmarked.

| View | What it shows |
|---|---|
| **Overview & map** | Choropleth of incidence, headline metrics, top 15 states |
| **Trends & correlations** | National series, per-state trends, correlations, climate scatter |
| **PCA & clustering** | Scree, loadings, clusters in PC space, cluster profiles |
| **Model performance** | CV metrics, out-of-fold ROC, permutation importance |
| **Risk predictor** | Score a state profile against the trained model |

<table>
  <tr>
    <td width="50%"><img src="assets/screenshots/trends.png" alt="Trends"></td>
    <td width="50%"><img src="assets/screenshots/models.png" alt="Model performance"></td>
  </tr>
  <tr>
    <td align="center"><em>Trends &amp; correlations</em></td>
    <td align="center"><em>Model performance</em></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/screenshots/clusters.png" alt="PCA and clustering"></td>
    <td width="50%"><img src="assets/screenshots/predictor.png" alt="Risk predictor"></td>
  </tr>
  <tr>
    <td align="center"><em>PCA &amp; clustering</em></td>
    <td align="center"><em>Risk predictor</em></td>
  </tr>
</table>

Screenshots are generated by [`tools/capture_screenshots.py`](tools/capture_screenshots.py),
so the documentation cannot drift from the app.

---

## Engineering

The analysis is only useful if it reproduces, so the repo is built for that.

- **`make all` rebuilds every figure and number in this README** from the
  committed raw CSVs, offline. CI runs exactly that on every push and uploads the
  artefacts.
- **One seed** (`RANDOM_SEED = 42`) threaded through every split, decomposition
  and model.
- **Extraction is separated from analysis.** `make data` re-pulls from the live
  federal sources and writes a
  [manifest](data/raw/extraction_manifest.json) recording which dataset IDs and
  file versions produced the current extract.
- **35 offline tests** covering the fixed-width parser byte offsets, the
  partial-year guard, NYC/state summation, absence of imputed values, climate
  plausibility ranges, and reference values published by the sources themselves
  (Florida 2022 = 925; Alabama 2018 population = 4,891,628).
- **A weekly CI job hits the live APIs** to catch upstream schema drift, which is
  the most likely way this project breaks. It does not run on pull requests, so a
  federal outage cannot fail unrelated work.
- **A test that fails if the data looks hand-entered:** more than 10% of
  population values landing on a round thousand is treated as a defect.

### Bugs found and fixed during this rebuild

Worth listing, because each was silently wrong rather than loudly broken:

| Issue | Effect |
|---|---|
| `→` in `print()` under Windows cp1252 | Pipeline crashed mid-run; `features.py` died before clustering and `models.py` before saving the model, so a fresh Windows clone could not produce the dashboard's inputs |
| Partial-year NNDSS tables | Florida 2019 read as 29 instead of 314 |
| Year-end instead of revised counts | New York 2020 read as 4 instead of 43 |
| ROC curves fitted and scored on the same rows | Reported near-perfect discrimination |
| `median_household_income` and `log_income` both used | r = 0.995; income double-weighted in PCA |
| `df.fillna(0)` across all columns | A missing temperature would become 0 °F |
| Outbreak label OR'd in "≥ 5 cases" | 48% prevalence; label tracked population, not risk |
| Silhouette scan computed then ignored | Fitted k=4 while the scan preferred k=5 |
| "Overview Map" page | Contained no map |
| `best_model.pkl` gitignored, no graceful path | Dashboard crashed on a fresh clone |

---

## What this project demonstrates

- **Extracting analysis-ready data from messy federal sources** — three
  agencies, five file formats, three schema generations, no API keys, and
  documented handling of the traps in each.
- **Unsupervised characterisation** — PCA to identify the axes of variation
  across sources, KMeans with the cluster count chosen by a validation metric
  rather than assumed.
- **Interpretable classification** — a regularised linear baseline kept
  alongside tree ensembles, imbalance handled deliberately, and importance
  measured in one comparable unit.
- **Evaluation that does not flatter the model** — out-of-fold everything, an
  explicitly stated majority-class baseline, and reported metrics that are
  modest because the problem is hard.
- **Reproducibility as a property of the repo** — pinned seeds, a manifest,
  offline rebuilds in CI, and tests that assert published reference values.
- **Communicating uncertainty** — a model card that says plainly what the model
  must not be used for, and a headline finding presented together with the
  confound that could explain it.

---

## Limitations

Stated in full in the [model card](docs/MODEL_CARD.md). The ones that matter
most:

1. **Correlational, not causal.** Nothing here says changing income changes risk.
2. **Ascertainment is confounded with incidence** — wealthier states surveil
   more.
3. **No temporal validation.** Folds are random, not forward-chained. Given that
   2020–21 collapsed and 2023 surged for reasons outside the feature set, honest
   forward performance would be worse.
4. **The outbreak threshold is derived from the evaluation data**, so CV is
   mildly optimistic.
5. **Incidence favours small states** — Wyoming clears the threshold on a handful
   of cases.
6. **States are far too coarse.** Dengue risk is neighbourhood-scale.
7. **Reported cases are not infections**, and 75 positive rows caps justifiable
   model complexity.

This is a demonstration pipeline, not a surveillance tool.

---

## Repository layout

```
├── src/dengue/
│   ├── config.py            paths, seed, feature set, jurisdictions
│   ├── extract/
│   │   ├── _http.py         cached fetch with retries
│   │   ├── cdc.py           NNDSS across three schema generations
│   │   ├── noaa.py          nClimDiv fixed-width parser
│   │   └── census.py        PEP · SAIPE · 2020 urban areas
│   ├── data_loader.py       validated merge, features, outbreak label
│   ├── features.py          EDA · PCA · KMeans
│   ├── models.py            CV, out-of-fold ROC, permutation importance
│   ├── plotting.py          shared style and palette
│   └── cli.py               dengue {extract,merge,analyse,train,all}
├── dashboard/app.py         Streamlit, URL-addressable views
├── tools/capture_screenshots.py
├── tests/                   35 offline + 7 live-source tests
├── docs/                    INSTRUCTIONS · DATA · METHODS · MODEL_CARD
├── data/raw/                extracted CSVs + extraction manifest
├── data/processed/          the 300-row panel
├── outputs/                 plots, metrics, trained model
└── .github/workflows/ci.yml lint · test · offline rebuild · weekly live check
```

---

## License

[MIT](LICENSE) for the code and derived analysis. Source data from CDC NNDSS,
NOAA and the US Census Bureau are US Government works in the public domain.
