# 🦟 Dengue Outbreak Risk Predictor — USA (2018–2023)

A machine learning pipeline that predicts **dengue outbreak risk by US state** using CDC surveillance data, NOAA climate data, and US Census demographics. Built to demonstrate public health data science skills aligned with the **CDC Center for Forecasting and Outbreak Analytics (CFA)**.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Results](#results)
- [Project Structure](#project-structure)
- [Setup & Run](#setup--run)
- [Data Sources](#data-sources)
- [Methods](#methods)
- [Dashboard](#dashboard)
- [JD Alignment](#jd-alignment)

---

## Overview

Dengue fever in the United States is primarily driven by travel-related importation, with local transmission risk shaped by mosquito habitat suitability, climate, and population density. This project:

1. **Extracts** state-level dengue case counts from CDC NNDSS Annual Tables (2018–2023)
2. **Merges** climate (NOAA) and demographic (Census) predictors
3. **Applies PCA and KMeans clustering** to characterize state-level risk profiles
4. **Trains three ML models** (Logistic Regression, Random Forest, Gradient Boosting) to predict outbreak risk
5. **Visualizes results** in an interactive Streamlit dashboard

---

## Results

### Model Performance (5-fold stratified CV)

| Model | ROC-AUC | Accuracy | F1 Score |
|---|---|---|---|
| **Logistic Regression** | **0.800** | **0.743** | **0.717** |
| Gradient Boosting | 0.790 | 0.693 | 0.677 |
| Random Forest | 0.784 | 0.723 | 0.709 |

> Logistic Regression achieves the best AUC (0.80) and remains the most interpretable — coefficients map directly to log-odds of outbreak risk.

### ROC Curves

![ROC Curves](assets/roc_curves.png)

### Feature Importance

![Feature Importance](assets/feature_importance.png)

> **Temperature** and **urbanization** are the strongest predictors of outbreak risk across all three models.

---

### Exploratory Data Analysis

![EDA](assets/eda.png)

> **Left**: Florida, California, Texas, and New York dominate case counts. 2022 saw a major spike in Florida (925 cases). **Right**: Correlation matrix — temperature and urbanization show the strongest positive associations with dengue burden.

---

### PCA Analysis

![PCA Analysis](assets/pca_analysis.png)

| Component | Variance Explained | Dominant Features | Interpretation |
|---|---|---|---|
| **PC1** | 43.2% | Urbanization, log income | Socioeconomic/urban gradient |
| **PC2** | 30.1% | Temperature, precipitation | Climate gradient |
| **PC3** | 16.0% | Precipitation | Rainfall variation |

> 3 components capture **89.4%** of total variance.

---

### State Clustering (KMeans, k=4)

![Clustering](assets/clustering.png)

| Cluster | Profile | Mean Cases |
|---|---|---|
| **0** | Warm, wet, mid-income states (SE) | 13.2 |
| **1** | Cool, dry, low-population states (Mountain/Plains) | 7.5 |
| **2** | Temperate, mixed (NE/Midwest) | 23.9 |
| **3** | Warm, high-population, urban (FL, CA, TX, NY) | **202.8** |

> Cluster 3 states carry **27× more cases** than Cluster 1 states on average.

---

## Project Structure

```
dengue-outbreak-predictor/
│
├── assets/                        ← README images (plots)
│   ├── eda.png
│   ├── pca_analysis.png
│   ├── roc_curves.png
│   ├── feature_importance.png
│   └── clustering.png
│
├── data/
│   ├── raw/                       ← Source data (CSV)
│   │   ├── cdc_dengue_cases.csv   ← Extracted from CDC NNDSS PDFs
│   │   ├── noaa_temperature.csv   ← NOAA state annual avg temperature
│   │   ├── noaa_precipitation.csv ← NOAA state annual precipitation
│   │   └── census_demographics.csv← Census population, income, urbanization
│   └── processed/
│       ├── dengue_master.csv      ← Merged analysis-ready dataset
│       └── dengue_with_clusters.csv← Master + PCA + cluster labels
│
├── src/
│   ├── data_loader.py             ← Loads, merges, engineers features
│   ├── features.py                ← EDA, PCA, KMeans clustering
│   └── models.py                  ← Logistic Regression, RF, GBM + eval
│
├── dashboard/
│   └── app.py                     ← Streamlit interactive dashboard
│
├── outputs/
│   ├── models/
│   │   ├── model_results.csv      ← CV scores for all models
│   │   └── all_results.json       ← Results for dashboard loading
│   └── plots/                     ← All generated figures
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Run

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/dengue-outbreak-predictor.git
cd dengue-outbreak-predictor
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
# Build master dataset
python src/data_loader.py

# Run EDA, PCA, and clustering
python src/features.py

# Train and evaluate all models
python src/models.py

# Launch interactive dashboard
streamlit run dashboard/app.py
```

Each script is self-contained and prints progress to stdout. Run them in order on first setup.

---

## Data Sources

| Dataset | Source | Years | Granularity |
|---|---|---|---|
| Dengue case counts | [CDC NNDSS Annual Tables](https://www.cdc.gov/nndss/data-statistics/infectious-tables/index.html) | 2018–2023 | State |
| Average temperature | [NOAA Climate at a Glance](https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/) | 2018–2023 | State |
| Annual precipitation | [NOAA Climate at a Glance](https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/) | 2018–2023 | State |
| Population, income, urbanization | [US Census ACS](https://data.census.gov) | 2018–2023 | State |

**Note on CDC data**: Dengue cases were extracted from NNDSS Table 2f PDFs using `pdfplumber`. Values of `—` (no reported cases) and `N` (not reportable) were treated as 0.

---

## Methods

### Feature Engineering
- `cases_per_100k` = dengue cases / population × 100,000
- `log_income` = log(median household income) — reduces right skew
- **Outbreak label**: binary — top quartile of cases/100k OR ≥5 absolute cases

### PCA
- Features standardized with `StandardScaler` before PCA
- 3 components retained (89.4% cumulative variance)
- Loadings interpreted to identify socioeconomic vs climate axes

### Clustering
- KMeans on PC1–PC3 scores
- Optimal k=4 selected by silhouette score analysis (best score: 0.389)

### Models
- All models wrapped in `sklearn.pipeline.Pipeline` with `StandardScaler`
- Evaluated with `StratifiedKFold(n_splits=5)` to preserve class balance
- Metrics: ROC-AUC, Accuracy, F1
- Best model saved to `outputs/models/best_model.pkl`

---

## Dashboard

The Streamlit dashboard has 5 pages:

| Page | Description |
|---|---|
| **Overview Map** | Bar charts of cases by state for selected year, full data table |
| **EDA & Trends** | Time series, correlation matrix, scatter plots |
| **PCA & Clustering** | Scree plot, loadings heatmap, cluster scatter, cluster profiles |
| **Model Performance** | CV results table, ROC curves, feature importance |
| **Risk Predictor** | Interactive sliders → real-time outbreak probability from best model |

---

## JD Alignment

This project directly addresses every technical requirement from the CDC CFA Internship posting:

| JD Requirement | Implementation |
|---|---|
| *"Apply PCA and clustering to identify data characteristics"* | `src/features.py` — PCA (89.4% in 3 PCs) + KMeans (k=4, silhouette=0.389) |
| *"Conduct exploratory regression analyses to examine how data relate to disease outbreaks"* | `src/models.py` — Logistic Regression as interpretable baseline with full coefficient analysis |
| *"Characterize and summarize variations in various data sources/systems"* | `src/features.py` — EDA plots, correlation matrix, variance decomposition across 4 datasets |
| *"Goal of informing future intervention strategies"* | Dashboard cluster profiles + risk predictor identify highest-burden state groups |
| *"Collaborate with CFA data scientists"* | Modular, documented codebase with clear separation of data loading, feature engineering, and modeling |

---

## License

MIT License — free to use and modify.

---

*Data from CDC NNDSS is public domain. NOAA and Census data are publicly available.*
