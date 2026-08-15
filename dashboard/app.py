"""
Dengue outbreak risk dashboard.

Run with::

    streamlit run dashboard/app.py

Pages are addressable by query string (``?page=risk-predictor&year=2023``) so a
view can be linked, bookmarked, or screenshotted without clicking through the
sidebar. Everything the dashboard needs is read from ``data/processed`` and
``outputs/`` - it never retrains a model.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from matplotlib import pyplot as plt

# Streamlit executes this file as a script, so the package needs to be importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dengue.config import (  # noqa: E402
    BEST_MODEL_PKL,
    CLUSTERS_CSV,
    FEATURE_COLS,
    MASTER_CSV,
    PLOTS,
    RESULTS_JSON,
)
from dengue.plotting import PALETTE, style  # noqa: E402

st.set_page_config(
    page_title="Dengue Outbreak Risk",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Hide Streamlit's own chrome (deploy button, hamburger, footer) so the app
# reads as a finished dashboard rather than a dev preview.
st.markdown(
    """
    <style>
      div[data-testid="stToolbar"] { visibility: hidden; height: 0; position: fixed; }
      div[data-testid="stDecoration"] { display: none; }
      #MainMenu, footer { visibility: hidden; height: 0; }
      .block-container { padding-top: 2.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = {
    "overview": "Overview & map",
    "eda": "Trends & correlations",
    "clusters": "PCA & clustering",
    "models": "Model performance",
    "predictor": "Risk predictor",
}

STATE_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
    "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE",
    "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ",
    "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
    "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR",
    "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT",
    "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}

PRETTY = {
    "avg_temp_f": "Avg temperature (F)",
    "avg_precip_inches": "Annual precipitation (in)",
    "log_population": "log(population)",
    "log_income": "log(median income)",
    "pct_urban": "Percent urban",
    "pop_density": "Population density",
}

MISSING_DATA_HELP = """
### Pipeline output not found

This dashboard reads files the pipeline produces. Build them first:

```bash
make all          # extract -> merge -> analyse -> train
```

or step by step:

```bash
python -m dengue.extract       # data/raw/*.csv      (needs internet)
python -m dengue.data_loader   # data/processed/dengue_master.csv
python -m dengue.features      # PCA + clusters + plots
python -m dengue.models        # models + outputs/models/best_model.pkl
```
"""


# ── Loading ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_panel() -> pd.DataFrame:
    return pd.read_csv(MASTER_CSV)


@st.cache_data
def load_clusters() -> pd.DataFrame | None:
    return pd.read_csv(CLUSTERS_CSV) if CLUSTERS_CSV.exists() else None


@st.cache_data
def load_results() -> dict | None:
    if not RESULTS_JSON.exists():
        return None
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))


@st.cache_resource
def load_model() -> dict | None:
    if not BEST_MODEL_PKL.exists():
        return None
    with BEST_MODEL_PKL.open("rb") as handle:
        return pickle.load(handle)


def highest_incidence(frame: pd.DataFrame) -> str:
    """Formatted label for the state with the highest incidence."""
    if frame["cases_per_100k"].max() == 0:
        return "none"
    row = frame.loc[frame["cases_per_100k"].idxmax()]
    return f"{row['state']} ({row['cases_per_100k']:.2f})"


def show_plot(name: str, caption: str) -> None:
    """Render a pipeline-generated figure, or explain why it is absent."""
    path = PLOTS / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"`outputs/plots/{name}` not generated yet - run `make analyse`.")


if not MASTER_CSV.exists():
    st.title("Dengue Outbreak Risk Dashboard")
    st.warning("No processed data found.")
    st.markdown(MISSING_DATA_HELP)
    st.stop()

panel = load_panel()
clusters = load_clusters()
results = load_results()
bundle = load_model()

# ── Navigation, backed by the query string ───────────────────────────────────
params = st.query_params
requested = params.get("page", "overview")
page_key = requested if requested in PAGES else "overview"

st.sidebar.title("🦟 Dengue Risk")
st.sidebar.caption("CDC NNDSS · NOAA nClimDiv · US Census · 2018-2023")

selected_label = st.sidebar.radio(
    "View", list(PAGES.values()), index=list(PAGES).index(page_key)
)
page_key = next(key for key, label in PAGES.items() if label == selected_label)

years = sorted(panel["year"].unique(), reverse=True)
requested_year = params.get("year")
year_index = (
    years.index(int(requested_year))
    if requested_year and requested_year.isdigit() and int(requested_year) in years
    else 0
)
year = st.sidebar.selectbox("Year", years, index=year_index)

# Keep the URL in step with the widgets so the view stays linkable.
if params.get("page") != page_key or params.get("year") != str(year):
    st.query_params.update({"page": page_key, "year": str(year)})

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
**Sources**
- CDC NNDSS weekly tables
- NOAA nClimDiv statewide climate
- US Census PEP · SAIPE · 2020 UA

**Methods**
- PCA · KMeans
- Logistic regression · RF · GBM
"""
)
if bundle:
    st.sidebar.success(f"Model: {bundle['name']}\n\nOut-of-fold AUC {bundle['cv_roc_auc']:.3f}")

year_panel = panel[panel["year"] == year].copy()

# ── Overview ─────────────────────────────────────────────────────────────────
if page_key == "overview":
    st.title("Dengue cases by state")
    st.caption(
        f"Reported dengue virus infections, {year}. Counts are NNDSS revised "
        "totals; territories and DC are outside this panel."
    )

    total = int(year_panel["dengue_cases"].sum())
    outbreaks = int(year_panel["outbreak"].sum())
    leader = year_panel.loc[year_panel["dengue_cases"].idxmax()]
    national = panel.groupby("year")["dengue_cases"].sum()
    previous = national.get(year - 1)

    columns = st.columns(4)
    columns[0].metric(
        "Total reported cases", f"{total:,}",
        delta=None if previous is None else f"{total - int(previous):+,} vs {year - 1}",
    )
    columns[1].metric("States above outbreak threshold", outbreaks)
    columns[2].metric("Highest count", f"{leader['state']} ({int(leader['dengue_cases']):,})")
    columns[3].metric("Highest incidence", highest_incidence(year_panel))

    year_panel["code"] = year_panel["state"].map(STATE_ABBR)
    figure = px.choropleth(
        year_panel,
        locations="code",
        locationmode="USA-states",
        scope="usa",
        color="cases_per_100k",
        color_continuous_scale="YlOrRd",
        hover_name="state",
        hover_data={
            "dengue_cases": ":,", "cases_per_100k": ":.3f",
            "avg_temp_f": ":.1f", "code": False,
        },
        labels={"cases_per_100k": "Cases / 100k"},
    )
    figure.update_layout(
        margin=dict(l=0, r=0, t=10, b=0), height=460,
        coloraxis_colorbar=dict(title="Cases<br>per 100k"),
    )
    st.plotly_chart(figure, use_container_width=True)

    left, right = st.columns([3, 2])
    with left:
        st.subheader(f"Top 15 states, {year}")
        top = year_panel.nlargest(15, "dengue_cases")
        style()
        chart, axis = plt.subplots(figsize=(7, 5.5))
        colours = [PALETTE[1] if flag else PALETTE[0] for flag in top["outbreak"]]
        axis.barh(top["state"], top["dengue_cases"], color=colours)
        axis.invert_yaxis()
        axis.set_xlabel("Reported cases")
        axis.grid(axis="x")
        st.pyplot(chart)
        plt.close(chart)
        st.caption("Orange = at or above the outbreak incidence threshold.")

    with right:
        st.subheader("State detail")
        st.dataframe(
            year_panel[
                ["state", "dengue_cases", "cases_per_100k", "avg_temp_f", "pct_urban", "outbreak"]
            ]
            .sort_values("dengue_cases", ascending=False)
            .reset_index(drop=True),
            use_container_width=True,
            height=460,
        )

# ── Trends & correlations ────────────────────────────────────────────────────
elif page_key == "eda":
    st.title("Trends and correlations")

    national = panel.groupby("year")["dengue_cases"].sum().reset_index()
    trend = px.line(national, x="year", y="dengue_cases", markers=True)
    trend.update_traces(line_color=PALETTE[0], line_width=3)
    trend.update_layout(
        height=340, margin=dict(l=0, r=0, t=30, b=0),
        title="National reported dengue cases, 50-state total",
        yaxis_title="Cases", xaxis_title="Year",
    )
    st.plotly_chart(trend, use_container_width=True)
    st.caption(
        "Cases collapse in 2020-21 as international travel stops, then rebound "
        "sharply in 2023 during the global dengue surge - consistent with US "
        "dengue being largely travel-associated."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Top 8 states over time")
        leaders = panel.groupby("state")["dengue_cases"].sum().nlargest(8).index
        subset = panel[panel["state"].isin(leaders)]
        lines = px.line(subset, x="year", y="dengue_cases", color="state", markers=True,
                        color_discrete_sequence=list(PALETTE))
        lines.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0),
                            yaxis_title="Cases", xaxis_title="Year")
        st.plotly_chart(lines, use_container_width=True)

    with right:
        st.subheader("Feature correlations")
        columns = list(FEATURE_COLS) + ["dengue_cases", "cases_per_100k"]
        correlation = panel[columns].corr()
        heat = px.imshow(
            correlation,
            x=[PRETTY.get(c, c) for c in columns],
            y=[PRETTY.get(c, c) for c in columns],
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f",
        )
        heat.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(heat, use_container_width=True)

    st.subheader("Incidence against climate")
    left, right = st.columns(2)
    for column, label, container in (
        ("avg_temp_f", "Average temperature (F)", left),
        ("avg_precip_inches", "Annual precipitation (in)", right),
    ):
        scatter = px.scatter(
            panel, x=column, y="cases_per_100k", color="outbreak",
            hover_name="state", log_y=False,
            color_continuous_scale=[PALETTE[0], PALETTE[1]],
            labels={column: label, "cases_per_100k": "Cases per 100k"},
        )
        scatter.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0),
                              coloraxis_showscale=False)
        container.plotly_chart(scatter, use_container_width=True)

# ── PCA & clustering ─────────────────────────────────────────────────────────
elif page_key == "clusters":
    st.title("PCA and state clustering")
    st.markdown(
        "Six standardised predictors are reduced to three principal components, "
        "then state-years are grouped by KMeans. The cluster count is chosen by "
        "silhouette score rather than fixed in advance."
    )

    show_plot("pca_analysis.png", "Scree plot and component loadings")
    show_plot("clustering.png", "Clusters in PC space and their dengue incidence")

    if clusters is not None and "cluster" in clusters.columns:
        st.subheader("Cluster profiles")
        profile = (
            clusters.groupby("cluster")
            .agg(
                state_years=("state", "size"),
                avg_temp_f=("avg_temp_f", "mean"),
                avg_precip_inches=("avg_precip_inches", "mean"),
                pct_urban=("pct_urban", "mean"),
                pop_density=("pop_density", "mean"),
                mean_cases=("dengue_cases", "mean"),
                cases_per_100k=("cases_per_100k", "mean"),
                outbreak_rate=("outbreak", "mean"),
            )
            .round(2)
        )
        st.dataframe(profile, use_container_width=True)

        st.subheader("Which cluster is each state in?")
        chosen = st.selectbox("State", sorted(clusters["state"].unique()))
        st.dataframe(
            clusters[clusters["state"] == chosen][
                ["year", "cluster", "dengue_cases", "cases_per_100k", "avg_temp_f", "pct_urban"]
            ].reset_index(drop=True),
            use_container_width=True,
        )
    else:
        st.info("Cluster table not generated yet - run `make analyse`.")

# ── Model performance ────────────────────────────────────────────────────────
elif page_key == "models":
    st.title("Model performance")
    if not results:
        st.info("No model results yet - run `make train`.")
        st.stop()

    st.caption(
        f"{results['n_samples']} state-years · {results['n_features']} features · "
        f"{results['cv']['n_splits']}-fold stratified CV · "
        f"outbreak prevalence {results['prevalence']:.1%}"
    )

    table = pd.DataFrame(results["models"]).T[
        ["roc_auc", "roc_auc_std", "accuracy", "f1", "precision", "recall"]
    ].round(3)
    table.columns = ["ROC-AUC", "AUC sd", "Accuracy", "F1", "Precision", "Recall"]
    st.dataframe(table, use_container_width=True)

    best = results["best_model"]
    st.success(
        f"Best: **{best}** — out-of-fold ROC-AUC "
        f"{results['models'][best]['roc_auc']:.3f}"
    )

    # The ROC figure is square and the importance figure is 16:5, so stacking
    # them beats a two-column split that would shrink the wide one to nothing.
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        show_plot("roc_curves.png", "ROC curves from out-of-fold predictions")
    show_plot("feature_importance.png", "Cross-validated permutation importance")

    st.markdown(
        """
**Reading these numbers**

- ROC curves use `cross_val_predict`, so every probability comes from a fold
  that never saw the row. In-sample curves for a random forest would sit near
  AUC 1.0 and mean nothing.
- Importance is permutation-based: AUC lost when one column is shuffled,
  averaged over held-out folds. That is comparable across all three models,
  whereas `|coef|` and `feature_importances_` are not.
- A baseline that always predicts "no outbreak" scores
  """
        f"{1 - results['prevalence']:.0%} accuracy, which is why AUC and recall "
        "matter more than accuracy here."
    )

# ── Risk predictor ───────────────────────────────────────────────────────────
elif page_key == "predictor":
    st.title("Outbreak risk predictor")
    if not bundle:
        st.info("No trained model found - run `make train`.")
        st.stop()

    st.caption(
        f"Model: {bundle['name']} · out-of-fold AUC {bundle['cv_roc_auc']:.3f} · "
        "enter state conditions to score outbreak risk"
    )

    preset_names = ["Custom"] + sorted(panel["state"].unique())
    preset = st.selectbox("Start from a real state-year", preset_names)
    if preset != "Custom":
        row = panel[(panel["state"] == preset) & (panel["year"] == year)].iloc[0]
        defaults = {column: float(row[column]) for column in FEATURE_COLS}
    else:
        defaults = {column: float(panel[column].median()) for column in FEATURE_COLS}

    left, middle, right = st.columns(3)
    with left:
        temperature = st.slider(
            "Average temperature (F)", 25.0, 80.0, defaults["avg_temp_f"], 0.5
        )
        precipitation = st.slider(
            "Annual precipitation (in)", 5.0, 75.0, defaults["avg_precip_inches"], 0.5
        )
    with middle:
        population = st.number_input(
            "Population", 500_000, 45_000_000,
            int(np.exp(defaults["log_population"])), 100_000,
        )
        income = st.number_input(
            "Median household income ($)", 35_000, 120_000,
            int(np.exp(defaults["log_income"])), 1_000,
        )
    with right:
        urban = st.slider("Percent urban", 25.0, 100.0, defaults["pct_urban"], 0.5)
        density = st.slider(
            "Population density (per sq mi)", 1.0, 1_500.0, defaults["pop_density"], 1.0
        )

    row = pd.DataFrame(
        [
            {
                "avg_temp_f": temperature,
                "avg_precip_inches": precipitation,
                "log_population": np.log(population),
                "log_income": np.log(income),
                "pct_urban": urban,
                "pop_density": density,
            }
        ]
    )[list(FEATURE_COLS)]

    probability = float(bundle["model"].predict_proba(row)[0][1])
    band = "high" if probability > 0.6 else "medium" if probability > 0.35 else "low"
    colour = {"high": "#D55E00", "medium": "#E69F00", "low": "#009E73"}[band]

    st.markdown("---")
    left, right = st.columns([1, 2])
    with left:
        st.metric("Outbreak probability", f"{probability:.1%}")
        st.markdown(
            f"<div style='padding:0.6rem 1rem;border-radius:8px;"
            f"background:{colour};color:white;font-weight:600;text-align:center'>"
            f"{band.upper()} RISK</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Panel prevalence: {bundle['prevalence']:.1%}")
    with right:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                number={"suffix": "%", "font": {"size": 34}},
                gauge={
                    "axis": {"range": [0, 100], "ticksuffix": "%"},
                    "bar": {"color": colour, "thickness": 0.7},
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 35], "color": "#EAF6F0"},
                        {"range": [35, 60], "color": "#FDF3E0"},
                        {"range": [60, 100], "color": "#FBEAE3"},
                    ],
                    # Marks the panel's base rate: anything left of this line is
                    # below the average state-year's risk.
                    "threshold": {
                        "line": {"color": "#4D4D4D", "width": 3},
                        "thickness": 0.85,
                        "value": bundle["prevalence"] * 100,
                    },
                },
            )
        )
        gauge.update_layout(height=230, margin=dict(l=20, r=20, t=10, b=10))
        st.plotly_chart(gauge, use_container_width=True)
        st.caption(
            f"Dark line marks the panel base rate ({bundle['prevalence']:.0%})."
        )

    st.warning(
        "Research demonstration, not a surveillance tool. The model scores a "
        "state-year's *climate and demographic profile* against a 2018-2023 "
        "incidence threshold; it has no access to case reports, importation "
        "pressure, or vector surveillance, which is what actually drives US "
        "dengue. See docs/MODEL_CARD.md for intended use and limitations."
    )
