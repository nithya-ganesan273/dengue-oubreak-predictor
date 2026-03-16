"""
app.py — Dengue Outbreak Risk Dashboard
Run with: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle, json, os
import matplotlib.pyplot as plt
import seaborn as sns

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dengue Outbreak Risk Dashboard",
    page_icon="🦟",
    layout="wide"
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(BASE, 'data', 'processed')
MODELS_DIR = os.path.join(BASE, 'outputs', 'models')
PLOTS = os.path.join(BASE, 'outputs', 'plots')

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(PROCESSED, 'dengue_master.csv'))
    return df

@st.cache_resource
def load_model():
    with open(os.path.join(MODELS_DIR, 'best_model.pkl'), 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_results():
    with open(os.path.join(MODELS_DIR, 'all_results.json')) as f:
        return json.load(f)

df = load_data()
model_bundle = load_model()
results = load_results()

FEATURE_COLS = [
    'avg_temp_f', 'avg_precip_inches', 'population',
    'median_household_income', 'pct_urban', 'log_income'
]

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🦟 Dengue Risk Dashboard")
st.sidebar.markdown("**CDC/NNDSS Data · 2018–2023**")
page = st.sidebar.radio("Navigate", [
    "Overview Map",
    "EDA & Trends",
    "PCA & Clustering",
    "Model Performance",
    "Risk Predictor"
])

year_filter = st.sidebar.selectbox("Year", sorted(df['year'].unique(), reverse=True))

# ── Page 1: Overview Map ──────────────────────────────────────────────────────
if page == "Overview Map":
    st.title("🗺️ Dengue Cases by State")
    st.markdown(f"Showing **{year_filter}** data from CDC NNDSS surveillance.")

    df_year = df[df['year'] == year_filter].copy()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Cases (US)", int(df_year['dengue_cases'].sum()))
    col2.metric("States with ≥5 cases", int((df_year['dengue_cases'] >= 5).sum()))
    col3.metric("Highest State", df_year.loc[df_year['dengue_cases'].idxmax(), 'state'])

    # Bar chart of top states
    top = df_year.nlargest(15, 'dengue_cases')[['state', 'dengue_cases', 'cases_per_100k', 'outbreak']]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#d32f2f' if o else '#1976D2' for o in top['outbreak']]
    axes[0].barh(top['state'], top['dengue_cases'], color=colors)
    axes[0].set_xlabel('Dengue Cases')
    axes[0].set_title(f'Top 15 States by Case Count ({year_filter})')
    axes[0].invert_yaxis()

    axes[1].barh(top['state'], top['cases_per_100k'], color=colors)
    axes[1].set_xlabel('Cases per 100k Population')
    axes[1].set_title(f'Cases per 100k ({year_filter})')
    axes[1].invert_yaxis()

    st.pyplot(fig)
    plt.close()

    st.markdown("🔴 Red = classified as **outbreak** | 🔵 Blue = below outbreak threshold")

    st.subheader("Full State Table")
    st.dataframe(
        df_year[['state', 'dengue_cases', 'cases_per_100k', 'avg_temp_f',
                 'avg_precip_inches', 'outbreak']]
        .sort_values('dengue_cases', ascending=False)
        .reset_index(drop=True),
        use_container_width=True
    )

# ── Page 2: EDA & Trends ──────────────────────────────────────────────────────
elif page == "EDA & Trends":
    st.title("📊 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Dengue Trends Over Time (Top 8 States)")
        top_states = df.groupby('state')['dengue_cases'].sum().nlargest(8).index
        fig, ax = plt.subplots(figsize=(7, 4))
        for state in top_states:
            sub = df[df['state'] == state]
            ax.plot(sub['year'], sub['dengue_cases'], marker='o', label=state, linewidth=2)
        ax.set_xlabel('Year')
        ax.set_ylabel('Cases')
        ax.legend(fontsize=7)
        ax.set_title('Dengue Cases Over Time')
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Feature Correlation Matrix")
        corr_cols = FEATURE_COLS + ['dengue_cases', 'cases_per_100k']
        corr = df[corr_cols].corr()
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, ax=ax, linewidths=0.5, annot_kws={'size': 8})
        ax.set_title('Feature Correlations')
        st.pyplot(fig)
        plt.close()

    st.subheader("Temperature vs Dengue Cases")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].scatter(df['avg_temp_f'], df['dengue_cases'],
                    c=df['outbreak'], cmap='RdYlGn_r', alpha=0.5, s=30)
    axes[0].set_xlabel('Average Temperature (°F)')
    axes[0].set_ylabel('Dengue Cases')
    axes[0].set_title('Temperature vs Cases')

    axes[1].scatter(df['avg_precip_inches'], df['dengue_cases'],
                    c=df['outbreak'], cmap='RdYlGn_r', alpha=0.5, s=30)
    axes[1].set_xlabel('Average Precipitation (inches)')
    axes[1].set_ylabel('Dengue Cases')
    axes[1].set_title('Precipitation vs Cases')
    st.pyplot(fig)
    plt.close()

# ── Page 3: PCA & Clustering ──────────────────────────────────────────────────
elif page == "PCA & Clustering":
    st.title("🔬 PCA & State Clustering")
    st.markdown("""
    **Principal Component Analysis** reduces the 6 features into 3 orthogonal components
    capturing **89.4%** of total variance. **KMeans (k=4)** then groups states by risk profile.
    
    This directly mirrors the CFA internship requirement: *"Apply PCA and clustering to identify data characteristics."*
    """)

    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists(os.path.join(PLOTS, 'pca_analysis.png')):
            st.image(os.path.join(PLOTS, 'pca_analysis.png'), caption='PCA Analysis')
    with col2:
        if os.path.exists(os.path.join(PLOTS, 'clustering.png')):
            st.image(os.path.join(PLOTS, 'clustering.png'), caption='State Clusters')

    st.subheader("PC Loadings Interpretation")
    st.markdown("""
    | Component | Dominant Features | Interpretation |
    |-----------|-------------------|----------------|
    | **PC1** (43.2%) | Urbanization, log income | Socioeconomic/urban gradient |
    | **PC2** (30.1%) | Temperature, precipitation | Climate gradient |
    | **PC3** (16.0%) | Precipitation | Rainfall variation |
    
    **Cluster 3** (warm, large-population states) has the highest mean dengue burden (202 cases).
    """)

# ── Page 4: Model Performance ─────────────────────────────────────────────────
elif page == "Model Performance":
    st.title("🤖 ML Model Performance")
    st.markdown("5-fold stratified cross-validation on 300 state-year observations.")

    results_df = pd.DataFrame(results).T
    results_df = results_df[['accuracy', 'roc_auc', 'f1']].round(3)
    results_df.columns = ['Accuracy', 'ROC-AUC', 'F1 Score']

    st.subheader("Model Comparison")
    st.dataframe(results_df, use_container_width=True)

    best = results_df['ROC-AUC'].idxmax()
    st.success(f"✅ Best model: **{best}** with ROC-AUC = {results_df.loc[best, 'ROC-AUC']:.3f}")

    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists(os.path.join(PLOTS, 'roc_curves.png')):
            st.image(os.path.join(PLOTS, 'roc_curves.png'), caption='ROC Curves')
    with col2:
        if os.path.exists(os.path.join(PLOTS, 'feature_importance.png')):
            st.image(os.path.join(PLOTS, 'feature_importance.png'), caption='Feature Importance')

    st.subheader("Methodology Notes")
    st.markdown("""
    - **Logistic Regression**: Baseline model; coefficients directly interpretable as log-odds
    - **Random Forest**: Ensemble of 200 decision trees; captures non-linear interactions
    - **Gradient Boosting**: Sequential boosting; strong performance on tabular data
    - **Target variable**: Binary outbreak indicator (top quartile of cases/100k OR ≥5 absolute cases)
    - **Features**: Temperature, precipitation, population, income, urbanization
    """)

# ── Page 5: Risk Predictor ────────────────────────────────────────────────────
elif page == "Risk Predictor":
    st.title("⚠️ Outbreak Risk Predictor")
    st.markdown(f"Using: **{model_bundle['name']}** — enter state conditions to predict outbreak risk.")

    col1, col2, col3 = st.columns(3)
    with col1:
        temp = st.slider("Average Temperature (°F)", 28.0, 76.0, 60.0, 0.5)
        precip = st.slider("Annual Precipitation (inches)", 9.0, 65.0, 40.0, 0.5)
    with col2:
        population = st.number_input("State Population", 500_000, 40_000_000, 5_000_000, 100_000)
        income = st.number_input("Median Household Income ($)", 40_000, 100_000, 65_000, 1000)
    with col3:
        urban = st.slider("Urban Population (%)", 30.0, 100.0, 75.0, 1.0)

    log_inc = np.log(income)
    X_pred = pd.DataFrame([[temp, precip, population, income, urban, log_inc]],
                           columns=FEATURE_COLS)

    model = model_bundle['model']
    prob = model.predict_proba(X_pred)[0][1]
    pred = model.predict(X_pred)[0]

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        color = "🔴" if prob > 0.6 else "🟡" if prob > 0.4 else "🟢"
        st.metric("Outbreak Probability", f"{prob:.1%}", delta=f"{color}")
        st.metric("Prediction", "OUTBREAK RISK" if pred else "LOW RISK")
    with col_b:
        # Mini gauge chart
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.barh(['Risk'], [prob], color='#d32f2f' if prob > 0.6 else '#ff9800' if prob > 0.4 else '#4caf50')
        ax.barh(['Risk'], [1 - prob], left=prob, color='#e0e0e0')
        ax.set_xlim(0, 1)
        ax.set_xlabel('Probability')
        ax.set_title(f'Outbreak Risk: {prob:.1%}')
        ax.axvline(0.5, color='black', linestyle='--', alpha=0.5)
        st.pyplot(fig)
        plt.close()

    st.info("""
    **How to interpret**: The model predicts outbreak risk based on climate and demographic features.
    States with warm temperatures, high population density, and urban corridors show elevated risk.
    This model is for research purposes — actual outbreak surveillance requires real-time case reporting.
    """)

# ── Footer ────────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown("""
**Data Sources**
- CDC NNDSS Annual Tables (2018–2023)
- NOAA Climate at a Glance
- US Census ACS

**Methods**
- PCA · KMeans Clustering
- Logistic Regression · Random Forest · Gradient Boosting
""")
