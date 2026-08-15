"""
Exploratory analysis, PCA and KMeans clustering of state risk profiles.

Writes ``outputs/plots/{eda,pca_analysis,clustering}.png`` and
``data/processed/dengue_with_clusters.csv``.

The number of clusters is **chosen by silhouette score**, not hard-coded: the
previous version printed a silhouette scan and then fitted k=4 regardless of
what the scan said.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from dengue.config import (
    CLUSTERS_CSV,
    FEATURE_COLS,
    PLOTS,
    RANDOM_SEED,
    ensure_dirs,
)
from dengue.data_loader import load_master
from dengue.plotting import PALETTE, save, style

N_COMPONENTS = 3
K_RANGE = range(2, 8)

PRETTY = {
    "avg_temp_f": "Avg temperature (F)",
    "avg_precip_inches": "Annual precipitation (in)",
    "log_population": "log(population)",
    "log_income": "log(median income)",
    "pct_urban": "Percent urban",
    "pop_density": "Population density",
    "dengue_cases": "Dengue cases",
    "cases_per_100k": "Cases per 100k",
}


def run_eda(frame: pd.DataFrame) -> None:
    """Correlation structure and the national time trend."""
    style()
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    columns = list(FEATURE_COLS) + ["dengue_cases", "cases_per_100k"]
    correlation = frame[columns].corr()
    labels = [PRETTY.get(c, c) for c in columns]
    image = axes[0].imshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    axes[0].set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = correlation.iloc[i, j]
            axes[0].text(
                j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(value) > 0.55 else "#1a1a1a",
            )
    axes[0].set_title("Feature correlations")
    figure.colorbar(image, ax=axes[0], fraction=0.046)

    national = frame.groupby("year")["dengue_cases"].sum()
    axes[1].plot(national.index, national.values, marker="o", linewidth=2.5,
                 color=PALETTE[0])
    axes[1].fill_between(national.index, national.values, alpha=0.15, color=PALETTE[0])
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Reported dengue cases")
    axes[1].set_title("US dengue cases, 50-state total")
    for year, value in national.items():
        axes[1].annotate(f"{value:,}", (year, value), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=8)
    axes[1].set_ylim(0, national.max() * 1.18)

    save(figure, PLOTS / "eda.png")
    print("  wrote outputs/plots/eda.png")


def run_pca(frame: pd.DataFrame) -> tuple[pd.DataFrame, PCA, StandardScaler, pd.DataFrame]:
    """Standardise, decompose, and plot the scree and loadings."""
    features = frame[list(FEATURE_COLS)]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    pca = PCA(n_components=N_COMPONENTS, random_state=RANDOM_SEED)
    scores = pca.fit_transform(scaled)
    explained = pca.explained_variance_ratio_

    print("  explained variance:")
    for index, ratio in enumerate(explained, start=1):
        print(f"    PC{index}: {ratio:.1%}")
    print(f"    cumulative ({N_COMPONENTS} PCs): {explained.sum():.1%}")

    loadings = pd.DataFrame(
        pca.components_,
        columns=list(FEATURE_COLS),
        index=[f"PC{i}" for i in range(1, N_COMPONENTS + 1)],
    )

    style()
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    positions = range(1, N_COMPONENTS + 1)
    axes[0].bar(positions, explained, color=PALETTE[0], edgecolor="white")
    axes[0].plot(positions, np.cumsum(explained), "o-", color=PALETTE[3],
                 label="Cumulative")
    axes[0].set_xticks(list(positions))
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Explained variance ratio")
    axes[0].set_title("PCA scree plot")
    axes[0].legend()

    image = axes[1].imshow(loadings, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    axes[1].set_xticks(
        range(len(FEATURE_COLS)),
        [PRETTY.get(c, c) for c in FEATURE_COLS], rotation=45, ha="right", fontsize=8,
    )
    axes[1].set_yticks(range(N_COMPONENTS), loadings.index)
    for i in range(N_COMPONENTS):
        for j in range(len(FEATURE_COLS)):
            value = loadings.iloc[i, j]
            axes[1].text(
                j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(value) > 0.55 else "#1a1a1a",
            )
    axes[1].set_title("PCA feature loadings")
    figure.colorbar(image, ax=axes[1], fraction=0.046)

    save(figure, PLOTS / "pca_analysis.png")
    print("  wrote outputs/plots/pca_analysis.png")

    enriched = frame.copy()
    for index in range(N_COMPONENTS):
        enriched[f"PC{index + 1}"] = scores[:, index]
    return enriched, pca, scaler, loadings


def choose_k(scores: np.ndarray) -> tuple[int, dict[int, float]]:
    """Pick the cluster count with the best silhouette score."""
    silhouettes = {}
    for k in K_RANGE:
        labels = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10).fit_predict(scores)
        silhouettes[k] = float(silhouette_score(scores, labels))
    best = max(silhouettes, key=silhouettes.get)
    return best, silhouettes


def run_clustering(frame: pd.DataFrame) -> tuple[pd.DataFrame, KMeans, int]:
    """Cluster state-years in PC space and plot the result."""
    component_cols = [f"PC{i}" for i in range(1, N_COMPONENTS + 1)]
    scores = frame[component_cols].to_numpy()

    k, silhouettes = choose_k(scores)
    print("  silhouette by k: " + ", ".join(f"k={k_}:{v:.3f}" for k_, v in silhouettes.items()))
    print(f"  selected k={k} (silhouette={silhouettes[k]:.3f})")

    kmeans = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
    labelled = frame.copy()
    labelled["cluster"] = kmeans.fit_predict(scores)

    profile = (
        labelled.groupby("cluster")
        .agg(
            state_years=("state", "size"),
            mean_temp=("avg_temp_f", "mean"),
            mean_precip=("avg_precip_inches", "mean"),
            mean_pct_urban=("pct_urban", "mean"),
            mean_density=("pop_density", "mean"),
            mean_cases=("dengue_cases", "mean"),
            mean_incidence=("cases_per_100k", "mean"),
            outbreak_rate=("outbreak", "mean"),
        )
        .round(2)
    )
    print(f"\n  cluster profiles:\n{profile.to_string()}")

    style()
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    for cluster in range(k):
        mask = labelled["cluster"] == cluster
        axes[0].scatter(
            labelled.loc[mask, "PC1"], labelled.loc[mask, "PC2"],
            label=f"Cluster {cluster}", color=PALETTE[cluster % len(PALETTE)],
            alpha=0.75, s=42, edgecolor="white", linewidth=0.5,
        )
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].set_title(f"State-year clusters in PC space (k={k})")
    axes[0].legend(frameon=False)

    incidence = labelled.groupby("cluster")["cases_per_100k"].mean()
    axes[1].bar(
        incidence.index, incidence.values,
        color=[PALETTE[i % len(PALETTE)] for i in incidence.index], edgecolor="white",
    )
    axes[1].set_xticks(list(incidence.index))
    axes[1].set_xlabel("Cluster")
    axes[1].set_ylabel("Mean cases per 100k")
    axes[1].set_title("Dengue incidence by cluster")
    for cluster, value in incidence.items():
        axes[1].annotate(f"{value:.2f}", (cluster, value), textcoords="offset points",
                         xytext=(0, 5), ha="center", fontsize=9)

    save(figure, PLOTS / "clustering.png")
    print("  wrote outputs/plots/clustering.png")
    return labelled, kmeans, k


def run() -> pd.DataFrame:
    ensure_dirs()
    frame = load_master()
    print("Exploratory analysis")
    run_eda(frame)
    print("PCA")
    enriched, _pca, _scaler, _loadings = run_pca(frame)
    print("Clustering")
    labelled, _kmeans, _k = run_clustering(enriched)
    labelled.to_csv(CLUSTERS_CSV, index=False)
    print(f"\nWrote {CLUSTERS_CSV.name}")
    return labelled


if __name__ == "__main__":
    run()
