"""
features.py
-----------
Feature selection, PCA, and KMeans clustering.
Directly addresses the JD requirements:
  - "Apply PCA and clustering to identify data characteristics"
  - "Characterize and summarize variations in data sources"
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

PROCESSED = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
PLOTS = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'plots')
os.makedirs(PLOTS, exist_ok=True)

FEATURE_COLS = [
    'avg_temp_f',
    'avg_precip_inches',
    'population',
    'median_household_income',
    'pct_urban',
    'log_income',
]

def load_data():
    return pd.read_csv(os.path.join(PROCESSED, 'dengue_master.csv'))

def run_pca(df, n_components=3, save_plot=True):
    """PCA on feature set — returns explained variance and component loadings."""
    X = df[FEATURE_COLS].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=n_components)
    components = pca.fit_transform(X_scaled)

    explained = pca.explained_variance_ratio_
    print(f"\nPCA explained variance:")
    for i, ev in enumerate(explained):
        print(f"  PC{i+1}: {ev:.1%}")
    print(f"  Cumulative (3 PCs): {sum(explained):.1%}")

    # Loadings heatmap
    loadings = pd.DataFrame(
        pca.components_,
        columns=FEATURE_COLS,
        index=[f'PC{i+1}' for i in range(n_components)]
    )
    print(f"\nPC loadings:\n{loadings.round(3)}")

    if save_plot:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Scree plot
        axes[0].bar(range(1, n_components+1), explained, color='steelblue', edgecolor='white')
        axes[0].plot(range(1, n_components+1), np.cumsum(explained), 'ro-', label='Cumulative')
        axes[0].set_xlabel('Principal Component')
        axes[0].set_ylabel('Explained Variance Ratio')
        axes[0].set_title('PCA Scree Plot')
        axes[0].legend()
        axes[0].set_xticks(range(1, n_components+1))

        # Loadings heatmap
        sns.heatmap(loadings, annot=True, fmt='.2f', cmap='RdBu_r',
                    center=0, ax=axes[1], linewidths=0.5)
        axes[1].set_title('PCA Feature Loadings')

        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS, 'pca_analysis.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\nSaved PCA plot → outputs/plots/pca_analysis.png")

    df_pca = df.copy()
    for i in range(n_components):
        df_pca[f'PC{i+1}'] = components[:, i]

    return df_pca, pca, scaler, loadings

def run_clustering(df_pca, n_clusters=4, save_plot=True):
    """KMeans clustering of states based on PCA components."""
    X_pca = df_pca[['PC1', 'PC2', 'PC3']].values

    # Silhouette analysis to validate k
    sil_scores = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_pca)
        sil_scores[k] = silhouette_score(X_pca, labels)
    best_k = max(sil_scores, key=sil_scores.get)
    print(f"\nSilhouette scores: {sil_scores}")
    print(f"Best k: {best_k} (score={sil_scores[best_k]:.3f})")

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_pca['cluster'] = kmeans.fit_predict(X_pca)

    # Cluster profile
    profile = df_pca.groupby('cluster')[FEATURE_COLS + ['dengue_cases','cases_per_100k']].mean().round(2)
    print(f"\nCluster profiles:\n{profile}")

    if save_plot:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0']

        # Scatter PC1 vs PC2, colored by cluster
        for c in range(n_clusters):
            mask = df_pca['cluster'] == c
            axes[0].scatter(df_pca.loc[mask, 'PC1'], df_pca.loc[mask, 'PC2'],
                           label=f'Cluster {c}', color=colors[c], alpha=0.6, s=40)
        axes[0].set_xlabel('PC1')
        axes[0].set_ylabel('PC2')
        axes[0].set_title('State Clusters (PC1 vs PC2)')
        axes[0].legend()

        # Mean dengue cases by cluster
        cluster_dengue = df_pca.groupby('cluster')['dengue_cases'].mean()
        axes[1].bar(cluster_dengue.index, cluster_dengue.values,
                   color=[colors[i] for i in cluster_dengue.index], edgecolor='white')
        axes[1].set_xlabel('Cluster')
        axes[1].set_ylabel('Mean Dengue Cases')
        axes[1].set_title('Mean Dengue Cases by Cluster')

        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS, 'clustering.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved clustering plot → outputs/plots/clustering.png")

    return df_pca, kmeans

def run_eda(df, save_plot=True):
    """Exploratory analysis — correlation matrix and case distribution."""
    if save_plot:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Correlation heatmap
        corr_cols = FEATURE_COLS + ['dengue_cases', 'cases_per_100k']
        corr = df[corr_cols].corr()
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, ax=axes[0], linewidths=0.5)
        axes[0].set_title('Feature Correlation Matrix')

        # Cases over time by state (top 10 states)
        top_states = df.groupby('state')['dengue_cases'].sum().nlargest(10).index
        df_top = df[df['state'].isin(top_states)]
        for state in top_states:
            sub = df_top[df_top['state'] == state]
            axes[1].plot(sub['year'], sub['dengue_cases'], marker='o', label=state, linewidth=1.5)
        axes[1].set_xlabel('Year')
        axes[1].set_ylabel('Dengue Cases')
        axes[1].set_title('Top 10 States: Dengue Cases Over Time')
        axes[1].legend(fontsize=7)

        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS, 'eda.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved EDA plot → outputs/plots/eda.png")

if __name__ == '__main__':
    df = load_data()
    run_eda(df)
    df_pca, pca, scaler, loadings = run_pca(df)
    df_final, kmeans = run_clustering(df_pca)
    df_final.to_csv(os.path.join(PROCESSED, 'dengue_with_clusters.csv'), index=False)
    print("\nSaved dengue_with_clusters.csv")
