"""
models.py
---------
Trains and evaluates three models:
  1. Logistic Regression (baseline — satisfies JD "regression analyses")
  2. Random Forest
  3. Gradient Boosting (sklearn — satisfies JD "ML methods")

Outputs: model comparison table, feature importance plots, ROC curves.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os, json, pickle
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, classification_report,
                              RocCurveDisplay, confusion_matrix)
from sklearn.pipeline import Pipeline

PROCESSED = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
PLOTS = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'plots')
MODELS = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'models')
os.makedirs(PLOTS, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

FEATURE_COLS = [
    'avg_temp_f',
    'avg_precip_inches',
    'population',
    'median_household_income',
    'pct_urban',
    'log_income',
]
TARGET = 'outbreak'

def load_data():
    return pd.read_csv(os.path.join(PROCESSED, 'dengue_master.csv'))

def train_models():
    df = load_data()
    X = df[FEATURE_COLS]
    y = df[TARGET]

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class balance — outbreak=1: {y.mean():.1%}\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        'Logistic Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        'Random Forest': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(n_estimators=200, max_depth=6,
                                           random_state=42, n_jobs=-1))
        ]),
        'Gradient Boosting': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                               learning_rate=0.05, random_state=42))
        ])
    }

    results = {}
    trained = {}

    for name, model in models.items():
        print(f"Training: {name}")
        scores = cross_validate(
            model, X, y, cv=cv,
            scoring=['accuracy', 'roc_auc', 'f1'],
            return_train_score=False
        )
        results[name] = {
            'accuracy': scores['test_accuracy'].mean(),
            'roc_auc':  scores['test_roc_auc'].mean(),
            'f1':       scores['test_f1'].mean(),
            'acc_std':  scores['test_accuracy'].std(),
            'auc_std':  scores['test_roc_auc'].std(),
        }
        # Fit on full data for dashboard use
        model.fit(X, y)
        trained[name] = model
        print(f"  AUC={results[name]['roc_auc']:.3f}  Acc={results[name]['accuracy']:.3f}  F1={results[name]['f1']:.3f}")

    # Results table
    results_df = pd.DataFrame(results).T.round(3)
    print(f"\nModel comparison:\n{results_df}")
    results_df.to_csv(os.path.join(MODELS, 'model_results.csv'))

    # Feature importances
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    model_names = list(models.keys())

    for ax, name in zip(axes, model_names):
        clf = trained[name].named_steps['clf']
        if hasattr(clf, 'feature_importances_'):
            importances = clf.feature_importances_
        elif hasattr(clf, 'coef_'):
            importances = np.abs(clf.coef_[0])
        else:
            importances = np.zeros(len(FEATURE_COLS))

        feat_imp = pd.Series(importances, index=FEATURE_COLS).sort_values(ascending=True)
        feat_imp.plot(kind='barh', ax=ax, color='steelblue')
        ax.set_title(f'{name}\nFeature Importance')
        ax.set_xlabel('Importance')

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, 'feature_importance.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved feature importance → outputs/plots/feature_importance.png")

    # ROC curves (on full data fit — for display purposes)
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ['#2196F3', '#FF5722', '#4CAF50']
    for (name, model), color in zip(trained.items(), colors):
        y_prob = model.predict_proba(X)[:, 1]
        auc = roc_auc_score(y, y_prob)
        RocCurveDisplay.from_predictions(y, y_prob, name=f'{name} (AUC={auc:.3f})',
                                          ax=ax, color=color)
    ax.set_title('ROC Curves — All Models')
    ax.plot([0,1],[0,1],'k--',alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, 'roc_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved ROC curves → outputs/plots/roc_curves.png")

    # Save best model
    best_name = max(results, key=lambda k: results[k]['roc_auc'])
    print(f"\nBest model: {best_name} (AUC={results[best_name]['roc_auc']:.3f})")
    with open(os.path.join(MODELS, 'best_model.pkl'), 'wb') as f:
        pickle.dump({'model': trained[best_name], 'name': best_name,
                     'features': FEATURE_COLS}, f)
    print(f"Saved best model → outputs/models/best_model.pkl")

    # Save all results for dashboard
    with open(os.path.join(MODELS, 'all_results.json'), 'w') as f:
        json.dump({k: {m: float(v) for m, v in vals.items()}
                   for k, vals in results.items()}, f, indent=2)

    return trained, results_df

if __name__ == '__main__':
    train_models()
