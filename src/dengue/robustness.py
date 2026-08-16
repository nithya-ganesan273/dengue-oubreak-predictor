"""
Robustness checks that test the evaluation itself rather than the models.

The headline metrics come from ``StratifiedKFold`` with shuffling, which means
Florida 2019 can sit in the training fold while Florida 2020 is scored. Two of
the six features (``pct_urban``, and the ``land_sq_mi`` behind ``pop_density``)
are literally constant within a state, and income and population move slowly, so
a model could in principle learn "this row is Florida" and recover a persistent
label instead of learning anything about risk. That would make the reported AUC
meaningless.

This module answers the objection with a measurement rather than an argument:
refit every model under ``StratifiedGroupKFold`` grouped by state, so no state
appears in both train and test, and compare.

Run via ``python -m dengue.robustness`` or ``make robustness``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from dengue.config import (
    FEATURE_COLS,
    MODELS,
    N_SPLITS_DEFAULT,
    RANDOM_SEED,
    TARGET,
    ensure_dirs,
)
from dengue.data_loader import load_master
from dengue.models import build_models

CV_ROBUSTNESS_CSV = MODELS / "cv_robustness.csv"


def _mean_auc(model, features: pd.DataFrame, target: pd.Series, splits) -> float:
    scores = []
    for train_index, test_index in splits:
        fitted = model.fit(features.iloc[train_index], target.iloc[train_index])
        probability = fitted.predict_proba(features.iloc[test_index])[:, 1]
        scores.append(roc_auc_score(target.iloc[test_index], probability))
    return float(np.mean(scores))


def label_persistence(frame: pd.DataFrame) -> dict[str, float]:
    """
    How much of the outbreak label is explained by state identity alone.

    If most states were always-positive or always-negative, grouped folds would
    be essential and the random-fold estimate would be inflated. The share of
    label variance lying *between* states quantifies that exposure directly.
    """
    per_state = frame.groupby("state")[TARGET].mean()
    target = frame[TARGET]
    between = sum(
        (group[TARGET].mean() - target.mean()) ** 2 * len(group)
        for _, group in frame.groupby("state")
    )
    total = target.var(ddof=0) * len(target)
    return {
        "states_always_negative": int((per_state == 0).sum()),
        "states_always_positive": int((per_state == 1).sum()),
        "states_mixed": int(((per_state > 0) & (per_state < 1)).sum()),
        "between_state_variance_share": float(between / total),
    }


def compare_cv_schemes(*, verbose: bool = True) -> pd.DataFrame:
    """Score every model under random and state-grouped folds."""
    ensure_dirs()
    frame = load_master().reset_index(drop=True)
    features = frame[list(FEATURE_COLS)]
    target = frame[TARGET]
    groups = frame["state"].to_numpy()

    random_splits = list(
        StratifiedKFold(N_SPLITS_DEFAULT, shuffle=True, random_state=RANDOM_SEED).split(
            features, target
        )
    )
    grouped_splits = list(
        StratifiedGroupKFold(
            N_SPLITS_DEFAULT, shuffle=True, random_state=RANDOM_SEED
        ).split(features, target, groups)
    )

    shared = max(
        len(set(groups[train]) & set(groups[test])) for train, test in grouped_splits
    )
    if shared:
        raise RuntimeError(
            f"grouped folds leak {shared} states between train and test; "
            "the comparison would be meaningless"
        )

    rows = []
    for name, model in build_models().items():
        random_auc = _mean_auc(model, features, target, random_splits)
        grouped_auc = _mean_auc(model, features, target, grouped_splits)
        rows.append(
            {
                "model": name,
                "auc_random_folds": round(random_auc, 4),
                "auc_grouped_by_state": round(grouped_auc, 4),
                "difference": round(grouped_auc - random_auc, 4),
            }
        )

    table = pd.DataFrame(rows)
    persistence = label_persistence(frame)

    if verbose:
        print("Cross-validation robustness: random folds vs folds grouped by state")
        print(table.to_string(index=False))
        print("\nLabel persistence within states:")
        for key, value in persistence.items():
            print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")
        worst = table["difference"].min()
        print(
            f"\nLargest AUC change from removing state overlap: {worst:+.4f}"
            "\nA small change means the models are not recovering state identity."
        )

    for key, value in persistence.items():
        table[key] = value
    table.to_csv(CV_ROBUSTNESS_CSV, index=False)
    if verbose:
        print(f"\nWrote {CV_ROBUSTNESS_CSV.name}")
    return table


if __name__ == "__main__":
    compare_cv_schemes()
