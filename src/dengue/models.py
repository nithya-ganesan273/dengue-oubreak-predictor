"""
Train and evaluate three outbreak classifiers.

Models: logistic regression (interpretable baseline), random forest, gradient
boosting. All wrapped in a pipeline with ``StandardScaler`` and evaluated with
stratified 5-fold cross-validation.

Two corrections to the earlier version, both of which changed the reported
numbers:

* **ROC curves are now out-of-fold.** They were previously drawn by fitting on
  the full dataset and scoring the same rows, which reported a random forest AUC
  near 1.0 - a picture of memorisation, not skill. Curves now come from
  ``cross_val_predict``, so every probability is from a fold that never saw the
  row.
* **Feature importance is permutation-based and cross-validated.** Comparing a
  logistic regression's ``|coef|`` against a tree's ``feature_importances_`` puts
  three different units on one axis. Permutation importance measures the same
  thing for all three - AUC lost when a column is shuffled - averaged over held
  out folds.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dengue.config import (
    BEST_MODEL_PKL,
    FEATURE_COLS,
    N_SPLITS_DEFAULT,
    PLOTS,
    RANDOM_SEED,
    RESULTS_CSV,
    RESULTS_JSON,
    TARGET,
    ensure_dirs,
)
from dengue.data_loader import load_master
from dengue.plotting import PALETTE, save, style

N_SPLITS = N_SPLITS_DEFAULT
N_PERMUTATIONS = 30

PRETTY = {
    "avg_temp_f": "Avg temperature (F)",
    "avg_precip_inches": "Annual precipitation (in)",
    "log_population": "log(population)",
    "log_income": "log(median income)",
    "pct_urban": "Percent urban",
    "pop_density": "Population density",
}


def build_models() -> dict[str, Pipeline]:
    """The three candidate pipelines, each scaled then classified."""
    # Outbreaks are 25% of the panel. Without class weighting every model
    # optimises accuracy by predicting "no outbreak" almost everywhere: recall
    # sits near 0.29, which is useless for a screening task where the cost of a
    # missed high-incidence state-year far exceeds a false alarm.
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000, class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400, max_depth=6, min_samples_leaf=3,
                        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=200, max_depth=3, learning_rate=0.05,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
    }


def cv_permutation_importance(model: Pipeline, features: pd.DataFrame, target: pd.Series,
                              splitter: StratifiedKFold) -> pd.Series:
    """
    Permutation importance in AUC, averaged across held-out folds.

    Fitting on train and permuting on test keeps the measurement honest: a
    feature the model merely memorised scores no importance here.
    """
    totals = np.zeros(len(FEATURE_COLS))
    for train_index, test_index in splitter.split(features, target):
        fitted = model.fit(features.iloc[train_index], target.iloc[train_index])
        result = permutation_importance(
            fitted, features.iloc[test_index], target.iloc[test_index],
            scoring="roc_auc", n_repeats=N_PERMUTATIONS, random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        totals += result.importances_mean
    return pd.Series(totals / splitter.get_n_splits(), index=list(FEATURE_COLS))


def train_models(*, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Cross-validate all models, write plots and artefacts, return results."""
    ensure_dirs()
    frame = load_master()
    features = frame[list(FEATURE_COLS)]
    target = frame[TARGET]

    def say(message: str) -> None:
        if verbose:
            print(message)

    say(f"Panel: {features.shape[0]} state-years, {features.shape[1]} features")
    say(f"Outbreak prevalence: {target.mean():.1%}\n")

    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    models = build_models()

    results: dict[str, dict[str, float]] = {}
    oof_probabilities: dict[str, np.ndarray] = {}
    importances: dict[str, pd.Series] = {}

    for name, model in models.items():
        say(f"Training {name}")
        scores = cross_validate(
            model, features, target, cv=splitter,
            scoring=["accuracy", "roc_auc", "f1", "precision", "recall"],
        )
        results[name] = {
            "roc_auc": float(scores["test_roc_auc"].mean()),
            "roc_auc_std": float(scores["test_roc_auc"].std()),
            "accuracy": float(scores["test_accuracy"].mean()),
            "accuracy_std": float(scores["test_accuracy"].std()),
            "f1": float(scores["test_f1"].mean()),
            "precision": float(scores["test_precision"].mean()),
            "recall": float(scores["test_recall"].mean()),
        }
        oof_probabilities[name] = cross_val_predict(
            model, features, target, cv=splitter, method="predict_proba"
        )[:, 1]
        importances[name] = cv_permutation_importance(model, features, target, splitter)
        row = results[name]
        say(
            f"  AUC={row['roc_auc']:.3f}+/-{row['roc_auc_std']:.3f}  "
            f"acc={row['accuracy']:.3f}  F1={row['f1']:.3f}  "
            f"precision={row['precision']:.3f}  recall={row['recall']:.3f}"
        )

    table = pd.DataFrame(results).T[
        ["roc_auc", "roc_auc_std", "accuracy", "f1", "precision", "recall"]
    ].round(3)
    say(f"\nModel comparison:\n{table.to_string()}")
    table.to_csv(RESULTS_CSV)

    _plot_roc(target, oof_probabilities)
    say("  wrote outputs/plots/roc_curves.png")
    _plot_importance(importances)
    say("  wrote outputs/plots/feature_importance.png")

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    say(f"\nBest model: {best_name} (out-of-fold AUC={results[best_name]['roc_auc']:.3f})")

    # The saved model is refit on the full panel: cross-validation measured how
    # well the recipe generalises, and the deployed artefact should use all data.
    best = models[best_name].fit(features, target)
    with BEST_MODEL_PKL.open("wb") as handle:
        pickle.dump(
            {
                "model": best,
                "name": best_name,
                "features": list(FEATURE_COLS),
                "cv_roc_auc": results[best_name]["roc_auc"],
                "prevalence": float(target.mean()),
            },
            handle,
        )
    say(f"Wrote {BEST_MODEL_PKL.name}")

    payload = {
        "models": results,
        "best_model": best_name,
        "n_samples": int(len(frame)),
        "n_features": len(FEATURE_COLS),
        "prevalence": float(target.mean()),
        "cv": {"type": "StratifiedKFold", "n_splits": N_SPLITS, "seed": RANDOM_SEED},
        "permutation_importance": {
            name: {feature: float(value) for feature, value in series.items()}
            for name, series in importances.items()
        },
    }
    RESULTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return table, payload


def _plot_roc(target: pd.Series, probabilities: dict[str, np.ndarray]) -> None:
    style()
    figure, axis = plt.subplots(figsize=(7, 6))
    for (name, probability), colour in zip(probabilities.items(), PALETTE, strict=False):
        false_positive, true_positive, _ = roc_curve(target, probability)
        auc = roc_auc_score(target, probability)
        axis.plot(false_positive, true_positive, color=colour, linewidth=2,
                  label=f"{name} (AUC={auc:.3f})")
    axis.plot([0, 1], [0, 1], "--", color="#999999", linewidth=1, label="Chance")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("ROC curves, out-of-fold predictions")
    axis.legend(loc="lower right")
    save(figure, PLOTS / "roc_curves.png")


def _plot_importance(importances: dict[str, pd.Series]) -> None:
    style()
    figure, axes = plt.subplots(1, len(importances), figsize=(16, 5), sharex=True)
    for axis, (name, series) in zip(np.atleast_1d(axes), importances.items(), strict=False):
        ordered = series.sort_values()
        axis.barh(
            [PRETTY.get(i, i) for i in ordered.index], ordered.values,
            color=PALETTE[0], edgecolor="white",
        )
        axis.axvline(0, color="#4D4D4D", linewidth=0.8)
        axis.set_title(name)
        axis.set_xlabel("AUC lost when shuffled")
    figure.suptitle(
        "Permutation importance, averaged over held-out folds", fontsize=13, y=1.02
    )
    save(figure, PLOTS / "feature_importance.png")


if __name__ == "__main__":
    train_models()
