"""
Merge the four raw extracts into one analysis-ready panel.

Produces ``data/processed/dengue_master.csv``: one row per state-year with case
counts, climate, demographics, engineered features and the outbreak label.

Two deliberate departures from a naive merge:

* **No blanket fillna(0).** A missing temperature is not 0 degrees F and a
  missing income is not $0. Joins are validated and any state-year missing a
  predictor is dropped loudly rather than imputed silently. Only *case counts*
  are filled with zero, and only because absence from an NNDSS table genuinely
  means "no cases reported".
* **Raw income is dropped in favour of log income.** The two correlate at
  r = 0.995; carrying both double-weights income in PCA and makes linear
  coefficients uninterpretable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dengue.config import (
    CDC_CASES_CSV,
    CENSUS_CSV,
    FEATURE_COLS,
    MASTER_CSV,
    NOAA_PRECIP_CSV,
    NOAA_TEMP_CSV,
    OUTBREAK_QUANTILE,
    STATES,
    YEARS,
    ensure_dirs,
)

KEYS = ["state", "year"]


def _require(path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{label} missing at {path}\n"
            "Run `make data` (or `python -m dengue.extract`) to build the raw extracts."
        )
    return pd.read_csv(path)


def load_raw() -> dict[str, pd.DataFrame]:
    """Load the four raw extracts."""
    return {
        "cases": _require(CDC_CASES_CSV, "CDC dengue cases"),
        "temperature": _require(NOAA_TEMP_CSV, "NOAA temperature"),
        "precipitation": _require(NOAA_PRECIP_CSV, "NOAA precipitation"),
        "demographics": _require(CENSUS_CSV, "Census demographics"),
    }


def build_master(*, verbose: bool = True) -> pd.DataFrame:
    """Merge, engineer features, label outbreaks and write the master table."""
    ensure_dirs()
    raw = load_raw()

    def say(message: str) -> None:
        if verbose:
            print(message)

    say("Loading raw extracts...")
    for name, frame in raw.items():
        say(f"  {name:14s} {frame.shape}")

    # Start from the full state-year grid so a state absent from a CDC table
    # becomes an explicit zero rather than a silently missing row.
    grid = pd.DataFrame([{"state": s, "year": y} for y in YEARS for s in STATES])

    frame = grid.merge(raw["cases"], on=KEYS, how="left")
    missing_cases = int(frame["dengue_cases"].isna().sum())
    frame["dengue_cases"] = frame["dengue_cases"].fillna(0).astype("int64")
    if missing_cases:
        say(f"  {missing_cases} state-years absent from NNDSS tables -> 0 cases")

    for key in ("temperature", "precipitation", "demographics"):
        frame = frame.merge(raw[key], on=KEYS, how="left", validate="one_to_one")

    # Predictors must never be imputed. Drop and report instead.
    predictor_cols = [
        "avg_temp_f", "avg_precip_inches", "population",
        "median_household_income", "pct_urban", "land_sq_mi", "pop_density",
    ]
    incomplete = frame[frame[predictor_cols].isna().any(axis=1)]
    if not incomplete.empty:
        pairs = ", ".join(
            f"{r.state} {r.year}" for r in incomplete.itertuples(index=False)
        )
        say(f"  dropped {len(incomplete)} state-years missing predictors: {pairs}")
        frame = frame.drop(index=incomplete.index).reset_index(drop=True)

    # ── Feature engineering ──────────────────────────────────────────────────
    frame["cases_per_100k"] = (
        frame["dengue_cases"] / frame["population"] * 100_000
    ).round(4)
    # Population and income are heavily right-skewed across states (California
    # is ~68x Wyoming); logging them keeps a handful of large states from
    # dominating the scaled feature space.
    frame["log_population"] = np.log(frame["population"])
    frame["log_income"] = np.log(frame["median_household_income"])

    # ── Outbreak label ───────────────────────────────────────────────────────
    # A state-year is positive if its incidence per 100k reaches the panel's
    # 75th percentile. The original version OR'd in ">= 5 absolute cases", which
    # pushed prevalence to 48% and made the label track raw population more than
    # risk. See docs/METHODS.md.
    threshold = frame["cases_per_100k"].quantile(OUTBREAK_QUANTILE)
    frame["outbreak"] = (frame["cases_per_100k"] >= threshold).astype("int64")

    frame = frame.sort_values(KEYS, ignore_index=True)

    say(f"\nMaster panel: {frame.shape[0]} state-years x {frame.shape[1]} columns")
    say(f"Outbreak threshold: {threshold:.4f} cases per 100k")
    say(f"Outbreak prevalence: {frame['outbreak'].mean():.1%}")
    say(f"Cases by year: {frame.groupby('year')['dengue_cases'].sum().to_dict()}")

    missing_features = [c for c in FEATURE_COLS if c not in frame.columns]
    if missing_features:
        raise RuntimeError(f"configured features absent from master: {missing_features}")

    frame.to_csv(MASTER_CSV, index=False)
    say(f"\nWrote {MASTER_CSV.relative_to(MASTER_CSV.parents[2])}")
    return frame


def load_master() -> pd.DataFrame:
    """Read the merged panel, with a useful error if it has not been built."""
    return _require(MASTER_CSV, "master panel")


if __name__ == "__main__":
    build_master()
