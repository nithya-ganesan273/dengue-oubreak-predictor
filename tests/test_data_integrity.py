"""
Integrity checks on the committed extracts and the merged panel.

These run offline against the CSVs in the repo, so CI verifies the published
data rather than whatever the federal APIs happen to return today.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dengue.config import (
    CDC_CASES_CSV,
    CENSUS_CSV,
    FEATURE_COLS,
    MASTER_CSV,
    NOAA_PRECIP_CSV,
    NOAA_TEMP_CSV,
    OUTBREAK_QUANTILE,
    STATES,
    TARGET,
    YEARS,
)


@pytest.fixture(scope="module")
def master() -> pd.DataFrame:
    if not MASTER_CSV.exists():
        pytest.skip("master panel not built; run `make merge`")
    return pd.read_csv(MASTER_CSV)


def test_raw_extracts_exist():
    for path in (CDC_CASES_CSV, NOAA_TEMP_CSV, NOAA_PRECIP_CSV, CENSUS_CSV):
        assert path.exists(), f"missing raw extract: {path.name}"


def test_panel_is_balanced(master: pd.DataFrame):
    """Every state must appear in every year exactly once."""
    assert len(master) == len(STATES) * len(YEARS)
    counts = master.groupby("state")["year"].nunique()
    assert set(counts.unique()) == {len(YEARS)}
    assert not master.duplicated(["state", "year"]).any()


def test_no_missing_predictors(master: pd.DataFrame):
    """The loader must drop rather than impute; nothing may arrive as NaN."""
    assert master[list(FEATURE_COLS)].notna().all().all()


def test_case_counts_are_plausible(master: pd.DataFrame):
    assert (master["dengue_cases"] >= 0).all()
    # A single state-year above this would mean local epidemic transmission,
    # which has not happened in the 50 states in this window.
    assert master["dengue_cases"].max() < 5000


def test_climate_ranges(master: pd.DataFrame):
    """Guards against a fixed-width parse drifting by a column."""
    assert master["avg_temp_f"].between(10, 90).all()
    assert master["avg_precip_inches"].between(1, 200).all()
    # Alaska is the cold end of the panel and Florida the warm end.
    coldest = master.loc[master["avg_temp_f"].idxmin(), "state"]
    warmest = master.loc[master["avg_temp_f"].idxmax(), "state"]
    assert coldest == "Alaska"
    assert warmest == "Florida"


def test_demographics_are_real_magnitudes(master: pd.DataFrame):
    """Catches placeholder or hand-rounded values sneaking back in."""
    assert master["population"].between(500_000, 45_000_000).all()
    assert master["median_household_income"].between(30_000, 130_000).all()
    assert master["pct_urban"].between(20, 100).all()
    # Fabricated figures tend to be suspiciously round. Real PEP and SAIPE
    # values almost never land on a multiple of 1000.
    round_population = (master["population"] % 1000 == 0).mean()
    assert round_population < 0.1, "population looks rounded, not extracted"


def test_engineered_features_are_consistent(master: pd.DataFrame):
    expected = master["dengue_cases"] / master["population"] * 100_000
    assert np.allclose(master["cases_per_100k"], expected, atol=1e-3)
    assert np.allclose(master["log_income"], np.log(master["median_household_income"]))
    assert np.allclose(master["log_population"], np.log(master["population"]))


def test_outbreak_label_matches_definition(master: pd.DataFrame):
    threshold = master["cases_per_100k"].quantile(OUTBREAK_QUANTILE)
    expected = (master["cases_per_100k"] >= threshold).astype(int)
    assert (master[TARGET] == expected).all()
    # A quartile cutoff should land near 25% prevalence.
    assert 0.2 <= master[TARGET].mean() <= 0.3


def test_known_reference_values(master: pd.DataFrame):
    """
    Spot-check against figures published by the sources themselves.

    Florida's 2022 revised NNDSS dengue total is 925 and Alabama's 2018
    population estimate is 4,891,628. If an upstream schema drifts, these fail
    loudly instead of quietly shifting every downstream number.
    """
    florida = master[(master["state"] == "Florida") & (master["year"] == 2022)].iloc[0]
    assert int(florida["dengue_cases"]) == 925

    alabama = master[(master["state"] == "Alabama") & (master["year"] == 2018)].iloc[0]
    assert int(alabama["population"]) == 4_891_628
    assert int(alabama["median_household_income"]) == 49_881


def test_travel_collapse_is_visible(master: pd.DataFrame):
    """
    2021 must be the trough of the series.

    US dengue is largely travel-associated, so the pandemic travel collapse is
    the strongest signal in the panel. Losing it means the extractor picked
    as-of-year-end counts, or mismatched years to tables.
    """
    national = master.groupby("year")["dengue_cases"].sum()
    assert national.idxmin() == 2021
    assert national[2023] > national[2021] * 5
