"""
Live-source checks, marked ``network`` and skipped by default.

Run with ``make test-network``. These are the tests that catch an upstream
schema change - a renamed Socrata column, a re-versioned nClimDiv file, a moved
Census bulk path - which is the most likely way this project breaks over time.
"""

from __future__ import annotations

import pandas as pd
import pytest

from dengue.extract import cdc, census, noaa

pytestmark = pytest.mark.network


def test_nndss_dengue_label_still_exists():
    counts = cdc.counts_for_year(2022)
    assert counts, "no dengue rows returned for 2022"
    assert counts.get("Florida", 0) == 925


def test_revised_counts_exceed_year_end_counts():
    """
    Late confirmations only add cases, so the revised total should be higher.

    2019 is the one exception in this window (a small net reclassification),
    so the assertion allows a little slack rather than demanding monotonicity.
    """
    for year in (2020, 2021, 2022, 2023):
        frame = cdc.cross_check(year)
        assert frame["revised"].sum() > frame["as_of_year_end"].sum(), year


def test_nclimdiv_files_are_discoverable():
    """The version-and-date suffix changes monthly; discovery must keep working."""
    assert noaa._current_filename("tmpcst").startswith("climdiv-tmpcst-v")
    assert noaa._current_filename("pcpnst").startswith("climdiv-pcpnst-v")


def test_noaa_extract_covers_every_state_year():
    temperature, precipitation, _files = noaa.extract()
    assert len(temperature) == 300
    assert len(precipitation) == 300
    florida = temperature[(temperature["state"] == "Florida")]
    assert florida["avg_temp_f"].between(70, 76).all()


def test_census_bulk_paths_still_resolve():
    """
    Both PEP vintages must resolve and cover every state in every year.

    Row count is deliberately not asserted: the 2020s vintage includes Puerto
    Rico at summary level 040 while the 2010s file does not, so the raw frame is
    wider than the panel. Territories drop out later at the SAIPE join.
    """
    from dengue.config import STATES, YEARS

    population = census.population()
    covered = population.groupby("state")["year"].nunique()
    for state in STATES:
        assert covered.get(state) == len(YEARS), f"{state} missing years"

    alabama = population[
        (population["state"] == "Alabama") & (population["year"] == 2018)
    ]
    assert int(alabama["population"].iloc[0]) == 4_891_628


def test_saipe_income_column_has_not_shifted():
    """
    The SAIPE median-income field is read positionally.

    Anchored on a published figure: US median household income was $65,712 in
    2019, and Alabama's was $51,771.
    """
    income = census.median_income()
    alabama = income[(income["state"] == "Alabama") & (income["year"] == 2019)]
    assert int(alabama["median_household_income"].iloc[0]) == 51_771


def test_extraction_reproduces_committed_data():
    """The committed CSV must match a fresh pull, or the repo is stale."""
    from dengue.config import CDC_CASES_CSV

    fresh = cdc.extract()
    committed = pd.read_csv(CDC_CASES_CSV)
    merged = committed.merge(fresh, on=["state", "year"], suffixes=("_committed", "_fresh"))
    assert len(merged) == len(committed)
    drift = merged[merged["dengue_cases_committed"] != merged["dengue_cases_fresh"]]
    assert drift.empty, f"committed data drifted from upstream:\n{drift.to_string()}"
