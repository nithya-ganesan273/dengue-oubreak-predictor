"""
Unit tests for the transformation logic: area normalisation, the nClimDiv
fixed-width parser, the partial-year guard, and the model pipeline contract.

All offline - no test here touches the network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dengue.config import FEATURE_COLS, RANDOM_SEED, TARGET
from dengue.extract import cdc, noaa


# ── Reporting-area normalisation ─────────────────────────────────────────────
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("FLORIDA", "Florida"),
        ("florida", "Florida"),
        ("  NEW   MEXICO  ", "New Mexico"),
        ("NEW YORK CITY", "New York"),  # NYC folds into the state
        ("NEW YORK", "New York"),
        ("PUERTO RICO", None),          # territory, excluded
        ("GUAM", None),
        ("MOUNTAIN", None),             # census division
        ("TOTAL", None),                # aggregate row
        ("US RESIDENTS", None),
        ("DISTRICT OF COLUMBIA", None),  # no nClimDiv climate series
    ],
)
def test_normalise_area(raw, expected):
    assert cdc._normalise_area(raw) == expected


def test_new_york_city_and_state_are_summed():
    """
    NYC and NY State are separate reporting areas mapping to one panel row.

    Resolving the latest week per *state* would keep only one of them; the
    collapse must sum both source areas.
    """
    rows = [
        {"reporting_area": "NEW YORK", "mmwr_week": "52", "value": "24"},
        {"reporting_area": "NEW YORK CITY", "mmwr_week": "52", "value": "58"},
    ]
    totals = cdc._collapse(rows, "reporting_area", "mmwr_week", "value", "test")
    assert totals["New York"] == 82


def test_collapse_takes_latest_week_not_the_sum():
    """Cumulative columns must not be added across weeks."""
    rows = [
        {"reporting_area": "FLORIDA", "mmwr_week": str(week), "value": str(week * 2)}
        for week in range(1, 53)
    ]
    totals = cdc._collapse(rows, "reporting_area", "mmwr_week", "value", "test")
    assert totals["Florida"] == 104  # week 52 value, not the running total


def test_collapse_ignores_nndss_null_flags():
    rows = [
        {"reporting_area": "FLORIDA", "mmwr_week": "52", "value": "-"},
        {"reporting_area": "TEXAS", "mmwr_week": "52", "value": "N"},
        {"reporting_area": "HAWAII", "mmwr_week": "52", "value": "7"},
    ]
    totals = cdc._collapse(rows, "reporting_area", "mmwr_week", "value", "test")
    assert totals == {"Hawaii": 7}


def test_partial_year_table_is_rejected():
    """
    The guard that would have caught the 2019-week-21 bug.

    A frozen table returns a fraction of the annual total; failing loudly is the
    only safe behaviour.
    """
    rows = [
        {"reporting_area": "FLORIDA", "mmwr_week": str(week), "value": "29"}
        for week in range(1, 22)
    ]
    with pytest.raises(RuntimeError, match="partial-year"):
        cdc._collapse(rows, "reporting_area", "mmwr_week", "value", "29js-qshz")


def test_every_year_has_a_revised_source():
    from dengue.config import YEARS

    assert set(cdc.REVISED) == set(YEARS)


# ── nClimDiv fixed-width parsing ─────────────────────────────────────────────
def test_climdiv_parse_offsets():
    """
    State 001 (Alabama), division 0, element 02 (tavg), year 2018.

    The header is 10 characters - state(3) + division(1) + element(2) +
    year(4) - and an off-by-one here silently yields the wrong state or year.
    """
    values = "".join(f"{v:7.2f}" for v in [43.1, 47.7, 52.5, 68.0, 75.9, 77.4,
                                          81.2, 82.2, 75.9, 63.2, 57.3, 46.4])
    parsed = noaa._parse(f"0010022018{values}")
    assert len(parsed) == 12
    assert set(parsed["state"]) == {"Alabama"}
    assert set(parsed["year"]) == {2018}
    assert parsed.loc[parsed["month"] == 1, "value"].iloc[0] == pytest.approx(43.1)


def test_climdiv_skips_division_and_region_rows():
    """Only division 0 (statewide) rows count; regions are codes 101+."""
    values = "".join(f"{v:7.2f}" for v in [50.0] * 12)
    # state 001, division 1 -> a climate sub-division, not a statewide average
    assert noaa._parse(f"0011022018{values}").empty
    # state code 110 -> "National (contiguous 48 States)", not a state
    assert noaa._parse(f"1100022018{values}").empty
    # sanity: the statewide equivalent of the first line does parse
    assert not noaa._parse(f"0010022018{values}").empty


def test_climdiv_missing_months_drop_the_state_year():
    """A year with a -99.90 month must not be averaged over 11 months."""
    good = "".join(f"{v:7.2f}" for v in [60.0] * 12)
    bad = "".join(f"{v:7.2f}" for v in [60.0] * 11 + [-99.90])
    monthly = pd.concat(
        [noaa._parse(f"0010022018{good}"), noaa._parse(f"0080022018{bad}")]
    )
    annual = noaa._annualise(monthly, "mean", "avg_temp_f")
    assert list(annual["state"]) == ["Alabama"]
    assert annual["avg_temp_f"].iloc[0] == pytest.approx(60.0)


def test_climdiv_precipitation_sums_but_temperature_averages():
    values = "".join(f"{v:7.2f}" for v in [3.0] * 12)
    monthly = noaa._parse(f"0010012018{values}")
    assert noaa._annualise(monthly, "sum", "p")["p"].iloc[0] == pytest.approx(36.0)
    assert noaa._annualise(monthly, "mean", "t")["t"].iloc[0] == pytest.approx(3.0)


# ── Model pipeline contract ──────────────────────────────────────────────────
def test_models_scale_before_fitting():
    """
    Every model must sit behind a StandardScaler.

    Population density spans three orders of magnitude; an unscaled logistic
    regression would be dominated by it.
    """
    from sklearn.preprocessing import StandardScaler

    for name, pipeline in __import__("dengue.models", fromlist=["x"]).build_models().items():
        assert isinstance(pipeline.named_steps["scaler"], StandardScaler), name


def test_models_learn_something_on_synthetic_signal():
    """A planted signal must be recovered - guards against a broken pipeline."""
    from dengue.models import build_models

    rng = np.random.default_rng(RANDOM_SEED)
    size = 300
    frame = pd.DataFrame(
        {column: rng.normal(size=size) for column in FEATURE_COLS}
    )
    # Outbreak driven entirely by temperature.
    frame[TARGET] = (frame["avg_temp_f"] > 0.5).astype(int)

    from sklearn.model_selection import cross_val_score

    for name, pipeline in build_models().items():
        auc = cross_val_score(
            pipeline, frame[list(FEATURE_COLS)], frame[TARGET], cv=3, scoring="roc_auc"
        ).mean()
        assert auc > 0.9, f"{name} failed to recover a planted signal (AUC={auc:.2f})"


def test_class_weighting_is_enabled_where_supported():
    """
    Imbalance handling is a deliberate choice, not a default.

    Without it recall sat near 0.29 on a 25%-prevalence outcome.
    """
    from dengue.models import build_models

    models = build_models()
    for name in ("Logistic Regression", "Random Forest"):
        assert models[name].named_steps["clf"].class_weight == "balanced", name


# ── Evaluation robustness ────────────────────────────────────────────────────
def test_grouped_cv_does_not_collapse_performance():
    """
    The headline AUC must not depend on states appearing in both train and test.

    Random folds let Florida 2019 train while Florida 2020 is scored, and
    pct_urban is constant within a state - so a model could recover state
    identity rather than risk. If grouping by state moved AUC materially, the
    reported numbers would be leakage, not skill.
    """
    from dengue.config import MASTER_CSV
    from dengue.robustness import compare_cv_schemes

    if not MASTER_CSV.exists():
        pytest.skip("master panel not built; run `make merge`")

    table = compare_cv_schemes(verbose=False)
    assert len(table) == 3
    # No model may lose more than 0.05 AUC when state overlap is removed.
    assert table["difference"].min() > -0.05, table.to_string()


def test_label_is_not_a_state_lookup():
    """
    Guards the premise of the check above.

    If states were mostly always-outbreak or never-outbreak, the label would be
    a property of the state and grouped folds would be mandatory rather than a
    reassurance. Most states must be mixed across years.
    """
    from dengue.config import MASTER_CSV
    from dengue.robustness import label_persistence

    if not MASTER_CSV.exists():
        pytest.skip("master panel not built; run `make merge`")

    stats = label_persistence(pd.read_csv(MASTER_CSV))
    assert stats["states_always_positive"] == 0
    assert stats["states_mixed"] >= 30
    # Most label variance should be within states (year to year), not between.
    assert stats["between_state_variance_share"] < 0.5
