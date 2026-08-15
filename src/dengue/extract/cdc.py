"""
CDC NNDSS dengue case extraction (2018-2023).

Annual state-level counts come from the National Notifiable Diseases
Surveillance System weekly tables on data.cdc.gov. NNDSS publishes no tidy
annual series, so this module reconstructs one - and the reconstruction has
three subtleties that materially change the numbers.

**1. Counts are revised upward after the year closes.**
Every NNDSS weekly row carries both the current year's cumulative total and the
*previous* year's cumulative total for the same week. Read at week 52, the
previous-year column is the revised figure, and for travel-associated dengue the
revision is large: New York's 2020 total reads 4 in its own year-end table but
43 in the following year's previous-year column, because confirmations arrive
months after the case. This module therefore reads each year Y from **year
Y+1's previous-year column** (the settled count) and keeps the year's own
year-end column as a cross-check. Choosing the wrong one understates 2020 New
York by a factor of ten.

**2. Several tables were frozen mid-year and never withdrawn.**
``29js-qshz`` stops at 2019 week 21 and ``nr42-fsyk`` at 2022 week 5. Reading a
cumulative column from one returns a fraction of the year (Florida 2019 reads 29
instead of 421). ``MIN_WEEKS`` rejects any table that fails to reach week 52.

**3. The schema changes twice across the window.**
Older TABLE 1J datasets use named columns (``..._cum_2018``), later ones are
positional (``..._dengue_4`` = current year, ``_6`` = previous year), and from
2022 a single "NNDSS Weekly Data" table uses ``m3``/``m4``. All three shapes are
normalised here.

Reporting-area handling: names arrive upper-case and are title-cased; New York
City reports separately from New York state and the two are summed; census
divisions, national aggregates and territories are dropped; a state absent from
a year's table reported no dengue and is filled with 0.
"""

from __future__ import annotations

import pandas as pd

from dengue.config import STATES, YEARS
from dengue.extract._http import socrata

DENGUE_LABEL = "Dengue virus infections, Dengue"

# Unified weekly dataset, covers 2022 onward.
UNIFIED = "x9gk-5huc"

# A table must reach at least this MMWR week to be trusted as a full year.
MIN_WEEKS = 52

# ── Source map ───────────────────────────────────────────────────────────────
# Each entry: year -> (dataset, column, read_at_year).
# REVISED reads year Y from year Y+1's previous-year column: the settled count.
REVISED: dict[int, tuple[str, str, int | None]] = {
    2018: ("w7ew-4aqz", "dengue_virus_infections_dengue_cum_2018", None),
    2019: ("7jik-jwvu", "dengue_virus_infections_dengue_6", None),
    2020: ("9axm-gjt8", "dengue_virus_infections_dengue_6", None),
    2021: (UNIFIED, "m4", 2022),
    2022: (UNIFIED, "m4", 2023),
    2023: (UNIFIED, "m4", 2024),
}

# AS_OF reads year Y from its own year-end cumulative column: the count as
# published at week 52, before late confirmations. Used only by cross_check.
AS_OF: dict[int, tuple[str, str, int | None]] = {
    2019: ("w7ew-4aqz", "dengue_virus_infections_dengue_cum_2019", None),
    2020: ("7jik-jwvu", "dengue_virus_infections_dengue_4", None),
    2021: ("9axm-gjt8", "dengue_virus_infections_dengue_4", None),
    2022: (UNIFIED, "m3", 2022),
    2023: (UNIFIED, "m3", 2023),
}

# Known-superseded partial-year tables, recorded so the reason is not lost.
SUPERSEDED = {
    "29js-qshz": "frozen at 2019 week 21",
    "nr42-fsyk": "frozen at 2022 week 5",
}

# Values NNDSS uses for "nothing to report" / "not notifiable".
_NULL_FLAGS = {None, "", "-", "N", "U", "NN", "NP"}

# Non-state reporting areas appearing in the tables.
_NON_STATES = {
    "TOTAL", "US RESIDENTS", "NON-US RESIDENTS", "UNITED STATES",
    "NEW ENGLAND", "MIDDLE ATLANTIC", "EAST NORTH CENTRAL",
    "WEST NORTH CENTRAL", "SOUTH ATLANTIC", "EAST SOUTH CENTRAL",
    "WEST SOUTH CENTRAL", "MOUNTAIN", "PACIFIC",
    "PUERTO RICO", "U.S. VIRGIN ISLANDS", "VIRGIN ISLANDS", "GUAM",
    "AMERICAN SAMOA", "NORTHERN MARIANA ISLANDS",
    "COMMONWEALTH OF NORTHERN MARIANA ISLANDS",
}

_ALIASES = {"NEW YORK CITY": "New York"}


def _normalise_area(raw: str) -> str | None:
    """Map a raw reporting area to a canonical state name, or None to drop it."""
    area = " ".join(raw.strip().upper().split())
    if area in _NON_STATES:
        return None
    name = _ALIASES.get(area, area.title())
    return name if name in STATES else None


def _collapse(rows: list[dict], area_key: str, week_key: str, value_key: str, source: str) -> dict[str, int]:
    """
    Reduce weekly rows to one cumulative value per state: the highest week.

    New York City and New York State are distinct reporting areas that both map
    to "New York", so the latest week is resolved per *source area* and the
    results summed - taking a single maximum would discard one of them.
    """
    weeks = {int(r[week_key]) for r in rows if str(r.get(week_key, "")).isdigit()}
    if not weeks:
        raise RuntimeError(f"{source}: no MMWR weeks in response")
    if max(weeks) < MIN_WEEKS:
        note = SUPERSEDED.get(source.split("/")[0], "")
        raise RuntimeError(
            f"{source}: stops at week {max(weeks)}, need >= {MIN_WEEKS}"
            + (f" ({note})" if note else "")
            + " - partial-year table, choose another dataset"
        )

    best: dict[tuple[str, str], tuple[int, int]] = {}
    for row in rows:
        raw_value = row.get(value_key)
        if raw_value in _NULL_FLAGS:
            continue
        area = row.get(area_key, "")
        state = _normalise_area(area)
        if state is None:
            continue
        try:
            week, value = int(row[week_key]), int(float(raw_value))
        except (KeyError, TypeError, ValueError):
            continue
        key = (state, area)
        if key not in best or week > best[key][0]:
            best[key] = (week, value)

    totals: dict[str, int] = {}
    for (state, _area), (_week, value) in best.items():
        totals[state] = totals.get(state, 0) + value
    return totals


def _read(dataset: str, column: str, read_at_year: int | None) -> dict[str, int]:
    """Fetch one (dataset, column) pair and collapse it to per-state totals."""
    if dataset == UNIFIED:
        rows = socrata(
            dataset,
            {
                "$select": f"states,week,{column}",
                "$where": f"label='{DENGUE_LABEL}' AND year='{read_at_year}'",
                "$limit": 60000,
            },
        )
        return _collapse(rows, "states", "week", column, f"{dataset}/{read_at_year}")

    rows = socrata(
        dataset, {"$select": f"reporting_area,mmwr_week,{column}", "$limit": 60000}
    )
    return _collapse(rows, "reporting_area", "mmwr_week", column, dataset)


def counts_for_year(year: int, *, revised: bool = True) -> dict[str, int]:
    """Annual dengue counts by state for one year."""
    table = REVISED if revised else AS_OF
    if year not in table:
        raise ValueError(f"no {'revised' if revised else 'as-of'} source for {year}")
    return _read(*table[year])


def cross_check(year: int) -> pd.DataFrame:
    """
    Compare the revised count against the count as published at year-end.

    A positive delta is the expected direction: late confirmations only add
    cases. A negative delta would mean an upstream retraction and is worth
    investigating before trusting the extract.
    """
    revised = counts_for_year(year, revised=True)
    as_of = counts_for_year(year, revised=False)
    frame = pd.DataFrame(
        {
            "state": list(STATES),
            "revised": [revised.get(s, 0) for s in STATES],
            "as_of_year_end": [as_of.get(s, 0) for s in STATES],
        }
    )
    frame["delta"] = frame["revised"] - frame["as_of_year_end"]
    return frame


def extract() -> pd.DataFrame:
    """Return a tidy (year, state, dengue_cases) frame for the full window."""
    records = []
    for year in YEARS:
        counts = counts_for_year(year)
        if not counts:
            raise RuntimeError(f"NNDSS returned no usable dengue rows for {year}")
        for state in STATES:
            records.append(
                {"year": year, "state": state, "dengue_cases": counts.get(state, 0)}
            )
        reporting = sum(1 for v in counts.values() if v > 0)
        print(f"  {year}: {sum(counts.values()):>5} cases, {reporting} states reporting")

    frame = pd.DataFrame(records).sort_values(["year", "state"], ignore_index=True)
    expected = len(YEARS) * len(STATES)
    if len(frame) != expected:
        raise RuntimeError(f"expected {expected} state-year rows, built {len(frame)}")
    return frame
