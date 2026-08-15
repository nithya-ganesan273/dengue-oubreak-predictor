"""
US Census Bureau demographic extraction (2018-2023).

The Census data API now requires a registered key, which would make the
pipeline unreproducible for anyone cloning this repo. Every figure here is
therefore pulled from Census **bulk files**, which need no key:

* **Population** - Population Estimates Program (PEP) vintage files. Two are
  needed because the 2020 census re-based the series: ``nst-est2020.csv``
  supplies 2018-2019, ``NST-EST2024-ALLDATA.csv`` supplies 2020-2023.
* **Median household income** - Small Area Income and Poverty Estimates
  (SAIPE), one fixed-width state-and-county file per year. SAIPE is used rather
  than ACS because ACS 1-year estimates were never released for 2020, which
  would leave a hole in the middle of the panel.
* **Percent urban and land area** - 2020 Census urban-area-to-county
  relationship file, aggregated to state level.

``pct_urban`` and ``land_sq_mi`` come from the 2020 decennial classification and
are therefore **constant across years** by construction; they carry
cross-sectional signal only. This is stated in docs/DATA.md rather than hidden.
"""

from __future__ import annotations

import io

import pandas as pd

from dengue.config import YEARS
from dengue.extract._http import fetch, fetch_text

POP_2010S = "https://www2.census.gov/programs-surveys/popest/datasets/2010-2020/state/totals/nst-est2020.csv"
POP_2020S = "https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/state/totals/NST-EST2024-ALLDATA.csv"
SAIPE = "https://www2.census.gov/programs-surveys/saipe/datasets/{year}/{year}-state-and-county/est{yy}us.txt"
URBAN = "https://www2.census.gov/geo/docs/reference/ua/2020_UA_COUNTY.xlsx"

# Column index of median household income in the whitespace-split SAIPE state
# rows, verified against published figures (US 2019 = $65,712).
SAIPE_MHI_INDEX = 20

STATE_FIPS = {
    "01": "Alabama", "02": "Alaska", "04": "Arizona", "05": "Arkansas",
    "06": "California", "08": "Colorado", "09": "Connecticut", "10": "Delaware",
    "11": "District of Columbia", "12": "Florida", "13": "Georgia",
    "15": "Hawaii", "16": "Idaho", "17": "Illinois", "18": "Indiana",
    "19": "Iowa", "20": "Kansas", "21": "Kentucky", "22": "Louisiana",
    "23": "Maine", "24": "Maryland", "25": "Massachusetts", "26": "Michigan",
    "27": "Minnesota", "28": "Mississippi", "29": "Missouri", "30": "Montana",
    "31": "Nebraska", "32": "Nevada", "33": "New Hampshire", "34": "New Jersey",
    "35": "New Mexico", "36": "New York", "37": "North Carolina",
    "38": "North Dakota", "39": "Ohio", "40": "Oklahoma", "41": "Oregon",
    "42": "Pennsylvania", "44": "Rhode Island", "45": "South Carolina",
    "46": "South Dakota", "47": "Tennessee", "48": "Texas", "49": "Utah",
    "50": "Vermont", "51": "Virginia", "53": "Washington",
    "54": "West Virginia", "55": "Wisconsin", "56": "Wyoming",
}

SQ_METRES_PER_SQ_MILE = 2_589_988.11


def population() -> pd.DataFrame:
    """State population estimates for every year in the window."""
    frames = []

    old = pd.read_csv(io.BytesIO(fetch(POP_2010S, suffix=".csv")))
    for year in (y for y in YEARS if y <= 2019):
        column = f"POPESTIMATE{year}"
        subset = old.loc[old["SUMLEV"] == 40, ["NAME", column]].copy()
        subset["year"] = year
        frames.append(subset.rename(columns={"NAME": "state", column: "population"}))

    new = pd.read_csv(io.BytesIO(fetch(POP_2020S, suffix=".csv")))
    for year in (y for y in YEARS if y >= 2020):
        column = f"POPESTIMATE{year}"
        subset = new.loc[new["SUMLEV"] == 40, ["NAME", column]].copy()
        subset["year"] = year
        frames.append(subset.rename(columns={"NAME": "state", column: "population"}))

    frame = pd.concat(frames, ignore_index=True)
    frame["population"] = frame["population"].astype("int64")
    return frame[["state", "year", "population"]]


def median_income() -> pd.DataFrame:
    """State median household income per year, from SAIPE fixed-width files."""
    records = []
    for year in YEARS:
        url = SAIPE.format(year=year, yy=str(year)[2:])
        text = fetch_text(url, encoding="latin-1")
        found = 0
        for line in text.splitlines():
            fields = line.split()
            if len(fields) <= SAIPE_MHI_INDEX:
                continue
            state_fips, county_fips = fields[0], fields[1]
            # county 0 marks the state-level summary row
            if county_fips != "0" or state_fips not in STATE_FIPS:
                continue
            raw = fields[SAIPE_MHI_INDEX].replace(",", "")
            if not raw.isdigit():
                continue
            records.append(
                {
                    "state": STATE_FIPS[state_fips],
                    "year": year,
                    "median_household_income": int(raw),
                }
            )
            found += 1
        if found < 50:
            raise RuntimeError(f"SAIPE {year}: parsed only {found} state rows")
        print(f"  SAIPE {year}: {found} states")
    return pd.DataFrame(records)


def urbanisation() -> pd.DataFrame:
    """Percent urban and land area by state, from the 2020 Census UA file."""
    payload = fetch(URBAN, suffix=".xlsx")
    counties = pd.read_excel(io.BytesIO(payload), engine="openpyxl")

    grouped = counties.groupby("STATE_NAME").agg(
        urban_pop=("POP_URB", "sum"),
        total_pop=("POP_COU", "sum"),
        land_sq_metres=("ALAND_COU", "sum"),
    ).reset_index()

    grouped["pct_urban"] = (grouped["urban_pop"] / grouped["total_pop"] * 100).round(2)
    grouped["land_sq_mi"] = (grouped["land_sq_metres"] / SQ_METRES_PER_SQ_MILE).round(1)
    frame = grouped.rename(columns={"STATE_NAME": "state"})
    print(f"  urbanisation: {len(frame)} states from 2020 UA relationship file")
    return frame[["state", "pct_urban", "land_sq_mi"]]


def extract() -> pd.DataFrame:
    """Return one row per state-year with all demographic predictors."""
    pop = population()
    income = median_income()
    urban = urbanisation()

    frame = pop.merge(income, on=["state", "year"], how="inner").merge(
        urban, on="state", how="inner"
    )
    frame["pop_density"] = (frame["population"] / frame["land_sq_mi"]).round(2)
    print(f"  demographics rows: {len(frame)}")
    return frame.sort_values(["year", "state"], ignore_index=True)
