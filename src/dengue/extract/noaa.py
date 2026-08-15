"""
NOAA nClimDiv statewide climate extraction (2018-2023).

Climate at a Glance has no stable public JSON endpoint, so this module reads the
authoritative dataset behind it: the nClimDiv statewide monthly archive at
``ncei.noaa.gov/pub/data/cirs/climdiv``. Two files are used:

* ``climdiv-tmpcst-*`` - statewide monthly mean temperature (degrees F)
* ``climdiv-pcpnst-*`` - statewide monthly total precipitation (inches)

The filenames carry a version-and-date suffix that changes with every monthly
update, so the current name is discovered from the directory listing rather than
hard-coded.

Record format (from ``state-readme.txt``), fixed width::

    0010021895  43.10  37.40 ...
    |||        1-3   state code (001-050)
       |       4     division (0 = area-averaged, i.e. statewide)
        ||     5-6   element code (02 = avg temperature, 01 = precipitation)
          |||| 7-10  year
                11+  twelve monthly values, 7 chars each (f7.2)

Annual aggregation: temperature is the **mean** of the 12 monthly means;
precipitation is the **sum** of the 12 monthly totals. Missing months are coded
-99.90/-99.99 and cause the state-year to be rejected rather than silently
averaged over a partial year.

Coverage note: nClimDiv assigns Hawaii state code 049 but its statewide series
is incomplete; any state-year that fails the 12-month completeness check is
reported by ``extract`` and left for the loader to handle explicitly.
"""

from __future__ import annotations

import re

import pandas as pd

from dengue.config import YEARS
from dengue.extract._http import fetch_text

BASE = "https://www.ncei.noaa.gov/pub/data/cirs/climdiv"

# Missing months are coded -99.90 in the period of record and -99.99 in the
# current year; anything at or below this sentinel is treated as absent.
MISSING_SENTINEL = -99.0

# nClimDiv state codes are NOT FIPS - this ordering comes from state-readme.txt.
STATE_CODES = {
    "001": "Alabama", "002": "Arizona", "003": "Arkansas", "004": "California",
    "005": "Colorado", "006": "Connecticut", "007": "Delaware", "008": "Florida",
    "009": "Georgia", "010": "Idaho", "011": "Illinois", "012": "Indiana",
    "013": "Iowa", "014": "Kansas", "015": "Kentucky", "016": "Louisiana",
    "017": "Maine", "018": "Maryland", "019": "Massachusetts", "020": "Michigan",
    "021": "Minnesota", "022": "Mississippi", "023": "Missouri", "024": "Montana",
    "025": "Nebraska", "026": "Nevada", "027": "New Hampshire", "028": "New Jersey",
    "029": "New Mexico", "030": "New York", "031": "North Carolina",
    "032": "North Dakota", "033": "Ohio", "034": "Oklahoma", "035": "Oregon",
    "036": "Pennsylvania", "037": "Rhode Island", "038": "South Carolina",
    "039": "South Dakota", "040": "Tennessee", "041": "Texas", "042": "Utah",
    "043": "Vermont", "044": "Virginia", "045": "Washington",
    "046": "West Virginia", "047": "Wisconsin", "048": "Wyoming",
    "049": "Hawaii", "050": "Alaska",
}


def _current_filename(prefix: str) -> str:
    """Discover the live filename for a statewide product, e.g. 'tmpcst'."""
    listing = fetch_text(f"{BASE}/", use_cache=False)
    matches = sorted(
        set(re.findall(rf"climdiv-{prefix}-v\d+\.\d+\.\d+-\d{{8}}", listing))
    )
    if not matches:
        raise RuntimeError(f"no climdiv-{prefix} file found in the NOAA listing")
    return matches[-1]


def _parse(text: str) -> pd.DataFrame:
    """Parse a statewide nClimDiv file into (state, year, month, value) rows."""
    records = []
    for line in text.splitlines():
        if len(line) < 10:
            continue
        header, rest = line[:10], line[10:]
        state_code, division, _element, year = header[:3], header[3:4], header[4:6], header[6:10]
        if division != "0" or state_code not in STATE_CODES:
            continue
        try:
            year_int = int(year)
        except ValueError:
            continue
        if year_int not in YEARS:
            continue
        values = [rest[i : i + 7].strip() for i in range(0, 84, 7)]
        for month, raw in enumerate(values, start=1):
            if not raw:
                continue
            try:
                value = float(raw)
            except ValueError:
                continue
            records.append(
                {
                    "state": STATE_CODES[state_code],
                    "year": year_int,
                    "month": month,
                    "value": value,
                }
            )
    return pd.DataFrame(records)


def _annualise(monthly: pd.DataFrame, how: str, column: str) -> pd.DataFrame:
    """Aggregate monthly values to one row per state-year, dropping gaps."""
    usable = monthly[monthly["value"] > MISSING_SENTINEL]
    counts = usable.groupby(["state", "year"])["month"].nunique()
    complete = counts[counts == 12].index

    incomplete = sorted({s for s, _ in set(counts.index) - set(complete)})
    if incomplete:
        print(f"    incomplete monthly coverage, dropped: {', '.join(incomplete)}")

    filtered = usable.set_index(["state", "year"]).loc[complete].reset_index()
    annual = getattr(filtered.groupby(["state", "year"])["value"], how)().reset_index()
    return annual.rename(columns={"value": column}).round(2)


def extract() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Return (temperature, precipitation, source filenames)."""
    temp_file = _current_filename("tmpcst")
    precip_file = _current_filename("pcpnst")
    print(f"  temperature file:   {temp_file}")
    print(f"  precipitation file: {precip_file}")

    temperature = _annualise(
        _parse(fetch_text(f"{BASE}/{temp_file}")), "mean", "avg_temp_f"
    )
    precipitation = _annualise(
        _parse(fetch_text(f"{BASE}/{precip_file}")), "sum", "avg_precip_inches"
    )
    print(f"  temperature rows: {len(temperature)}, precipitation rows: {len(precipitation)}")
    return temperature, precipitation, {"temperature": temp_file, "precipitation": precip_file}
