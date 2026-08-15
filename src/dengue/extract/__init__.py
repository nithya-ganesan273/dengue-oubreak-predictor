"""
Raw-data extraction from CDC, NOAA and the US Census Bureau.

Running ``python -m dengue.extract`` (or ``make data``) refreshes every file in
``data/raw/`` from the live federal sources and writes
``data/raw/extraction_manifest.json`` recording exactly which upstream files and
dataset IDs produced the current extract.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from dengue.config import (
    CDC_CASES_CSV,
    CENSUS_CSV,
    MANIFEST_JSON,
    NOAA_PRECIP_CSV,
    NOAA_TEMP_CSV,
    YEARS,
    ensure_dirs,
)
from dengue.extract import cdc, census, noaa


def run() -> None:
    ensure_dirs()

    print("[1/3] CDC NNDSS dengue cases")
    cases = cdc.extract()
    cases.to_csv(CDC_CASES_CSV, index=False)

    print("[2/3] NOAA nClimDiv statewide climate")
    temperature, precipitation, noaa_files = noaa.extract()
    temperature.to_csv(NOAA_TEMP_CSV, index=False)
    precipitation.to_csv(NOAA_PRECIP_CSV, index=False)

    print("[3/3] US Census demographics")
    demographics = census.extract()
    demographics.to_csv(CENSUS_CSV, index=False)

    manifest = {
        "extracted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "years": list(YEARS),
        "sources": {
            "cdc_nndss": {
                "unified_dataset": cdc.UNIFIED,
                "revised_count_sources": {
                    str(year): {"dataset": dataset, "column": column, "read_at_year": read_at}
                    for year, (dataset, column, read_at) in cdc.REVISED.items()
                },
                "rows": len(cases),
                "total_cases": int(cases["dengue_cases"].sum()),
                "cases_by_year": {
                    str(y): int(v)
                    for y, v in cases.groupby("year")["dengue_cases"].sum().items()
                },
            },
            "noaa_nclimdiv": {
                "files": noaa_files,
                "temperature_rows": len(temperature),
                "precipitation_rows": len(precipitation),
            },
            "us_census": {
                "population": [census.POP_2010S, census.POP_2020S],
                "income": census.SAIPE,
                "urbanisation": census.URBAN,
                "rows": len(demographics),
            },
        },
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nWrote 4 raw CSVs + manifest to {CDC_CASES_CSV.parent}")


if __name__ == "__main__":
    run()
