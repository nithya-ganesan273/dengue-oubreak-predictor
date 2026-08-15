# Data: sources, provenance and known limits

Every number in this repository is extracted from a public federal source by
code in [`src/dengue/extract/`](../src/dengue/extract). Nothing is hand-entered,
estimated or rounded. `make data` rebuilds all four raw CSVs from scratch and
writes [`data/raw/extraction_manifest.json`](../data/raw/extraction_manifest.json)
recording exactly which upstream datasets produced the current extract.

---

## The panel

| Property | Value |
|---|---|
| Unit of observation | State-year |
| Rows | 300 (50 states × 6 years) |
| Years | 2018–2023 |
| Outcome | Reported dengue virus infections |
| Excluded | 5 territories, District of Columbia |

### Why territories are excluded

Puerto Rico, the US Virgin Islands, Guam, American Samoa and the Northern
Mariana Islands sustain **endemic local transmission**, which is a fundamentally
different process from the travel-associated importation that produces nearly
all mainland cases. Puerto Rico alone reported 648 cases in 2022 — comparable to
Florida, from a population 6% of Florida's. Including them would let a handful
of extreme rows dominate every model while mixing two distinct causal
mechanisms. They are a legitimate subject of study; they are not the subject of
*this* study.

### Why DC is excluded

NOAA's nClimDiv statewide series covers state codes 001–050 only. DC has no
statewide climate record, and inventing one from Maryland's would be fabricating
a predictor. Dropping it costs 6 of 306 rows.

---

## Sources

### 1. Dengue cases — CDC NNDSS

**What:** Annual reported dengue virus infections by state.
**Where:** [data.cdc.gov](https://data.cdc.gov) NNDSS weekly tables, via the
Socrata API.
**Code:** [`extract/cdc.py`](../src/dengue/extract/cdc.py)

NNDSS publishes no tidy annual series — only weekly tables whose schema changes
twice across this window. Three things about this data materially change the
numbers, and all three are handled explicitly.

#### Counts are revised upward after the year closes

Each weekly row carries the current year's cumulative total *and* the previous
year's cumulative total at the same week. Read at week 52, the previous-year
column is the settled figure. For travel-associated dengue the revision is
large, because confirmation arrives months after the case:

| State | 2020 as published at week 52 | 2020 revised |
|---|---|---|
| New York | 4 | **43** |
| California | 49 | **86** |
| Texas | 44 | **54** |
| National | 306 | **426** |

This project uses the **revised** figures: year *Y* is read from year *Y+1*'s
previous-year column. `cdc.cross_check(year)` rebuilds any year both ways so the
gap is auditable, and a scheduled CI job asserts the revised total stays higher.

2019 is the one year where the revised total is marginally *lower* (1,151 vs
1,157) — a small net reclassification rather than late reporting.

#### Some published tables are frozen mid-year

Several TABLE 1J datasets stopped updating part-way through a year and were
never withdrawn:

| Dataset | Stops at | Reading it naively gives |
|---|---|---|
| `29js-qshz` | 2019 week 21 | Florida 2019 = 29 instead of 314 |
| `nr42-fsyk` | 2022 week 5 | Florida 2022 = 8 instead of 925 |

`MIN_WEEKS` rejects any table that fails to reach week 52, so this fails loudly
instead of silently returning a fraction of the year. `test_partial_year_table_is_rejected`
covers it.

#### Reporting areas are not states

New York City reports separately from New York State and the two are summed.
Census divisions (`MOUNTAIN`), national aggregates (`TOTAL`, `US RESIDENTS`) and
territories are dropped. A state absent from a year's table reported no dengue
and becomes an explicit 0.

**Datasets used**

| Year | Dataset | Column |
|---|---|---|
| 2018 | `w7ew-4aqz` | `..._dengue_cum_2018` |
| 2019 | `7jik-jwvu` | `..._dengue_6` |
| 2020 | `9axm-gjt8` | `..._dengue_6` |
| 2021 | `x9gk-5huc` @ 2022 | `m4` |
| 2022 | `x9gk-5huc` @ 2023 | `m4` |
| 2023 | `x9gk-5huc` @ 2024 | `m4` |

### 2. Climate — NOAA nClimDiv

**What:** Statewide annual mean temperature (°F) and total precipitation (in).
**Where:** [`ncei.noaa.gov/pub/data/cirs/climdiv`](https://www.ncei.noaa.gov/pub/data/cirs/climdiv)
**Code:** [`extract/noaa.py`](../src/dengue/extract/noaa.py)

Climate at a Glance has no stable public JSON endpoint, so the extractor reads
the dataset underneath it: the nClimDiv statewide monthly archive
(`climdiv-tmpcst-*` and `climdiv-pcpnst-*`). These are fixed-width files whose
filename carries a version-and-date suffix that changes monthly, so the current
name is discovered from the directory listing rather than hard-coded.

Record layout, from NOAA's `state-readme.txt`:

```
0010022018  43.10  47.70 ...
|||         1-3    state code (001-050, NOT FIPS)
   |        4      division (0 = statewide average)
    ||      5-6    element (01 = precipitation, 02 = mean temperature)
      ||||  7-10   year
            11+    twelve monthly values, 7 chars each
```

Temperature is annualised as the **mean** of twelve monthly means;
precipitation as the **sum** of twelve monthly totals. Months coded −99.90/−99.99
are missing, and a state-year missing any month is dropped rather than averaged
over a partial year.

### 3. Demographics — US Census Bureau

**What:** Population, median household income, percent urban, land area.
**Code:** [`extract/census.py`](../src/dengue/extract/census.py)

The Census **data API now requires a registered key**, which would make this
pipeline unreproducible for anyone cloning the repo. Every figure is therefore
read from Census **bulk files**, which need no key.

| Variable | Source | Note |
|---|---|---|
| `population` | Population Estimates Program: `nst-est2020.csv` (2018–19), `NST-EST2024-ALLDATA.csv` (2020–23) | Two files because the 2020 census re-based the series |
| `median_household_income` | SAIPE `est{YY}us.txt`, one per year | SAIPE rather than ACS because **ACS 1-year estimates were never released for 2020** — using ACS would leave a hole mid-panel |
| `pct_urban`, `land_sq_mi` | 2020 Census urban-area-to-county relationship file, aggregated to state | **Constant across years** by construction |

SAIPE files are fixed-width and the median-income field is read positionally.
`test_saipe_income_column_has_not_shifted` anchors it against published figures
(US 2019 = $65,712; Alabama 2019 = $51,771) so a layout change cannot pass
silently.

---

## Data dictionary

| Column | Type | Units | Source |
|---|---|---|---|
| `state` | str | — | — |
| `year` | int | — | — |
| `dengue_cases` | int | count | CDC NNDSS |
| `avg_temp_f` | float | °F | NOAA |
| `avg_precip_inches` | float | inches | NOAA |
| `population` | int | people | Census PEP |
| `median_household_income` | int | USD | Census SAIPE |
| `pct_urban` | float | percent | Census 2020 UA |
| `land_sq_mi` | float | sq mi | Census 2020 UA |
| `pop_density` | float | people/sq mi | derived |
| `cases_per_100k` | float | per 100k | derived |
| `log_population` | float | log people | derived |
| `log_income` | float | log USD | derived |
| `outbreak` | int | 0/1 | derived — see [METHODS](METHODS.md) |

---

## Limitations you should know before using this

1. **Reported cases are not infections.** Dengue is substantially
   under-ascertained; most infections are mild or asymptomatic and never enter
   surveillance. Counts reflect testing and reporting behaviour as much as
   transmission.
2. **Surveillance intensity varies by state**, so cross-state comparisons partly
   measure how hard each state looks.
3. **Almost all mainland cases are travel-associated.** The predictors here
   describe local conditions, but the dominant driver is importation. This is
   why income outperforms temperature (see [METHODS](METHODS.md)) — and it means
   the model is not capturing local transmission suitability.
4. **`pct_urban` and `land_sq_mi` do not vary over time.** They carry
   cross-sectional signal only.
5. **Six years is a short panel.** 300 rows with 75 positive cases limits how
   much model complexity is justified.
6. **State-level aggregation hides everything that matters spatially.** Dengue
   risk is a neighbourhood-scale phenomenon; Florida is not homogeneous.

---

## Provenance of this rebuild

An earlier version of this repository shipped `data/raw/*.csv` with no
extraction code. Those files were partly accurate and partly not: Florida's 2018
(84) and 2022 (925) counts match revised NNDSS exactly, while Texas 2023 (788 vs
an actual 77) and Colorado 2023 (264 vs 22) matched no published vintage, and
Census figures were rounded to implausible precision (Alabama 2018 population
"4,900,000" against an actual 4,891,628; income "$52,000" against $49,881).

The current pipeline replaces all of it with code-traceable extraction.
`test_demographics_are_real_magnitudes` fails if more than 10% of population
values land on a round thousand, which is what hand-entered data looks like.
