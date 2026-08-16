"""
Central configuration: filesystem layout, modelling constants, and the
canonical list of reporting jurisdictions.

Every other module imports paths from here rather than recomputing
``os.path.join(__file__, '..', ...)``, so the project behaves the same whether
it is run as ``python -m dengue.cli``, imported from a notebook, or launched by
Streamlit from a different working directory.
"""

from __future__ import annotations

from pathlib import Path

# ── Filesystem layout ────────────────────────────────────────────────────────
# config.py lives at <root>/src/dengue/config.py, so the project root is 3 up.
ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"
PLOTS = OUTPUTS / "plots"
MODELS = OUTPUTS / "models"
ASSETS = ROOT / "assets"
SCREENSHOTS = ASSETS / "screenshots"
CACHE = DATA / "cache"

# Raw extracts, one file per upstream source.
CDC_CASES_CSV = RAW / "cdc_dengue_cases.csv"
NOAA_TEMP_CSV = RAW / "noaa_temperature.csv"
NOAA_PRECIP_CSV = RAW / "noaa_precipitation.csv"
CENSUS_CSV = RAW / "census_demographics.csv"
MANIFEST_JSON = RAW / "extraction_manifest.json"

# Derived tables.
MASTER_CSV = PROCESSED / "dengue_master.csv"
CLUSTERS_CSV = PROCESSED / "dengue_with_clusters.csv"

# Model artefacts.
RESULTS_CSV = MODELS / "model_results.csv"
RESULTS_JSON = MODELS / "all_results.json"
BEST_MODEL_PKL = MODELS / "best_model.pkl"


def ensure_dirs() -> None:
    """Create every output directory. Safe to call repeatedly."""
    for d in (RAW, PROCESSED, PLOTS, MODELS, ASSETS, SCREENSHOTS, CACHE):
        d.mkdir(parents=True, exist_ok=True)


# ── Analysis window ──────────────────────────────────────────────────────────
YEARS = (2018, 2019, 2020, 2021, 2022, 2023)

RANDOM_SEED = 42

# Fold count shared by the model evaluation and the robustness checks, so the
# two are comparable.
N_SPLITS_DEFAULT = 5

# ── Jurisdictions ────────────────────────────────────────────────────────────
# The 50 states, giving a 50 x 6 = 300-row panel.
#
# Two deliberate exclusions, both documented in docs/DATA.md:
#   * Territories (Puerto Rico, USVI, Guam, American Samoa, CNMI) sustain
#     endemic local transmission driven by entirely different dynamics. Puerto
#     Rico alone reported 648 cases in 2022, comparable to Florida; folding it
#     into a state panel would let a few extreme rows dominate every model.
#   * The District of Columbia has no NOAA nClimDiv statewide climate series
#     (nClimDiv codes cover 001-050 only), so it cannot be given temperature or
#     precipitation predictors without inventing them.
STATES: tuple[str, ...] = (
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado",
    "Connecticut", "Delaware", "Florida", "Georgia",
    "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky",
    "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota",
    "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
    "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina",
    "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania",
    "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas",
    "Utah", "Vermont", "Virginia", "Washington", "West Virginia", "Wisconsin",
    "Wyoming",
)

# ── Feature set ──────────────────────────────────────────────────────────────
# log_income is used instead of raw median_household_income: the two correlate
# at r = 0.995, and feeding both in double-weights income under PCA and makes
# linear coefficients uninterpretable. See docs/METHODS.md.
FEATURE_COLS = (
    "avg_temp_f",
    "avg_precip_inches",
    "log_population",
    "log_income",
    "pct_urban",
    "pop_density",
)

TARGET = "outbreak"

# Outbreak definition: a state-year is a positive case if its incidence per
# 100k reaches the panel's 75th percentile. Documented in docs/METHODS.md.
OUTBREAK_QUANTILE = 0.75
