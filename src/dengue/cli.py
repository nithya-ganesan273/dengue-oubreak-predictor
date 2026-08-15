"""
Command-line entry point: ``dengue <stage>``.

Exists so the pipeline has one documented interface that does not depend on
``make`` being available (the Makefile shells out to these same stages).
"""

from __future__ import annotations

import argparse
import sys

STAGES = ("extract", "merge", "analyse", "train", "all")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dengue",
        description="Dengue outbreak risk pipeline.",
    )
    parser.add_argument(
        "stage",
        choices=STAGES,
        help=(
            "extract: pull raw CSVs from CDC/NOAA/Census (needs internet); "
            "merge: build the master panel; "
            "analyse: EDA, PCA, clustering; "
            "train: cross-validate models; "
            "all: merge + analyse + train"
        ),
    )
    arguments = parser.parse_args(argv)

    # Imported lazily so `dengue --help` stays fast and does not need pandas.
    if arguments.stage == "extract":
        from dengue.extract import run

        run()
        return 0

    from dengue import data_loader, features, models

    stages = {
        "merge": [data_loader.build_master],
        "analyse": [features.run],
        "train": [models.train_models],
        "all": [data_loader.build_master, features.run, models.train_models],
    }
    for step in stages[arguments.stage]:
        step()
    return 0


if __name__ == "__main__":
    sys.exit(main())
