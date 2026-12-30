"""11_cells_profiles.py

How much sharing results when the item is a grid cell instead of a whole route?

Sweeps the cell size, on the Copenhagen market and on all data. Coverage is the share of
(run, cell) pairs that fall on a cell at least two users crossed, the cell-level
counterpart of the interaction coverage in 07. The whole-route figure for the same runs is
stored beside it.

A trace is only 100 points, so on a long run consecutive points can be further apart than a
cell is wide and crossed cells are missed. `pct_runs_spacing_over_cell` reports how often.

Reads  data/workouts.csv, data/trajectories.npy
Writes results/cells/profiles.json

    python src/11_cells_profiles.py
"""

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # `common` under python -P

from common import paths
from items import cells, whole_route

OUT = os.path.join(paths.direction("cells"), "profiles.json")
SIZES_M = [100, 200, 500, 1000]


def whole_route_coverage(frame):
    items = whole_route.items_of(frame)
    per_item = items.groupby("item").user_id.nunique()
    return round(100 * float(items["item"].isin(per_item[per_item >= 2].index).mean()), 1)


def measure(frame, cell_m, traces):
    long = cells.items_of(frame, cell_m, traces)
    per_cell = long.drop_duplicates(["item", "user_id"]).groupby("item").size()
    long["shared"] = long["item"].isin(per_cell[per_cell >= 2].index)
    per_run = long.groupby("workout_id").shared.mean()
    spacing_m = 1000 * frame.distance_km / (traces.shape[1] - 1)
    return {
        "cells": int(len(per_cell)),
        "median_cells_per_run": float(long.groupby("workout_id").size().median()),
        "pct_cells_2plus_users": round(100 * float((per_cell >= 2).mean()), 1),
        "pct_interactions_on_shared_cells": round(100 * float(long.shared.mean()), 1),
        "pct_runs_touching_shared_cell": round(100 * float((per_run > 0).mean()), 1),
        "median_pct_of_run_cells_shared": round(100 * float(per_run.median()), 1),
        "pct_runs_spacing_over_cell": round(100 * float((spacing_m > cell_m).mean()), 1),
    }


def main():
    df = paths.load_workouts()
    traces = np.load(paths.TRAJECTORIES)
    assert len(traces) == len(df), "trajectories.npy and workouts.csv are out of step"

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "generated_by": "src/11_cells_profiles.py",
        "whole_route_definition": whole_route.params(),
        "default_cell_m": cells.CELL_M,
        "markets": {},
    }
    for label, frame in [("Copenhagen city label", df[df.city == "Copenhagen"]),
                         ("all data", df)]:
        entry = {
            "workouts": int(len(frame)),
            "users": int(frame.user_id.nunique()),
            "whole_route_coverage_pct": whole_route_coverage(frame),
            "by_cell_m": {},
        }
        print(f"\n{label}: {entry['workouts']:,} runs, {entry['users']} users, "
              f"whole-route coverage {entry['whole_route_coverage_pct']}%")
        for cell_m in SIZES_M:
            m = measure(frame, cell_m, traces)
            entry["by_cell_m"][str(cell_m)] = m
            print(f"  {cell_m:>4} m  " + "  ".join(f"{k}={v}" for k, v in m.items()))
        report["markets"][label] = entry

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
