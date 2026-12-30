"""10_cells_loops.py

How often does a run end where it started?

The whole-route item is (start cell, end cell, distance bucket). For a loop the end repeats
the start, so this measures how much the end coordinate can tell two runs apart.

Reads  data/workouts.csv
Writes results/cells/loops.json

    python src/10_cells_loops.py
"""

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # `common` under python -P

from common import paths
from common.geo import haversine_km

OUT = os.path.join(paths.direction("cells"), "loops.json")


def measure(frame):
    gap_m = 1000 * np.array([haversine_km(a, b, c, d) for a, b, c, d in zip(
        frame.start_lat, frame.start_lon, frame.end_lat, frame.end_lon)])
    relative = gap_m / (1000 * frame.distance_km.values)
    return {
        "workouts": int(len(frame)),
        "median_start_end_gap_m": round(float(np.median(gap_m)), 1),
        "pct_gap_within_100m": round(100 * float((gap_m <= 100).mean()), 1),
        "pct_gap_within_200m": round(100 * float((gap_m <= 200).mean()), 1),
        "pct_gap_within_500m": round(100 * float((gap_m <= 500).mean()), 1),
        "pct_gap_within_10pct_of_distance": round(100 * float((relative <= 0.10).mean()), 1),
    }


def main():
    df = paths.load_workouts()
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "generated_by": "src/10_cells_loops.py",
        "all": measure(df),
        "copenhagen": measure(df[df.city == "Copenhagen"]),
    }
    for label in ("all", "copenhagen"):
        print(label)
        for k, v in report[label].items():
            print(f"  {k:36} {v:,}")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
