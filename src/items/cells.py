"""Direction 2 — a route is the unordered set of grid cells its trace crosses.

One item is one cell, so a workout contributes many rows. Order and visit counts within a
run are dropped: a cell is either crossed or not.

The traces are the 100 resampled points in trajectories.npy, row i belonging to row i of
workouts.csv. `frame` must therefore keep the index it got from paths.load_workouts();
filtering is fine, resetting the index is not.
"""

import numpy as np
import pandas as pd

from common import paths

NAME = "cells"
CELL_M = 200


def cell_ids(traces, cell_m):
    """(runs, points) integer cell ids, rounded exactly as common.geo.cell_fn does."""
    lat = traces[:, :, 0].astype(np.float64)
    lon = traces[:, :, 1].astype(np.float64)
    deg = cell_m / 111_320.0
    f = np.maximum(np.cos(np.radians(lat)), 0.01)
    row = np.rint(lat / deg).astype(np.int64)
    col = np.rint(lon / (deg / f)).astype(np.int64)
    return row * 4_000_000 + col


def items_of(frame, cell_m=CELL_M, traces=None):
    """One row per (workout, distinct cell crossed)."""
    if traces is None:
        traces = np.load(paths.TRAJECTORIES, mmap_mode="r")
    ids = cell_ids(np.asarray(traces[frame.index.values]), cell_m)
    n_points = ids.shape[1]
    long = pd.DataFrame({
        "workout_id": np.repeat(frame.workout_id.values, n_points),
        "user_id": np.repeat(frame.user_id.values, n_points),
        "item": ids.ravel(),
        "start_ts": np.repeat(frame.start_ts.values, n_points),
    })
    return long.drop_duplicates(["workout_id", "item"], ignore_index=True)


def params(cell_m=CELL_M):
    return {"item": "grid cell crossed by the trace (unordered, once per run)",
            "cell_m": cell_m, "points_per_trace": 100}
