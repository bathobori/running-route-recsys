"""12_cells_benchmark.py

Does learning on grid cells recommend routes better than learning on whole routes?

CF is trained on a binary user x cell matrix, but the thing ranked is still a whole route,
so the scores are directly comparable with 08:

  split       exactly 08's: the same (user, route) test pairs. Every run the user has on
              the test route is removed before the cell matrix is built.
  candidates  exactly 08's routes, with the same already-run mask
  metric      common.protocol.evaluate, unchanged

A route's score is the mean cell score over its profile (the share of its runs crossing
each cell). Two profile sources are reported:

  train       only training runs. A route nobody else ran has no profile and cannot be
              retrieved, so the ceiling is the same as the baseline's.
  catalogue   all runs of the route, i.e. its geometry is assumed known, as for any route
              one could recommend. Which user ran it is still unseen by the model. For a
              route only the test user ran, the profile is the held-out trace itself.

Each is computed plain and with IDF weights that damp cells many users cross.
The baseline is recomputed on the same split and checked against cf_benchmark.json.

Reads  data/workouts.csv, data/trajectories.npy, results/baseline/cf_benchmark.json
Writes results/cells/cf_benchmark.json

    python src/12_cells_benchmark.py
"""

import json
import os
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # `common` under python -P

from common import paths
from common.geo import haversine_km
from common.protocol import K, SEED, build_split, ceiling, evaluate, model_scores
from items import cells, whole_route

warnings.filterwarnings("ignore")

OUT = os.path.join(paths.direction("cells"), "cf_benchmark.json")
BASELINE = os.path.join(paths.direction("baseline"), "cf_benchmark.json")

CPH = (55.6761, 12.5683)
ROUTE_CELL_M = 1000
SIZES_M = [200, 500]
BOOTSTRAP = 10_000


def hits(scores, X, test_item):
    """Per-user hit (0/1), obtained from the shared evaluate one user at a time."""
    return np.array([evaluate(scores, X, {u: t})[f"HR@{K}"] for u, t in test_item.items()])


def interval(diff):
    """95% paired bootstrap interval of the mean per-user difference."""
    rng = np.random.default_rng(SEED)
    means = diff[rng.integers(0, len(diff), (BOOTSTRAP, len(diff)))].mean(axis=1)
    return [round(float(v), 4) for v in np.percentile(means, [2.5, 97.5])]


def binary(rows, cols, shape):
    m = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)
    m.data[:] = 1.0
    return m


def run_market(frame, traces):
    frame = frame.copy()                      # index kept: it addresses the traces
    frame["route"] = whole_route.items_of(frame, cell_m=ROUTE_CELL_M).item.values

    def items_of(f):
        return pd.DataFrame({"user_id": f.user_id, "item": f.route, "start_ts": f.start_ts})

    X, test_item, users, routes, _ = build_split(frame, items_of)

    runs = frame[frame.user_id.isin(users)]
    u = runs.user_id.map(users).values
    r = runs.route.map(routes).values
    held_out = np.array([test_item[a] == b for a, b in zip(u, r)])

    # the training runs must reproduce 08's training matrix exactly
    assert (binary(u[~held_out], r[~held_out], X.shape) != X).nnz == 0

    baseline = {}
    for name, scores in model_scores(X, np.random.default_rng(SEED)).items():
        baseline[name] = (evaluate(np.asarray(scores), X, test_item),
                          hits(np.asarray(scores), X, test_item))

    entry = {
        "users": int(X.shape[0]), "routes": int(X.shape[1]),
        "test_cases": len(test_item),
        "ceiling_HR_train_profiles": round(ceiling(X, test_item), 4),
        "whole_route": {n: m for n, (m, _) in baseline.items()},
        "by_cell_m": {},
    }
    reference = baseline["MostPopular"][1]

    for cell_m in SIZES_M:
        long = cells.items_of(runs, cell_m, traces)
        run_pos = pd.Series(np.arange(len(runs)), index=runs.workout_id.values)
        pos = run_pos.loc[long.workout_id.values].values
        train = ~held_out[pos]

        columns = {c: i for i, c in enumerate(np.unique(long["item"].values[train]))}
        col = long["item"].map(columns)
        known = col.notna().values            # cells seen in training
        col = col.fillna(-1).astype(int).values

        C = binary(u[pos][train], col[train], (len(users), len(columns)))
        users_per_cell = np.asarray(C.sum(axis=0)).ravel()
        idf = np.log(len(users) / users_per_cell)

        scores_by_model = model_scores(C, np.random.default_rng(SEED))
        scores_by_model.pop("Random")         # random over routes is in the baseline

        size = {"cells": len(columns), "variants": {}}
        for source, use in [("train", train & known), ("catalogue", known)]:
            # runs crossing each cell, per route, divided by the route's run count
            crossing = sp.csr_matrix(
                (np.ones(use.sum()), (col[use], r[pos][use])),
                shape=(len(columns), len(routes)))
            used_runs = ~held_out if source == "train" else np.ones(len(runs), bool)
            n_runs = np.bincount(r[used_runs], minlength=len(routes))
            P = crossing @ sp.diags(1.0 / np.maximum(n_runs, 1))

            for weighting, w in [("plain", np.ones(len(columns))), ("idf", idf)]:
                W = sp.diags(w) @ P
                total = np.asarray(W.sum(axis=0)).ravel()
                empty = total == 0
                W = W @ sp.diags(1.0 / np.where(empty, 1.0, total))

                out = {}
                for name, s in scores_by_model.items():
                    route_scores = np.asarray((W.T @ np.asarray(s).T).T)
                    route_scores[:, empty] = -np.inf
                    h = hits(route_scores, X, test_item)
                    m = evaluate(route_scores, X, test_item)
                    m["HR_minus_whole_route_MostPopular_95ci"] = interval(h - reference)
                    out[name] = m
                size["variants"][f"{source} / {weighting}"] = out
        entry["by_cell_m"][str(cell_m)] = size
    return entry


def main():
    df = paths.load_workouts()
    traces = np.load(paths.TRAJECTORIES)
    with open(BASELINE, encoding="utf-8") as f:
        committed = json.load(f)["markets"]

    dist = pd.Series([haversine_km(*CPH, a, b)
                      for a, b in zip(df.start_lat, df.start_lon)], index=df.index)
    markets = {
        "Copenhagen city label": df[df.city == "Copenhagen"],
        "Copenhagen 10 km radius": df[dist <= 10],
        "Copenhagen 20 km radius": df[dist <= 20],
    }

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "generated_by": "src/12_cells_benchmark.py",
        "direction": cells.NAME,
        "route_definition": whole_route.params(cell_m=ROUTE_CELL_M),
        "item_definitions": [cells.params(m) for m in SIZES_M],
        "k": K,
        "markets": {},
    }

    for label, frame in markets.items():
        entry = run_market(frame, traces)
        # same split and code as 08, so the learned models must match what it committed
        old = committed[f"{label} / {ROUTE_CELL_M} m cells"]["results"]
        for name in old:
            if name != "Random":
                assert entry["whole_route"][name] == old[name], (label, name)

        report["markets"][label] = entry
        print(f"\n{label}: {entry['users']} users, {entry['routes']} routes, "
              f"ceiling {entry['ceiling_HR_train_profiles']}")
        for name, m in entry["whole_route"].items():
            print(f"  whole route            {name:12} HR={m['HR@10']:.3f} NDCG={m['NDCG@10']:.3f}")
        for size, block in entry["by_cell_m"].items():
            for variant, results in block["variants"].items():
                for name, m in results.items():
                    lo, hi = m["HR_minus_whole_route_MostPopular_95ci"]
                    print(f"  {size:>3} m {variant:17} {name:12} HR={m['HR@10']:.3f} "
                          f"NDCG={m['NDCG@10']:.3f}  diff CI [{lo:+.3f}, {hi:+.3f}]")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
