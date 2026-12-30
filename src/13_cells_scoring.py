"""13_cells_scoring.py

Is 12's result about cells, or about the one rule it used to turn cell scores into route
scores? This repeats the benchmark under a list of rules fixed before any of them was run.
Every rule and every model is reported; none is tuned.

Scoring rules (s = a user's cell scores, p = a route's profile)
  mean          s.p / sum(p)        the rule used by 12
  sum           s.p                 longer routes collect more
  cosine        s.p / |p|
  popularity    z(mean) + z(log(1 + training users of the route)), z over the candidates
  mean+dist     mean, candidates limited to the distance filter
  cosine+dist   cosine, candidates limited to the distance filter

Distance filter: the route's mean distance lies within 25% of the median distance of the
user's training runs. The test run is not used. The whole-route baseline is also reported
with the same filter, and a filtered rule is only compared against the filtered baseline.

Primary setting: Copenhagen city label, 200 m cells, training-run profiles.
The reference for each interval is the best whole-route model of the same market and
filter, picked by HR@10 on the test cases, which favours the baseline.

Split, candidates, profile sources and IDF weights are those of 12.

Reads  data/workouts.csv, data/trajectories.npy
Writes results/cells/scoring_rules.json

    python src/13_cells_scoring.py
"""

import importlib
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
from common.protocol import K, SEED, build_split, evaluate, model_scores
from items import cells, whole_route

bench = importlib.import_module("12_cells_benchmark")
warnings.filterwarnings("ignore")

OUT = os.path.join(paths.direction("cells"), "scoring_rules.json")
RULES = ["mean", "sum", "cosine", "popularity", "mean+dist", "cosine+dist"]
TOLERANCE = 0.25


def per_user(scores, X, test_item):
    """(users, 2) array of HR and NDCG. A test route that was filtered out is a miss."""
    rows = []
    for u, t in test_item.items():
        if np.isneginf(scores[u, t]):
            rows.append((0.0, 0.0))
        else:
            m = evaluate(scores, X, {u: t})
            rows.append((m[f"HR@{K}"], m[f"NDCG@{K}"]))
    return np.array(rows)


def zscore(scores, valid):
    """Row-wise z-score over the valid columns."""
    part = scores[:, valid]
    std = part.std(axis=1, keepdims=True)
    return (scores - part.mean(axis=1, keepdims=True)) / np.where(std == 0, 1.0, std)


def run_market(frame, traces):
    frame = frame.copy()                      # index kept: it addresses the traces
    frame["route"] = whole_route.items_of(frame, cell_m=bench.ROUTE_CELL_M).item.values

    def items_of(f):
        return pd.DataFrame({"user_id": f.user_id, "item": f.route, "start_ts": f.start_ts})

    X, test_item, users, routes, _ = build_split(frame, items_of)
    runs = frame[frame.user_id.isin(users)]
    u = runs.user_id.map(users).values
    r = runs.route.map(routes).values
    held_out = np.array([test_item[a] == b for a, b in zip(u, r)])

    # distance filter: users x routes, True where the route is of a usual length
    route_km = np.bincount(r, weights=runs.distance_km.values) / np.bincount(r)
    user_km = (pd.Series(runs.distance_km.values[~held_out])
               .groupby(u[~held_out]).median().sort_index().values)
    usual = np.abs(route_km[None, :] - user_km[:, None]) <= TOLERANCE * user_km[:, None]

    popularity = np.log1p(np.asarray(X.sum(axis=0)).ravel())

    baseline, reference = {}, {}
    scored = {n: np.asarray(s, dtype=float)
              for n, s in model_scores(X, np.random.default_rng(SEED)).items()}
    for filt, mask in [("unfiltered", None), ("dist", usual)]:
        values = {n: per_user(s if mask is None else np.where(mask, s, -np.inf), X, test_item)
                  for n, s in scored.items()}
        best = max(values, key=lambda n: tuple(values[n].mean(axis=0)))
        reference[filt] = values[best][:, 0]
        baseline[filt] = {
            "best": best,
            "models": {n: {"HR@10": round(float(v[:, 0].mean()), 4),
                           "NDCG@10": round(float(v[:, 1].mean()), 4)}
                       for n, v in values.items()},
        }

    entry = {"users": int(X.shape[0]), "routes": int(X.shape[1]),
             "test_cases": len(test_item),
             "median_candidates_after_filter": float(np.median(usual.sum(axis=1))),
             "test_routes_passing_filter": int(sum(usual[a, t] for a, t in test_item.items())),
             "whole_route": baseline, "by_cell_m": {}}

    for cell_m in bench.SIZES_M:
        long = cells.items_of(runs, cell_m, traces)
        run_pos = pd.Series(np.arange(len(runs)), index=runs.workout_id.values)
        pos = run_pos.loc[long.workout_id.values].values
        train = ~held_out[pos]
        columns = {c: i for i, c in enumerate(np.unique(long["item"].values[train]))}
        col = long["item"].map(columns)
        known = col.notna().values
        col = col.fillna(-1).astype(int).values

        C = bench.binary(u[pos][train], col[train], (len(users), len(columns)))
        idf = np.log(len(users) / np.asarray(C.sum(axis=0)).ravel())
        by_model = model_scores(C, np.random.default_rng(SEED))
        by_model.pop("Random")

        variants = {}
        for source, use in [("train", train & known), ("catalogue", known)]:
            crossing = sp.csr_matrix(
                (np.ones(use.sum()), (col[use], r[pos][use])),
                shape=(len(columns), len(routes)))
            used_runs = ~held_out if source == "train" else np.ones(len(runs), bool)
            n_runs = np.bincount(r[used_runs], minlength=len(routes))
            P = crossing @ sp.diags(1.0 / np.maximum(n_runs, 1))

            for weighting, w in [("plain", np.ones(len(columns))), ("idf", idf)]:
                W = sp.csr_matrix(sp.diags(w) @ P)
                l1 = np.asarray(W.sum(axis=0)).ravel()
                l2 = np.sqrt(np.asarray(W.multiply(W).sum(axis=0)).ravel())
                empty = l1 == 0
                l1[empty], l2[empty] = 1.0, 1.0

                rules = {rule: {} for rule in RULES}
                for name, s in by_model.items():
                    total = np.asarray((W.T @ np.asarray(s, dtype=float).T).T)
                    mean, cosine = total / l1, total / l2
                    options = {
                        "mean": mean, "sum": total, "cosine": cosine,
                        "popularity": zscore(mean, ~empty)
                                      + zscore(np.tile(popularity, (len(users), 1)), ~empty),
                        "mean+dist": np.where(usual, mean, -np.inf),
                        "cosine+dist": np.where(usual, cosine, -np.inf),
                    }
                    for rule, scores in options.items():
                        scores = np.where(empty, -np.inf, scores)
                        v = per_user(scores, X, test_item)
                        filt = "dist" if rule.endswith("+dist") else "unfiltered"
                        rules[rule][name] = {
                            "HR@10": round(float(v[:, 0].mean()), 4),
                            "NDCG@10": round(float(v[:, 1].mean()), 4),
                            "HR_minus_best_whole_route_95ci":
                                bench.interval(v[:, 0] - reference[filt]),
                        }
                variants[f"{source} / {weighting}"] = rules
        entry["by_cell_m"][str(cell_m)] = {"cells": len(columns), "variants": variants}
    return entry


def main():
    df = paths.load_workouts()
    traces = np.load(paths.TRAJECTORIES)
    dist = pd.Series([haversine_km(*bench.CPH, a, b)
                      for a, b in zip(df.start_lat, df.start_lon)], index=df.index)
    markets = {
        "Copenhagen city label": df[df.city == "Copenhagen"],
        "Copenhagen 10 km radius": df[dist <= 10],
        "Copenhagen 20 km radius": df[dist <= 20],
    }
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "generated_by": "src/13_cells_scoring.py",
        "direction": cells.NAME,
        "rules": RULES,
        "distance_tolerance": TOLERANCE,
        "markets": {},
    }
    for label, frame in markets.items():
        entry = report["markets"][label] = run_market(frame, traces)
        print(f"\n{label}: {entry['test_cases']} test cases, "
              f"{entry['test_routes_passing_filter']} pass the distance filter")
        for filt, b in entry["whole_route"].items():
            print(f"  whole route {filt:10} best {b['best']:11} {b['models'][b['best']]}")
        # best model per rule, variant and cell size; the JSON has every model
        for size, block in entry["by_cell_m"].items():
            for variant, rules in block["variants"].items():
                for rule, models in rules.items():
                    n = max(models, key=lambda k: (models[k]["HR@10"], models[k]["NDCG@10"]))
                    lo, hi = models[n]["HR_minus_best_whole_route_95ci"]
                    print(f"  {size:>3} m {variant:17} {rule:11} {n:11} "
                          f"HR={models[n]['HR@10']:.3f}  CI [{lo:+.3f}, {hi:+.3f}]")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
