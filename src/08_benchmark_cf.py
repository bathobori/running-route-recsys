"""08_benchmark_cf.py

Does collaborative filtering beat a popularity baseline on a restricted market?

07_analyse_sharing.py showed that globally almost no two users share a route. The obvious
fallback is to restrict the study to the one place dense enough to try — Copenhagen. This
script runs that fallback end to end so the answer is measured rather than argued.

The item definition is items/whole_route.py and the protocol is common/protocol.py, both
shared with every other research direction, so these scores stay comparable to theirs.

It also reports the **ceiling**: the share of test items that appear anywhere in the
training data. A test item nobody else ever ran cannot be retrieved by any algorithm, so
no model can score above this. It is usually the most informative number here.

Every market entry records the item definition it was measured with, so a later direction
can tell at a glance whether its own numbers are comparable.

Reads  data/workouts.csv
Writes results/baseline/cf_benchmark.json

    python src/08_benchmark_cf.py
"""

import json
import os
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # `common` under python -P

from common import paths
from common.geo import haversine_km
from common.protocol import K, SEED, build_split, ceiling, evaluate, model_scores
from items import whole_route

warnings.filterwarnings("ignore")

OUT = os.path.join(paths.direction("baseline"), "cf_benchmark.json")

CPH = (55.6761, 12.5683)


def main():
    df = paths.load_workouts()
    dist = pd.Series([haversine_km(*CPH, a, b)
                      for a, b in zip(df.start_lat, df.start_lon)], index=df.index)

    markets = {
        "Copenhagen city label": df[df.city == "Copenhagen"],
        "Copenhagen 10 km radius": df[dist <= 10],
        "Copenhagen 20 km radius": df[dist <= 20],
    }

    rng = np.random.default_rng(SEED)
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "generated_by": "src/08_benchmark_cf.py",
        "direction": whole_route.NAME,
        "protocol": {
            "split": "leave-one-out on each user's most recent unique (user, route) pair",
            "ranking": "full ranking over all routes the user has not already run",
            "k": K,
        },
        "markets": {},
    }

    for label, frame in markets.items():
        for cell_m in [1000, 2000]:
            def items_of(f, cell_m=cell_m):
                return whole_route.items_of(f, cell_m=cell_m,
                                            bucket_km=whole_route.BUCKET_KM)

            X, test_item, users, items, n_pairs = build_split(frame, items_of)
            if len(test_item) < 20:
                continue
            reachable = ceiling(X, test_item)

            key = f"{label} / {cell_m} m cells"
            print(f"\n{key}")
            print(f"  {X.shape[0]} users, {X.shape[1]} routes, {n_pairs} unique pairs, "
                  f"{len(test_item)} test cases")
            print(f"  CEILING (test item seen in training): {100*reachable:.1f}%"
                  f"  <- no model can beat this")

            entry = {
                "item_definition": whole_route.params(cell_m=cell_m),
                "users": int(X.shape[0]), "routes": int(X.shape[1]),
                "unique_pairs": int(n_pairs), "test_cases": int(len(test_item)),
                "ceiling_HR": round(reachable, 4), "results": {},
            }
            for name, scores in model_scores(X, rng).items():
                m = evaluate(np.asarray(scores), X, test_item)
                entry["results"][name] = m
                print(f"    {name:14} HR@10={m['HR@10']:.4f}  NDCG@10={m['NDCG@10']:.4f}")
            report["markets"][key] = entry

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
