"""05_route_identity.py

Assigns a route_id by matching start cell, end cell and distance bucket, so that similar
GPS traces collapse onto one item. Reports the resulting sharing and writes nothing
unless --save is given.

Reads data/workouts.csv, and rewrites it only with --save

    python src/05_route_identity.py [--cell-m M] [--dist-bucket KM] [--save]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # `common` under python -P

from common import paths
from common.geo import route_ids

ap = argparse.ArgumentParser()
ap.add_argument("--cell-m", type=float, default=200)        # grid cell in metres
ap.add_argument("--dist-bucket", type=float, default=0.5)   # distance bucket in km
ap.add_argument("--save", action="store_true")              # only this writes to disk
args = ap.parse_args()

df = paths.load_workouts()
df["route_id"] = route_ids(df, args.cell_m, args.dist_bucket)

g = df.groupby("route_id").agg(n_workouts=("workout_id", "size"),
                               n_users=("user_id", "nunique"))
print(f"cell={args.cell_m} m, bucket={args.dist_bucket} km")
print(f"  routes        : {len(g)}")
print(f"  mean n_users  : {g.n_users.mean():.2f}")
print(f"  >=2 users     : {(g.n_users >= 2).sum()} routes "
      f"({100*(g.n_users >= 2).mean():.1f}%)")

if args.save:
    df.to_csv(paths.WORKOUTS, index=False)
    print("  saved.")
