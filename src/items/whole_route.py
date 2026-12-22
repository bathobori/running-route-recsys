"""Direction 1 — a route is a whole trace.

Two runs are the same item when they start in the same grid cell, end in the same grid
cell and cover the same distance to within one bucket. This is the definition the
baseline was measured with, and the reason its ceiling is low: at these defaults 96.6% of
the routes it produces were run by exactly one person. The figure moves with the bucket —
at 0.5 km buckets, which is what 07's sweep and figure b2 use, it is 97.1% — so never quote
a single-user share without naming both knobs.

Defaults are the ones used throughout the baseline: 1 km cells, 1 km distance buckets.
"""

import pandas as pd

from common.geo import route_ids

NAME = "whole_route"
CELL_M = 1000
BUCKET_KM = 1.0


def items_of(frame, cell_m=CELL_M, bucket_km=BUCKET_KM):
    """One item per workout."""
    return pd.DataFrame({
        "user_id": frame.user_id.values,
        "item": route_ids(frame, cell_m, bucket_km),
        "start_ts": frame.start_ts.values,
    })


def params(cell_m=CELL_M, bucket_km=BUCKET_KM):
    return {"item": "whole route (start cell, end cell, distance bucket)",
            "cell_m": cell_m, "distance_bucket_km": bucket_km}
