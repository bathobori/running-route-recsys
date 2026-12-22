"""Distance and grid helpers.

The grid is what turns unique GPS traces into shareable items, so every direction that
rounds coordinates must round them the same way. These functions were previously copied
into 05, 07, 08 and 09; the copies had drifted apart in signature but not yet in
behaviour.

The divisor is written as `cell_m / 111_320.0` on purpose. Any algebraically equal
rewrite can land on a different float in the last bit, and a point sitting exactly on a
cell boundary would then round the other way, changing route ids.
"""

import math

import pandas as pd

EARTH_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_KM * math.asin(math.sqrt(h))


def cell_fn(cell_m):
    """A function rounding (lat, lon) onto a metric grid of the given cell size.

    Longitude degrees shrink towards the poles, so they are corrected by cos(latitude).
    """
    deg = cell_m / 111_320.0        # one degree of latitude is about 111.32 km

    def cell(lat, lon):
        f = max(math.cos(math.radians(lat)), 0.01)
        return (round(lat / deg), round(lon / (deg / f)))

    return cell


def grid(frame, cell_m):
    """Start and end points of every row, rounded onto the grid."""
    cell = cell_fn(cell_m)
    return ([cell(a, b) for a, b in zip(frame.start_lat, frame.start_lon)],
            [cell(a, b) for a, b in zip(frame.end_lat, frame.end_lon)])


def route_ids(frame, cell_m, bucket_km):
    """Collapse traces onto route ids: start cell, end cell, distance bucket."""
    starts, ends = grid(frame, cell_m)
    keys = list(zip(starts, ends, (frame.distance_km / bucket_km).round()))
    return pd.factorize(pd.Series(keys, dtype="object"))[0]
