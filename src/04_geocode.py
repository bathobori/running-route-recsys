"""04_geocode.py

Reverse geocodes each run's start point and adds the city and country columns in place.

Reads and rewrites data/workouts.csv

    python src/04_geocode.py
"""

import os
import pandas as pd
import reverse_geocoder as rg

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # `common` under python -P

from common import paths

PATH = paths.WORKOUTS


def main():
    df = pd.read_csv(PATH)
    res = rg.search(list(zip(df.start_lat, df.start_lon)))   # offline, fast in batch

    df["city"] = [r["name"] for r in res]
    df["country"] = [r["cc"] for r in res]
    df.to_csv(PATH, index=False)

    print(df.country.value_counts().head(10))
    print(df.city.value_counts().head(15))


# reverse_geocoder spawns worker processes. On Windows each worker re-imports the
# main module, so without this guard the script restarts itself recursively.
if __name__ == "__main__":
    main()
