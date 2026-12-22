"""Every path in the repository, resolved from this file's own location.

Scripts run from any directory, and a layout change is edited here instead of in ten
places.
"""

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")
SAMPLES = os.path.join(ROOT, "samples")

# The raw FitRec files are 21 GB and live beside the repository, never inside it.
RAW = os.path.join(os.path.dirname(ROOT), "datasets", "fitrec", "original")

META = os.path.join(DATA, "meta.csv")
WORKOUTS = os.path.join(DATA, "workouts.csv")
TRAJECTORIES = os.path.join(DATA, "trajectories.npy")


def direction(name):
    """results/<name>/ — one folder per research direction, created on demand."""
    path = os.path.join(RESULTS, name)
    os.makedirs(path, exist_ok=True)
    return path


def load_workouts():
    """The processed run table: 108,853 rows, one per clean running workout."""
    return pd.read_csv(WORKOUTS)
