# Working in this repository

Thesis-wide context and the standing rules are in `../CLAUDE.md`; current state and next
steps in `../STATUS.md`. Read those first. This file covers code conventions only.

**Never `git commit` or `git push` unless asked in that same message.** See `../CLAUDE.md`.

## What this repo is

Code, measurements and figures supporting a master's thesis on running route recommendation.
It is not part of the thesis text. **Figures and measured results are the deliverable**;
prose is kept short on purpose.

## Conventions

- `src/NN_name.py` — numbered in the order they run. A new step takes the next number.
- Scripts **resolve their own paths** from `__file__`, so they run from any directory.
- Every measurement is written to `results/*.json`. **Figures read only those files** — never
  hand-typed numbers. If a figure and an analysis disagree, the parameters drifted apart.
- `02` and `03` accept `--limit N` for a quick test run.
- `05_route_identity.py` writes only with `--save`, and has deliberately never been saved:
  committing to a route definition with a known-low ceiling would be premature. So
  `workouts.csv` carries no `route_id`.

## Data

| | |
|---|---|
| Raw, 21 GB, not in the repo | `../datasets/fitrec/original/` |
| Processed tables | `data/` — generated, gitignored |
| `trajectories.npy` | `(108853, 100, 2)` float32, lat/lon, 100 resampled points per run |
| `workouts.csv` | 108,853 rows; `user_id`, `start_lat/lon`, `end_lat/lon`, `distance_km`, `city`, ... |

Regenerate `data/` by running `src/02` then `03`, `04`, `06` in order. Takes a while; the raw
files are 21 GB and the laptop is CPU-only.

## Figure style

`09_figures.py` holds the palette and the `finish()` helper. Two colours: blue is the
default, orange marks the one element a figure is about. Axes run 0-100% where the magnitude
of a small value is the point. Subtitles are placed with an absolute point offset, not an
axes fraction, so they clear the title at any figure size.

**Titles say what is plotted, never the conclusion.** Groups: `a` dataset, `b` route
identity, `c` benchmark. New work continues the letters.

## Branches

| Branch | For | State |
|---|---|---|
| `main` | the established whole-route baseline | 17 commits, pushed |
| `bag-of-coordinates` | route as an unordered set of grid cells | **empty — no commits yet** |
| `segments` | route as a sequence of OSM way segments | **empty — no commits yet** |

Both directions, their measured evidence and the recommended order are in `../STATUS.md`.

## Gotchas

- **No Parquet** — numpy is pinned at 1.26.4, pyarrow needs >= 2.0. CSV only.
- Run with `python -P`, not `python -I` (the latter hides user site-packages).
- Raw files are Python dict reprs, not JSON: `ast.literal_eval`.
- HR and Meta timestamps disagree by 7-8 hours for the same workout (daylight saving).
  Harmless for ordering, **fatal for time-of-day analysis.**
- `speed` is km/h despite the published schema saying mph, and is present in only 18.8% of
  running records. Use `rec.get("speed")`.
