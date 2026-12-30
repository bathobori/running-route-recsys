# Working in this repository

Thesis-wide context and the standing rules are in `../CLAUDE.md`; current state and next
steps in `../STATUS.md`. Read those first. This file covers code conventions only.

**Never `git commit` or `git push` unless asked in that same message.** See `../CLAUDE.md`.

## What this repo is

Code, measurements and figures supporting a master's thesis on running route recommendation.
It is not part of the thesis text. **Figures and measured results are the deliverable**;
prose is kept short on purpose.

## Research directions

Every direction asks the same question of a different item: **what counts as a thing two
runners can be said to share?** They are kept apart along five axes so that a year from now
it is obvious which direction produced what.

| Direction | Branch | Scripts | Results | Figures | State |
|---|---|---|---|---|---|
| whole route | `main` | `00–09` | `results/baseline/` | `a` `b` `c` | **done, measured** |
| bag of cells | `bag-of-coordinates` | `10–19` | `results/cells/` | `d` | coverage and benchmark measured, no figures yet |
| OSM segments | `segments` | `20–29` | `results/segments/` | `e` | not started |
| LTN / neurosymbolic | — | `30–39` | `results/ltn/` | `f` | scope only, needs segments first |
| comparison of all | `main` | `90–99` | `results/comparison.json` | `z` | after two directions exist |

A direction is developed on its own branch and merged into `main` with `--no-ff` once it has
measured numbers. **The branch is never deleted** — it is the record of what was tried.
Number blocks matter: if two branches each take "the next number" they both take `10`, and
the merge either conflicts or, worse, silently does not.

## Conventions

- `src/NN_name.py` — numbered in the order they run, inside the direction's number block.
- `src/common/` and `src/items/` are packages, not pipeline steps, and carry no number.
  - `common/` is everything a direction must **not** change: paths, geo, the evaluation
    protocol, the figure style. Shared so that two directions' scores stay comparable.
  - `items/` is the one thing a direction **does** change — see `items/__init__.py` for the
    interface. Each direction's module lives on that direction's branch, next to the scripts
    that run it, so `main` only carries item definitions something actually exercises.
- A script that imports `common` needs the two-line `sys.path` bootstrap at its top. Under
  `python -P` the script's own directory is not on `sys.path`, so the import fails without it.
- Scripts **resolve their own paths** through `common/paths.py`, so they run from any
  directory, and a layout change is edited in one place.
- Every measurement is written to `results/<direction>/*.json`. **Figures read only those
  files** — never hand-typed numbers. If a figure and an analysis disagree, the parameters
  drifted apart.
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

Regenerate `data/` by running `src/02` then `03` and `04`, in order. Takes a while; the raw
files are 21 GB and the laptop is CPU-only.

`06_build_tables.py` is **not** part of that sequence as things stand: it reads a `route_id`
column, and `05` has deliberately never been run with `--save`, so `workouts.csv` has none.
It will raise `KeyError: ['route_id'] not in index` until a route definition is settled.

## Figure style

`common/figstyle.py` holds the palette, `style()`, `finish()` and `save()`, so every
direction's figures look the same and a colour means the same thing across them. Two
colours: blue is the default, orange marks the one element a figure is about. Axes run
0-100% where the magnitude of a small value is the point. Subtitles are placed with an
absolute point offset, not an axes fraction, so they clear the title at any figure size.

**Titles say what is plotted, never the conclusion.** The letter prefix says which direction
a figure belongs to — see the table above.

## Gotchas

- **No Parquet** — numpy is pinned at 1.26.4, pyarrow needs >= 2.0. CSV only.
- Run with `python -P`, not `python -I` (the latter hides user site-packages).
- **implicit's BPR is not reproducible on more than one thread.** It trains with HOGWILD
  parallel SGD, so the update order follows thread scheduling and `random_state` does not
  pin it: five runs of identical code gave HR@10 between 0.3115 and 0.3443. `common/protocol.py`
  therefore passes `num_threads=1`. Any new model added there has to be checked the same
  way — run it twice and compare — or the comparison between directions is noise.
- Raw files are Python dict reprs, not JSON: `ast.literal_eval`.
- HR and Meta timestamps disagree by 7-8 hours for the same workout (daylight saving).
  Harmless for ordering, **fatal for time-of-day analysis.**
- `speed` is km/h despite the published schema saying mph, and is present in only 18.8% of
  running records. Use `rec.get("speed")`.
