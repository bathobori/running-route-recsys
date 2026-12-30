# Findings

Sections 1-4 (whole route) reproduce with `src/07_analyse_sharing.py` and
`src/08_benchmark_cf.py`, numbers in [results/baseline/](../results/baseline/). Section 5
(bag of cells) reproduces with `src/10` to `src/13`, numbers in
[results/cells/](../results/cells/). Figures listed in [figures.md](figures.md).

---

## What was established

The running-route literature works either on very small samples with explicit ratings
(11–34 runners) or jumps to heart-rate-driven neural models. **The plain collaborative
filtering baseline had never been measured on a large implicit geographic dataset.** It has
now been, end to end, and the limit is quantified.

## 1 — Route identity is the binding constraint

FitRec stores unique GPS traces, not routes, so similar traces have to be collapsed onto a
shared route id before collaborative filtering is possible. Swept over five grid resolutions
and four key definitions, with a 0.5 km distance bucket throughout:

| Grid cell | Routes | Mean users/route | Interaction coverage |
|---|---|---|---|
| 100 m | 75,591 | 1.01 | 3.0% |
| 200 m | 66,619 | 1.02 | 3.7% |
| 500 m | 57,034 | 1.03 | 5.2% |
| 1000 m | 51,602 | 1.04 | 7.3% |
| 2000 m | 45,786 | 1.07 | 11.8% |

**Twentyfold coarsening moves the mean from 1.01 to 1.07.** At 2 km the cell is larger than
most of the parks people run in, so the parameter space is exhausted. Even at that
resolution 95.4% of routes were run by exactly one person.

Loosening what must match helps but costs meaning — at "same start cell only" coverage
reaches 25.2%, but the item is then a neighbourhood, not a route.

## 2 — The cause is geographic dispersion

| | |
|---|---|
| Distinct cities | 4,951 |
| Cities with exactly one user | **3,743 (75.6%)** |
| Share of all runs in those cities | 37.4% |
| Cities with ≥10 users | 67 |

Three quarters of the cities hold a single person's training log. Those runs cannot
contribute to collaborative filtering even in principle.

Ranking cities by run count misleads: Prešov has 1,465 runs from one user. The ranking that
matters is by user count, which puts **Copenhagen (89 users) ahead of Aarhus (47)** — Aarhus
had been assumed to have around 100.

Merging districts into a wider metro area makes it worse: a larger radius gathers users but
gathers area faster, so coverage falls from 36.4% at 10 km to 26.4% at 35 km.

## 3 — On the densest market, counting wins

Copenhagen, 61 evaluable users, leave-one-out, full ranking. A route here is a 1 km start
cell, a 1 km end cell and a 1 km distance bucket — a coarser bucket than the sweep above,
which is why the two sets of route counts differ:

| Model | HR@10 | NDCG@10 |
|---|---|---|
| **MostPopular** | **0.377** | 0.218 |
| BPR | 0.344 | 0.199 |
| ALS | 0.115 | 0.044 |
| SVD | 0.082 | 0.031 |
| ItemKNN | 0.033 | 0.019 |
| Random | 0.016 | 0.016 |

Three things follow.

**Counting is not beaten, but it is not clearly ahead either.** Across the six market and
grid configurations, MostPopular leads in three, BPR in one, and two are exact ties on
HR@10. In the headline market the gap between them is 0.0327 — two users out of 61, and
smaller than BPR's own run-to-run spread (see Known limitations). The defensible claim is
that **the two are indistinguishable here**, and that a model with no personalisation
whatsoever is among the best, which is the point.

**SVD, the originally planned method, reaches about a fifth of the baseline.** A direct,
measured case for not using it.

**BPR is four times better than SVD** and is the best of the collaborative filtering models.
Preferring it over SVD was the right call. The separation that is real is not MostPopular
over BPR; it is both of them over ALS, SVD and ItemKNN.

## 4 — The ceiling explains why

Only **67%** of Copenhagen test cases are routes that appear anywhere in the training data. A
third of them could not have been retrieved by any algorithm — there is nothing to learn them
from. In the widest market tested the ceiling is 44%.

**Most of the gap between the models and perfect accuracy is absent data, not model error.**
That reframes the result: the algorithms are not underperforming, they are operating against a
hard upper bound.

> One caveat worth stating explicitly: coarser grids improve every metric, because more
> genuinely different runs get declared the same route. The apparent gain is the metric
> rewarding a loss of precision, so grid size should not be tuned for better numbers.

---

## 5 — Grid cells as items: sharing rises, recommendation does not

Here a run is the unordered set of 200 m grid cells its trace crosses. Collaborative
filtering is trained on `user x cell`, but whole routes are still what gets ranked, on the
same test cases and candidates as section 3.

### Loops

82.9% of runs end within 10% of their distance from where they started, and the median
start-end gap is 66 m (Copenhagen: 76.1%, 94 m). The end cell of the whole-route item mostly
repeats the start cell (`d1`).

### Coverage

| Interaction coverage | Whole route (1 km cells, 1 km buckets) | 200 m cells |
|---|---|---|
| Copenhagen, 89 users | 58.9% | **94.9%** |
| All data, 854 users | 8.7% | 34.2% |

In Copenhagen the median run has all of its cells shared, and the figure barely depends on
cell size (93.3% at 100 m, 97.9% at 1 km). Across all data it stays low: **a smaller item
helps within a market and does not remove geographic dispersion** (`d2`, `d3`).

### Ranking routes from cell scores

A cell model scores cells, so a rule is needed to score a route. Six were fixed before any of
them was compared. Copenhagen, 61 test cases, route profiles built from training runs only,
best of five models per cell of the table; the best whole-route model is at **0.377**.

| Route score | HR@10 | HR@10, IDF |
|---|---|---|
| mean cell score | 0.082 | 0.098 |
| sum of cell scores | 0.262 | 0.262 |
| cosine with the route profile | 0.279 | 0.344 |
| mean cell score + route popularity | 0.377 | 0.344 |

- **No rule clearly beats the whole-route baseline.** At 200 m the best one ties it, by adding
  route popularity, which is what the baseline already counts. At 500 m the same rule reaches
  0.393, one test case above, well within noise (95% CI of the difference -0.033 to +0.066).
- **The rule matters as much as the item.** Mean scoring alone would suggest that cells fail
  badly (`d5`); sum and cosine close most of that gap (`d6`).
- **No sign of useful personalisation.** Under sum and cosine the best cell model is
  MostPopular.

The two distance-filtered rules are not informative. Only 13 of the 61 test routes lie within
25% of the user's median training distance, so the filter also collapses the whole-route
baseline, from 0.377 to 0.082 (`d8`). The held-out route is each user's latest *new* one, and
these tend to be of an unusual length.

### The ceiling

With profiles from training runs, a route nobody else ran still has no profile, so the 67%
ceiling of section 4 is unchanged. It disappears only if the geometry of every candidate
route is assumed known. That is reasonable for a deployed recommender, but for a route run
only by the test user the profile is then the held-out trace itself. Under this assumption
and mean scoring, the 20 km market reaches 0.231 against 0.164 for the best whole-route
model; against whole-route MostPopular (0.144) the difference is not significant (95% CI
-0.029 to +0.193), and it is one of many variants (`d7`).

---

## Where this goes next

Two causes combine, and only one is open to change.

| Cause | Changeable |
|---|---|
| Runners are spread across 4,951 cities | No — this is the data |
| **Whole-route matching is all-or-nothing** | **Yes — this was a design choice** |

Two people running the same stretch of riverside path from different streets, over different
distances, currently share nothing. `b8_overlaid_routes` shows this directly: Copenhagen runs
form clearly shared corridors, while complete end-to-end routes rarely coincide.

**A smaller item was the natural refinement, and grid cells have now tested its cheap form**
(section 5): sharing rises sharply within a market, ranking accuracy does not. Higher
coverage on its own is therefore not a reason to expect better recommendations.

Map-matching the traces onto the OpenStreetMap network and treating each traversed
**segment** as the item remains open. OSM already stores the network split at intersections,
each segment carrying a stable id and tags such as `lit`, `surface` and `highway`. Those tags
are what a safety- or comfort-oriented extension would need. The case for segments now rests
on what they describe, more than on the sharing they add.

It introduces a design question of its own: if the item is a segment, a recommendation still
has to be a runnable route, so reconstructing one from scored segments is an open step.

Pipeline steps 05 and 06 are deliberately not finalised until this is settled — committing to
a route definition already shown to have a low ceiling would be premature.

## Known limitations

**Test sets are small**, 61 to 104 users, so only large gaps are meaningful. MostPopular over
SVD is large; the gap between MostPopular and BPR is one or two users either way.

**BPR's training is noisy at this scale.** Five runs of identical code, same seed, gave
HR@10 between 0.3115 and 0.3443 on the headline market — a spread of 0.033, which is as
large as its distance to MostPopular. The cause is implicit's HOGWILD parallel SGD, whose
update order follows thread scheduling; `common/protocol.py` now pins it to one thread so
the reported number is at least reproducible. Reproducible is not the same as precise: the
underlying variance is real, and any claim that one of these two models beats the other
would be reading noise.

**No hyperparameter tuning** — partly deliberate, since RQ1 asks for an un-optimised
benchmark, but the gap is wide enough that tuning would not close it.

**A single split.** Section 5 reports paired bootstrap intervals against the baseline, not
corrected for the number of variants; sections 3 and 4 have none.

**Traces are 100 resampled points.** At 200 m cells, 10.2% of Copenhagen runs have points
spaced wider than a cell (`d4`), so some crossed cells are missed.

**Cells carry no order or distance.** Only 200 m and 500 m cells and a fixed list of scoring
rules were benchmarked.

**The sample is ~92% male**, so it cannot support conclusions about women runners.
