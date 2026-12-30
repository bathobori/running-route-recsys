"""14_cells_figures.py

Renders the d figures: the bag-of-cells direction.

Reads  results/cells/loops.json, profiles.json, cf_benchmark.json, scoring_rules.json
Writes results/figures/d*.png

    python src/14_cells_figures.py
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # `common` under python -P

from common import paths
from common.figstyle import DIM, INK, INK_2, MUTED, S1, S2, finish, save, style

CPH = "Copenhagen city label"
MARKETS = [CPH, "Copenhagen 10 km radius", "Copenhagen 20 km radius"]
MARKET_LABELS = ["Copenhagen\ncity label", "10 km radius", "20 km radius"]
MODELS = ["Random", "MostPopular", "ItemKNN", "ALS", "BPR", "SVD"]
SIZES = [100, 200, 500, 1000]
PRIMARY = "train / plain"
IDF = "train / idf"


def load(name):
    with open(os.path.join(paths.direction("cells"), name), encoding="utf-8") as f:
        return json.load(f)


def grouped(ax, categories, series, top, fmt="{:.1f}"):
    """Vertical bars side by side. series: (label, values in %, colour)."""
    x = np.arange(len(categories))
    width = 0.8 / len(series)
    for i, (label, values, color) in enumerate(series):
        pos = x + (i - (len(series) - 1) / 2) * width
        ax.bar(pos, values, width * 0.92, color=color, label=label)
        for p, v in zip(pos, values):
            ax.text(p, v + top * 0.012, fmt.format(v), ha="center", va="bottom",
                    color=INK_2, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, top)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.legend(fontsize=10, labelcolor=INK_2, loc="upper left", bbox_to_anchor=(1.0, 1.0))


def d1_loops(loops):
    keys = ["pct_gap_within_100m", "pct_gap_within_200m", "pct_gap_within_500m",
            "pct_gap_within_10pct_of_distance"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    grouped(ax, ["within 100 m", "within 200 m", "within 500 m", "within 10% of\nrun distance"],
            [("All data", [loops["all"][k] for k in keys], S1),
             ("Copenhagen", [loops["copenhagen"][k] for k in keys], S2)], 100)
    finish(ax, "Runs by distance between start and end point",
           f"All data {loops['all']['workouts']:,} runs, "
           f"Copenhagen {loops['copenhagen']['workouts']:,} runs")
    save(fig, "d1_start_end_gap.png")


def d2_cell_size(profiles):
    fig, ax = plt.subplots(figsize=(9, 5))
    for market, label, color in [(CPH, "Copenhagen", S2), ("all data", "All data", S1)]:
        m = profiles["markets"][market]
        v = [m["by_cell_m"][str(s)]["pct_interactions_on_shared_cells"] for s in SIZES]
        ax.plot(range(len(SIZES)), v, marker="o", color=color, linewidth=2,
                label=f"{label}, cells")
        for i, y in enumerate(v):
            ax.annotate(f"{y:.1f}%", (i, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", color=INK_2, fontsize=9.5)
        ref = m["whole_route_coverage_pct"]
        ax.axhline(ref, color=color, linewidth=1.3, linestyle="--",
                   label=f"{label}, whole route ({ref:.1f}%)")
    ax.set_xticks(range(len(SIZES)))
    ax.set_xticklabels([f"{s} m" for s in SIZES])
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.legend(fontsize=10, labelcolor=INK_2, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    finish(ax, "Interaction coverage by cell size",
           "Share of interactions on an item used by at least two users", xlabel="Cell size")
    save(fig, "d2_coverage_vs_cell_size.png")


def d3_coverage(profiles):
    markets = [profiles["markets"][CPH], profiles["markets"]["all data"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    grouped(ax, [f"Copenhagen\n{markets[0]['users']} users", f"All data\n{markets[1]['users']} users"],
            [("Whole route", [m["whole_route_coverage_pct"] for m in markets], S1),
             ("200 m cells", [m["by_cell_m"]["200"]["pct_interactions_on_shared_cells"]
                              for m in markets], S2)], 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    finish(ax, "Interaction coverage by item definition",
           "Whole route: 1 km cells, 1 km distance buckets")
    save(fig, "d3_coverage_route_vs_cells.png")


def d4_spacing(profiles):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    grouped(ax, [f"{s} m" for s in SIZES],
            [(label, [profiles["markets"][k]["by_cell_m"][str(s)]["pct_runs_spacing_over_cell"]
                      for s in SIZES], color)
             for k, label, color in [("all data", "All data", S1), (CPH, "Copenhagen", S2)]], 55)
    finish(ax, "Runs whose point spacing exceeds the cell size",
           "Each trace has 100 resampled points", xlabel="Cell size")
    save(fig, "d4_point_spacing.png")


def d5_models(bench):
    e = bench["markets"][CPH]
    variants = e["by_cell_m"]["200"]["variants"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    cell_models = MODELS[1:]
    grouped(ax, cell_models,
            [("Whole route", [e["whole_route"][m]["HR@10"] * 100 for m in cell_models], S1),
             ("200 m cells", [variants[PRIMARY][m]["HR@10"] * 100 for m in cell_models], S2),
             ("200 m cells, IDF", [variants[IDF][m]["HR@10"] * 100 for m in cell_models], DIM)],
            50)
    finish(ax, "HR@10 by model and item, Copenhagen",
           f"{e['test_cases']} test cases · route score = mean cell score · training-run profiles",
           ylabel="Hit rate at 10")
    save(fig, "d5_models_route_vs_cells.png")


def d6_rules(scoring):
    e = scoring["markets"][CPH]
    rules = ["mean", "sum", "cosine", "popularity"]
    variants = e["by_cell_m"]["200"]["variants"]

    def best(variant, rule):
        return max(m["HR@10"] for m in variants[variant][rule].values()) * 100

    base = e["whole_route"]["unfiltered"]
    ref = base["models"][base["best"]]["HR@10"] * 100
    fig, ax = plt.subplots(figsize=(9, 4.8))
    grouped(ax, ["mean", "sum", "cosine", "mean +\nroute popularity"],
            [("200 m cells", [best(PRIMARY, r) for r in rules], S1),
             ("200 m cells, IDF", [best(IDF, r) for r in rules], DIM)], 50)
    ax.axhline(ref, color=S2, linewidth=1.6, linestyle="--",
               label=f"Whole route, {base['best']} ({ref:.1f}%)")
    ax.legend(fontsize=10, labelcolor=INK_2, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    finish(ax, "HR@10 by route scoring rule, Copenhagen",
           f"{e['test_cases']} test cases · best of five models per bar · training-run profiles",
           xlabel="Scoring rule", ylabel="Hit rate at 10")
    save(fig, "d6_scoring_rules.png")


def d7_profiles(bench):
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    route, train, catalogue = [], [], []
    for market in MARKETS:
        e = bench["markets"][market]
        variants = e["by_cell_m"]["200"]["variants"]
        route.append(max(m["HR@10"] for m in e["whole_route"].values()) * 100)
        for target, source in [(train, "train"), (catalogue, "catalogue")]:
            target.append(max(m["HR@10"] for w in ("plain", "idf")
                              for m in variants[f"{source} / {w}"].values()) * 100)
    grouped(ax, MARKET_LABELS,
            [("Whole route", route, S1),
             ("Cells, training-run profiles", train, S2),
             ("Cells, all-run profiles", catalogue, DIM)], 50)
    finish(ax, "Best HR@10 by route profile source",
           "200 m cells · route score = mean cell score · best model and weighting per bar",
           ylabel="Hit rate at 10")
    save(fig, "d7_profile_source.png")


def d8_distance_filter(scoring):
    entries = [scoring["markets"][m] for m in MARKETS]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    grouped(ax, MARKET_LABELS,
            [("Test routes passing the filter",
              [100 * e["test_routes_passing_filter"] / e["test_cases"] for e in entries], S1)],
            100)
    ax.get_legend().remove()
    finish(ax, "Test routes within the distance filter",
           f"Route length within {scoring['distance_tolerance']:.0%} of the user's median "
           "training distance")
    save(fig, "d8_distance_filter.png")


def main():
    style()
    loops, profiles = load("loops.json"), load("profiles.json")
    bench, scoring = load("cf_benchmark.json"), load("scoring_rules.json")
    d1_loops(loops)
    d2_cell_size(profiles)
    d3_coverage(profiles)
    d4_spacing(profiles)
    d5_models(bench)
    d6_rules(scoring)
    d7_profiles(bench)
    d8_distance_filter(scoring)


if __name__ == "__main__":
    main()
