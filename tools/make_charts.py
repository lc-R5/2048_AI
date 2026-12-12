#!/usr/bin/env python3
"""Charts for the README, built from the logs in results/.

    pip install matplotlib
    python3 tools/make_charts.py            # reads results/, writes docs/img/

Training curves come from the *_training.csv logs written by ./build/train.
Final-agent charts come from the per-game CSVs written by ./build/evaluate --csv.
The agent progression uses the 100-game evaluations recorded in docs/RESULTS.md
(seeds 0-99), copied below because those runs did not all save a CSV.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "docs/img"

# Validated categorical palette (slots 1-3, fixed order) and text/grid inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY = "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def read(name):
    with open(os.path.join(RESULTS, name)) as f:
        return list(csv.DictReader(f))


def thousands(x, _pos=None):
    return f"{x / 1000:,.0f}k" if x else "0"


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def end_label(ax, x, y, text, color_text=TEXT, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points",
                va="center", fontsize=9, color=color_text)


# ---------- 1. Learning curves of the big network ----------
def learning_curves():
    base = [(int(r["games"]), float(r["mean_score"])) for r in read("big_training.csv")]
    tc = [(int(r["games"]), float(r["mean_score"])) for r in read("big_tc_training.csv")]
    tc_end = tc[-1][0]
    rs = [(tc_end + int(r["games"]), float(r["mean_score"])) for r in read("big_restart_training.csv")]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for pts, color, name in ((base, GRAY, "Learning rate 0.1, then 0.01"),
                             (tc, BLUE, "TC learning"),
                             (rs, ORANGE, "TC + restarts from 16384")):
        xs = [p[0] / 1e6 for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color=color, linewidth=2, label=name, solid_capstyle="round")
    switch = next(p for p in base if p[0] > 1_000_000)
    ax.axvline(1.0, color=GRID, linewidth=1, zorder=0)
    ax.annotate("learning rate\n0.1 → 0.01", (1.0, 60_000), xytext=(6, 0),
                textcoords="offset points", fontsize=8.5, color=TEXT2, va="center")
    end_label(ax, base[-1][0] / 1e6, base[-1][1], f"{base[-1][1]:,.0f}")
    ax.annotate(f"{tc[-1][1]:,.0f}", (tc[-1][0] / 1e6, tc[-1][1]), xytext=(-4, 14),
                textcoords="offset points", ha="right", fontsize=9, color=TEXT)
    end_label(ax, rs[-1][0] / 1e6, rs[-1][1], f"{rs[-1][1]:,.0f}")
    ax.set_xlabel("Training games (millions)")
    ax.set_ylabel("Mean score of training games")
    ax.yaxis.set_major_formatter(thousands)
    ax.set_ylim(0, 260_000)
    ax.set_xlim(0, 3.35)
    ax.set_title("Big network (4×6): learning curves")
    ax.legend(loc="lower right")
    fig.text(0.01, -0.04, "Network alone, no search, while it learns; mean of each block of 10,000 games "
             "(games from scratch only in the restart run).", fontsize=8, color=TEXT2)
    del switch
    save(fig, "learning_curves.png")


# ---------- 2. Small network: learning rate vs TC ----------
def small_curves():
    a = [(int(r["games"]), float(r["mean_score"])) for r in read("small_training.csv")]
    off = a[-1][0]
    b = [(off + int(r["games"]), float(r["mean_score"])) for r in read("small_lr001_training.csv")]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot([p[0] / 1e3 for p in a], [p[1] for p in a], color=GRAY, linewidth=2, label="Learning rate 0.1")
    ax.plot([p[0] / 1e3 for p in b], [p[1] for p in b], color=BLUE, linewidth=2, label="Then 0.01")
    end_label(ax, a[-1][0] / 1e3, a[-1][1], f"{a[-1][1]:,.0f}", dy=-10)
    end_label(ax, b[-1][0] / 1e3, b[-1][1], f"{b[-1][1]:,.0f}")
    ax.set_xlabel("Training games (thousands)")
    ax.set_ylabel("Mean score of training games")
    ax.yaxis.set_major_formatter(thousands)
    ax.set_ylim(0, 60_000)
    ax.set_xlim(0, 225)
    ax.set_title("Small network (5 × 4-cell shapes, 1.3 MB): learning curve")
    ax.legend(loc="lower right")
    fig.text(0.01, -0.05, "Network alone, no search; mean of each block of 1,000 games. "
             "The whole run takes about 5 minutes on a laptop CPU.", fontsize=8, color=TEXT2)
    save(fig, "small_learning_curve.png")


# ---------- 3. Share of training games reaching 8192 / 16384 (TC runs) ----------
def tile_share_training():
    tc = read("big_tc_training.csv")
    tc_end = int(tc[-1]["games"])
    rs = read("big_restart_training.csv")
    xs = [int(r["games"]) / 1e6 for r in tc] + [(tc_end + int(r["games"])) / 1e6 for r in rs]
    rows = tc + rs
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for key, color, name in (("reach_8192", BLUE, "8192"), ("reach_16384", ORANGE, "16384")):
        ys = [float(r[key]) for r in rows]
        ax.plot(xs, ys, color=color, linewidth=2, label=name)
        end_label(ax, xs[-1], ys[-1], f"{name}: {ys[-1]:.0f}%")
    ax.axvline(tc_end / 1e6, color=GRID, linewidth=1, zorder=0)
    ax.annotate("restarts\nstart", (tc_end / 1e6, 15), xytext=(6, 0), textcoords="offset points",
                fontsize=8.5, color=TEXT2, va="center")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 3.45)
    ax.yaxis.set_major_formatter(lambda v, _p: f"{v:.0f}%")
    ax.set_xlabel("Training games (millions)")
    ax.set_ylabel("Share of training games")
    ax.set_title("TC learning: how often training games reach the big tiles")
    ax.legend(loc="lower right", title="Tile reached", title_fontsize=9)
    fig.text(0.01, -0.05, "Network alone, no search. No training game ever reached 32768.",
             fontsize=8, color=TEXT2)
    save(fig, "training_tiles.png")


# ---------- 4. From a random player to the final agent ----------
# (label, mean score on seeds 0-99, kind) from docs/RESULTS.md
PROGRESSION = [
    ("Random moves", 1_070, "rule"),
    ("Corner rule", 2_762, "rule"),
    ("Greedy (most points now)", 2_961, "rule"),
    ("Small network, rate 0.1", 42_563, "net"),
    ("Small network, then 0.01", 53_979, "net"),
    ("+ search 2 moves", 87_642, "search"),
    ("+ search 3 moves", 116_131, "search"),
    ("Big network + search 3", 230_620, "search"),
    ("+ 1 more move at ≤ 3 empty cells", 251_801, "search"),
    ("Big network with TC", 338_577, "search"),
    ("TC + restarts from 16384", 363_423, "search"),
]


def progression():
    colors = {"rule": GRAY, "net": BLUE, "search": ORANGE}
    names = {"rule": "Hand-written rule", "net": "Network alone", "search": "Network + expectimax search"}
    fig, ax = plt.subplots(figsize=(9, 5.4))
    labels = [p[0] for p in PROGRESSION][::-1]
    values = [p[1] for p in PROGRESSION][::-1]
    kinds = [p[2] for p in PROGRESSION][::-1]
    bars = ax.barh(range(len(values)), values, height=0.62, color=[colors[k] for k in kinds],
                   edgecolor="white", linewidth=1)
    for i, v in enumerate(values):
        ax.annotate(f"{v:,}", (v, i), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=9, color=TEXT)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", colors=TEXT)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(thousands)
    ax.set_xlim(0, 420_000)
    ax.set_xlabel("Mean score over 100 games (seeds 0-99)")
    ax.set_title("From a random player to the final agent")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in ("rule", "net", "search")]
    ax.legend(handles, [names[k] for k in ("rule", "net", "search")], loc="upper right")
    ax.set_axisbelow(True)
    del bars
    fig.text(0.01, -0.03, "Each bar changes one thing from the bar above it (search 3 = 3 moves ahead, "
             "cutoff 0.01%).", fontsize=8, color=TEXT2)
    save(fig, "progression.png")


# ---------- 5. Share of games reaching each tile ----------
def tile_reach():
    tiles = [2048, 4096, 8192, 16384, 32768]

    def shares(name):
        rows = read(name)
        return [100 * sum(int(r["max_tile"]) >= t for r in rows) / len(rows) for t in tiles]

    series = [
        ("Small network + search 3 (100 games)", [100, 100, 53, 3, 0], GRAY),
        ("Big network, rate 0.1 → 0.01 (1,000 games)", [100, 100, 99, 62, 0], BLUE),
        ("Final agent (1,000 games)", shares("deepsum_1000.csv"), ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    xs = list(range(len(tiles)))
    for name, ys, color in series:
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2, label=name)
    final = series[-1][1]
    for x, y in zip(xs[2:], final[2:]):
        ax.annotate(f"{y:.1f}%", (x, y), xytext=(8, 6), textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xticks(xs, [f"{t:,}" for t in tiles])
    ax.set_ylim(-3, 105)
    ax.yaxis.set_major_formatter(lambda v, _p: f"{v:.0f}%")
    ax.set_xlabel("Tile")
    ax.set_ylabel("Share of games reaching it")
    ax.set_title("How far the agents get")
    ax.legend(loc="lower left")
    fig.text(0.01, -0.04, "1,000-game results use unseen seeds 1000-1999; the small network's 100 games "
             "use seeds 0-99.", fontsize=8, color=TEXT2)
    save(fig, "tile_reach.png")


# ---------- 6. Final agent: score distribution by largest tile ----------
def final_scores():
    rows = read("deepsum_1000.csv")
    groups = [
        ("8192 or less", [int(r["score"]) for r in rows if int(r["max_tile"]) <= 8192], GRAY),
        ("16384", [int(r["score"]) for r in rows if int(r["max_tile"]) == 16384], BLUE),
        ("32768", [int(r["score"]) for r in rows if int(r["max_tile"]) == 32768], ORANGE),
    ]
    bins = list(range(0, 660_000, 20_000))
    fig, ax = plt.subplots(figsize=(9, 4.0))
    ax.hist([g[1] for g in groups], bins=bins, stacked=True, color=[g[2] for g in groups],
            edgecolor="white", linewidth=0.4,
            label=[f"{g[0]} ({len(g[1])} games)" for g in groups])
    ax.xaxis.set_major_formatter(thousands)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Final score")
    ax.set_ylabel("Games")
    ax.set_title("Final agent: 1,000 unseen games, by largest tile reached")
    ax.legend(loc="upper left", title="Largest tile", title_fontsize=9)
    fig.text(0.01, -0.05, "big_restart.bin, search 3 moves + 1 at ≤ 3 empty cells + 1 at tile sum ≥ 28,672; "
             "seeds 1000-1999.", fontsize=8, color=TEXT2)
    save(fig, "final_scores.png")


if __name__ == "__main__":
    learning_curves()
    small_curves()
    tile_share_training()
    progression()
    tile_reach()
    final_scores()
