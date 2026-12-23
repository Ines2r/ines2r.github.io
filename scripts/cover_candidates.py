#!/usr/bin/env python3
"""Cover candidates for the 2002-2008 article.

Same register as the revealed-coalitions cover: plain ground, wide format, no
axes, no legend, no title — the shape of the data as texture. Reads at
thumbnail size in the article list, where any label would be illegible anyway.

Deux rendus, comme les figures : --theme light ecrit cover.png, --theme dark
ecrit cover-dark.png, et le partial article/components/header.html choisit
selon le toggle du theme.

    python3 scripts/cover_candidates.py --out /tmp/covers
    python3 scripts/cover_candidates.py --pick d --theme light \
        --out content/post/subprimes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from figures_crisis_2002_2008 import (  # noqa: E402
    DARK, LIGHT, START, END, deflate, fetch, index_to, monthly,
)

# Le ton par défaut reste sombre ; --theme light rejoue les mêmes tracés sur le
# fond clair du site. Les fonctions de dessin lisent ces globales à l'appel,
# donc set_theme() avant de dessiner suffit.
THEME = DARK
SURFACE = THEME["surface"]
INK = THEME["muted"]


def set_theme(name: str) -> None:
    global THEME, SURFACE, INK
    THEME = LIGHT if name == "light" else DARK
    SURFACE, INK = THEME["surface"], THEME["muted"]


# Blue ramp (palette.md), ordered dim -> bright so later dates read as nearer
# on a dark ground.
RAMP = ["#184f95", "#1c5cab", "#256abf", "#2a78d6", "#3987e5",
        "#5598e7", "#6da7ec", "#86b6ef", "#9ec5f4", "#b7d3f6"]


def canvas(w=10.0, h=4.3):
    fig = plt.figure(figsize=(w, h), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    return fig


def bare(ax):
    ax.set_facecolor(SURFACE)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    # A log scale re-installs minor ticks after set_yticks, so clear both.
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False,
                   which="both")


def label(ax, text, xy=(0.025, 0.93), size=8.0, alpha=0.62, ha="left"):
    """A discreet tag, not a title: the series name, lower case, muted ink,
    letter-spaced so it reads as a mark rather than as running text."""
    ax.annotate(
        " ".join(text), xy=xy, xycoords="axes fraction", color=INK,
        fontsize=size, alpha=alpha, va="top", ha=ha,
        fontfamily="DejaVu Sans", fontweight="light",
    )


def save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"wrote {out}")


def load(cache: Path):
    cpi = fetch("CPIAUCSL", cache)
    real = lambda sid: index_to(  # noqa: E731
        deflate(monthly(fetch(sid, cache)), cpi), "2002-01-01").loc[START:END]
    return {
        "housing": real("SPCS20RSA"),
        "commo": real("PALLFNFINDEXM"),
        "oil": real("DCOILWTICO"),
        "copper": real("PCOPPUSDM"),
        "corn": real("PMAIZMTUSDM"),
        "dollar": index_to(fetch("TWEXMMTH", cache), "2002-01-01").loc[START:END],
        "ted": fetch("TEDRATE", cache).loc[START:END],
    }


# --- A: the phase path ------------------------------------------------------

def cover_phase(d, out):
    """Housing on x, commodities on y, time as colour. Rises together, then
    turns left: the thesis drawn as one path."""
    h, c = d["housing"], d["commo"]
    idx = h.index.intersection(c.index)
    x, y = h.loc[idx].values, c.loc[idx].values
    pts = list(zip(x, y))
    segs = [[pts[i], pts[i + 1]] for i in range(len(pts) - 1)]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("ramp", RAMP)

    fig = canvas()
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    bare(ax)
    lc = LineCollection(segs, cmap=cmap, linewidth=2.6, capstyle="round")
    lc.set_array(pd.Series(range(len(segs))).values)
    ax.add_collection(lc)
    ax.scatter(x[::12], y[::12], s=26, color=SURFACE, zorder=3)
    ax.scatter(x[::12], y[::12], s=14,
               c=range(0, len(x), 12), cmap=cmap, zorder=4)
    ax.set_xlim(x.min() - 6, x.max() + 6)
    ax.set_ylim(y.min() - 18, y.max() + 18)
    label(ax, "us home prices \u2192", xy=(0.025, 0.065))
    label(ax, "commodities \u2191", xy=(0.025, 0.95))
    save(fig, out)


# --- B: the single arc ------------------------------------------------------

def cover_arc(d, out):
    """Case-Shiller in real terms: up, and all the way back to where it
    started. One shape, legible at any size."""
    s = d["housing"]
    fig = canvas()
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    bare(ax)
    ax.fill_between(s.index, 100, s.values, color="#2a78d6", alpha=0.16,
                    linewidth=0)
    ax.plot(s.index, s.values, linewidth=3.4, color="#5598e7",
            solid_capstyle="round")
    ax.axhline(100, color=INK, linewidth=1.0, alpha=0.35)
    ax.set_ylim(88, s.max() + 8)
    label(ax, "us home prices, real, 2002\u20132009")
    save(fig, out)


# --- C: the stripped overlay ------------------------------------------------

def cover_overlay(d, out):
    """The article's main figure with everything removed but the curves."""
    fig = canvas()
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_yscale("log")
    bare(ax)
    for key, color, lw, tag in (("housing", "#3987e5", 3.2, "us home prices"),
                                ("oil", "#d95926", 2.4, "crude oil"),
                                ("commo", "#199e70", 2.4, "all commodities")):
        s = d[key]
        ax.plot(s.index, s.values, linewidth=lw, color=color,
                solid_capstyle="round")
        ax.annotate(" ".join(tag), xy=(s.index[-1], s.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", color=INK, fontsize=8.0,
                    alpha=0.62, va="center", ha="left", fontweight="light",
                    annotation_clip=False)
    # Baseline drawn over the data range only, so it stops before the tags.
    h = d["housing"]
    ax.plot([h.index[0], h.index[-1]], [100, 100], color=INK,
            linewidth=1.0, alpha=0.3)
    ax.set_xlim(h.index[0], h.index[-1] + pd.Timedelta(days=640))
    save(fig, out)


# --- D: the sparkline grid --------------------------------------------------

def cover_grid(d, out):
    """Six series, six panels, no labels — closest to the register of the
    revealed-coalitions cover."""
    keys = [("housing", "us home prices"), ("oil", "crude oil"),
            ("copper", "copper"), ("corn", "corn"),
            ("dollar", "us dollar"), ("ted", "ted spread")]
    fig = canvas()
    axes = fig.subplots(2, 3)
    for ax, (key, tag), color in zip(axes.ravel(), keys, THEME["series"]):
        bare(ax)
        s = d[key]
        # The dollar sits below 100 throughout, so filling to 100 would shade
        # the panel from the top and read as a slab; fill under the curve.
        base = 100 if key in ("housing", "oil", "copper", "corn") else s.min()
        # Un panneau, une couleur : les six séries ne partagent ni unité ni
        # base, donc rien ne les relie — la couleur sépare au lieu de laisser
        # croire à une famille. Teintes de la palette du site, dans l'ordre.
        ax.fill_between(s.index, base, s.values, color=color, alpha=0.14,
                        linewidth=0)
        ax.plot(s.index, s.values, linewidth=2.2, color=color,
                solid_capstyle="round")
        ax.margins(x=0.02, y=0.18)
        label(ax, tag, xy=(0.0, 1.0), size=8.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.075,
                        wspace=0.08, hspace=0.14)
    # One provenance line, so the bare panels read as deliberately minimal
    # rather than as figures that lost their axes. Period and source only:
    # the six panels are not on a common transformation (the dollar is
    # nominal, the TED spread is a rate), so any stronger claim would be false.
    fig.text(0.01, 0.018, " ".join("2002 \u2013 2009"), color=INK,
             fontsize=7.5, alpha=0.5, ha="left", fontweight="light")
    fig.text(0.99, 0.018, " ".join("source: fred"), color=INK,
             fontsize=7.5, alpha=0.5, ha="right", fontweight="light")
    save(fig, out)


CANDIDATES = {
    "cover-a-phase": cover_phase,
    "cover-b-arc": cover_arc,
    "cover-c-overlay": cover_overlay,
    "cover-d-grid": cover_grid,
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=Path("/tmp/covers"), type=Path)
    p.add_argument("--cache", default=Path("scripts/.fred-cache"), type=Path)
    p.add_argument("--pick", choices=["a", "b", "c", "d"],
                   help="also write the chosen candidate as cover.png")
    p.add_argument("--theme", choices=["dark", "light"], default="dark",
                   help="fond du rendu ; light ecrit cover.png, dark cover-dark.png")
    args = p.parse_args()
    set_theme(args.theme)
    d = load(args.cache)
    if args.pick:
        name = next(k for k in CANDIDATES if k.startswith(f"cover-{args.pick}-"))
        stem = "cover" if args.theme == "light" else "cover-dark"
        CANDIDATES[name](d, args.out / f"{stem}.png")
        return 0
    suffix = "" if args.theme == "light" else "-dark"
    for name, fn in CANDIDATES.items():
        fn(d, args.out / f"{name}{suffix}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
