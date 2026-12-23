#!/usr/bin/env python3
"""Couverture de l'article « Left-right no longer explains how the Assembly votes ».

Rejoue la composition de la couverture d'origine — un grand nuage 3D dans son
cube, puis quatre vues du meme nuage sous d'autres angles — sur le fond clair
ou sombre du site, pour que la bascule de theme ne change que le fond.

Les donnees sont celles du bundle de l'article (pca_L16.json) : les six
premieres composantes principales des votes de la XVIe legislature, une ligne
par depute, la couleur par groupe. Aucun axe, aucune legende, aucun titre :
la couverture est une texture, lue en vignette.

    python3 scripts/cover_revealed_coalitions.py --theme light \\
        --out content/post/revealed-coalitions

Les angles ne sont pas choisis au hasard : ils ont ete retrouves depuis la
couverture sombre publiee, en ajustant (elevation, azimut) sur la position des
barycentres de chaque groupe panneau par panneau. Le triplet est l'ordre des
composantes portees par les trois axes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fond, et trame du cube. Le sombre reprend les valeurs mesurees sur la
# couverture d'origine ; le clair garde le meme ecart de contraste entre le
# fond et les lignes, dans l'autre sens — d'ou un gris tres clair plutot que
# du blanc pur, sans quoi le cube disparait.
GROUND = {
    "dark": {"surface": "#1b1d23", "grid": "#6f737c"},
    "light": {"surface": "#edeef1", "grid": "#b4b7bd"},
}

# (elevation, azimut, ordre des composantes) par panneau.
BIG = (26, 49, (0, 1, 2))
SMALL = [(6, -9, (2, 0, 1)), (-10, -83, (0, 1, 2)),
         (-74, -6, (2, 1, 0)), (6, 94, (1, 0, 3))]


def load(bundle: Path):
    d = json.loads((bundle / "pca_L16.json").read_text())
    pc = np.array([p["pc"] for p in d["points"]], dtype=float)
    color = {g["name"]: g["color"] for g in d["groups"]}
    colors = [color[p["group"]] for p in d["points"]]
    return pc, colors


def cube(pc: np.ndarray, order) -> np.ndarray:
    """Matplotlib etire chaque axe sur le cube de vue : on le fait ici, sinon
    l'angle retrouve ne correspond pas a la figure."""
    x = pc[:, list(order)]
    return (x - x.min(0)) / (x.max(0) - x.min(0))


def panel(fig, rect, pc, colors, view, theme, size, box, zoom=1.0):
    elev, azim, order = view
    ax = fig.add_axes(rect, projection="3d")
    x = cube(pc, order)
    ax.view_init(elev=elev, azim=azim)
    # Matplotlib laisse une large marge autour du cube ; le zoom la reprend,
    # pour que les nuages occupent la meme place que sur l'originale.
    ax.set_box_aspect(None, zoom=zoom)
    ax.scatter(x[:, 0], x[:, 1], x[:, 2], c=colors, s=size, linewidths=0,
               depthshade=False)
    # Les lignes de la trame sont tracees au droit des graduations : on les
    # garde (six par face, comme la couverture d'origine) et on n'efface que
    # les marques et les etiquettes.
    for setter in (ax.set_xticks, ax.set_yticks, ax.set_zticks):
        setter(np.linspace(0, 1, 6))
    ax.tick_params(length=0, labelcolor="none", colors="none")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
        if box:
            axis.line.set_color(theme["grid"])
            axis.line.set_linewidth(0.8)
            axis._axinfo["grid"].update(color=theme["grid"], linewidth=0.7)
        else:
            axis.line.set_visible(False)
    ax.grid(box)
    ax.set_facecolor("none")
    return ax


def draw(bundle: Path, out: Path, name: str):
    theme = GROUND[name]
    pc, colors = load(bundle)
    fig = plt.figure(figsize=(10.35, 4.5), dpi=200)
    fig.patch.set_facecolor(theme["surface"])

    panel(fig, (0.00, 0.02, 0.50, 0.96), pc, colors, BIG, theme, 20, True,
          zoom=1.05)
    for view, rect in zip(SMALL, (
            (0.50, 0.48, 0.25, 0.50), (0.74, 0.48, 0.25, 0.50),
            (0.50, 0.00, 0.25, 0.50), (0.74, 0.00, 0.25, 0.50))):
        panel(fig, rect, pc, colors, view, theme, 8, False, zoom=1.3)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=theme["surface"])
    plt.close(fig)
    print(f"wrote {out}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--theme", choices=["light", "dark"], default="light")
    p.add_argument("--out", type=Path,
                   default=Path("content/post/revealed-coalitions"))
    p.add_argument("--bundle", type=Path,
                   default=Path("content/post/revealed-coalitions"))
    args = p.parse_args()
    stem = "cover" if args.theme == "light" else "cover-dark"
    draw(args.bundle, args.out / f"{stem}.png", args.theme)
    return 0


if __name__ == "__main__":
    sys.exit(main())
