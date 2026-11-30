#!/usr/bin/env python3
"""Height map of the ground level (campus_gyor_ground) as a PNG for the README.

Land heights of ground_grid.npz (generate_ground.py, 1 m cells, map frame z)
on a one-hue sequential ramp (light = low, dark = high), 1 m contour lines,
the river in neutral grey, the Jedlik bridge deck outlined and the entity-tree
hooks (campus_gyor_hooks) marked.
"""

import argparse
import os
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# sequential ramp (blue 100 ... 700) and chart chrome
RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
        "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SURFACE, INK, INK2, WATER = "#fcfcfb", "#0b0b0b", "#52514e", "#dcdbd6"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    pkg = os.path.dirname(here)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ground-grid", default=os.path.join(pkg, "models", "campus_gyor_ground", "meshes", "ground_grid.npz"))
    p.add_argument("--hooks", default=os.path.join(pkg, "models", "campus_gyor_hooks", "model.sdf"))
    p.add_argument("--out", default=os.path.join(os.path.dirname(pkg), "docs", "ground_height.png"))
    args = p.parse_args()

    g = np.load(args.ground_grid)
    z, x0, y0, res = g["z"], float(g["x0"]), float(g["y0"]), float(g["res"])
    land, river, deck = g["land"].astype(bool), g["river"].astype(bool), g["deck"].astype(bool)
    H, W = z.shape
    ext = [x0, x0 + W * res, y0, y0 + H * res]
    zl = np.where(land, z, np.nan)
    lo, hi = np.floor(np.nanpercentile(zl, 0.5)), np.ceil(np.nanpercentile(zl, 99.5))

    fig, ax = plt.subplots(figsize=(11, 10.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    wat = np.where(river & ~land, 1.0, np.nan)
    ax.imshow(wat, origin="lower", extent=ext, cmap=LinearSegmentedColormap.from_list("w", [WATER, WATER]),
              interpolation="nearest")
    cmap = LinearSegmentedColormap.from_list("seq", RAMP)
    im = ax.imshow(zl, origin="lower", extent=ext, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    xs, ys = x0 + (np.arange(W) + 0.5) * res, y0 + (np.arange(H) + 0.5) * res
    cs = ax.contour(xs, ys, zl, levels=np.arange(lo, hi + 1, 1.0), colors=INK2, linewidths=0.35, alpha=0.55)
    ax.clabel(cs, levels=cs.levels[::2], fontsize=6.5, fmt="%.0f m", colors=INK2, inline_spacing=2)
    ax.contour(xs, ys, deck.astype(float), levels=[0.5], colors=INK, linewidths=1.0)

    ri = np.argwhere(deck)
    if len(ri):
        cy, cx = ri.mean(0)
        ax.annotate("Jedlik bridge deck", (x0 + (cx + 0.5) * res, y0 + (cy + 0.5) * res), xytext=(25, -30),
                    textcoords="offset points", fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    rr = np.argwhere(river & ~land)
    if len(rr):
        cy, cx = np.median(rr, 0)
        ax.text(x0 + (cx + 0.5) * res, y0 + (cy + 0.5) * res, "Mosoni-Duna", fontsize=8.5, color=INK2,
                ha="center", style="italic")
    if os.path.exists(args.hooks):
        for name, x, y in re.findall(r'<model name="([^"]+)">\s*<pose>([-\d.]+) ([-\d.]+)', open(args.hooks).read()):
            if name == "campus_gyor_hooks":
                continue
            ax.plot(float(x), float(y), "o", ms=7, mfc=SURFACE, mec=INK, mew=1.4)
            ax.annotate(name, (float(x), float(y)), xytext=(7, 5), textcoords="offset points", fontsize=8.5, color=INK)

    ax.set_xlim(*np.nanpercentile(np.where(land.any(0), xs, np.nan), [0, 100]) + np.array([-15, 15]))
    ax.set_ylim(*np.nanpercentile(np.where(land.any(1), ys, np.nan), [0, 100]) + np.array([-15, 15]))
    ax.set_aspect("equal")
    ax.set_xlabel("x [m] (map frame)", color=INK2, fontsize=9)
    ax.set_ylabel("y [m] (map frame)", color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ax.spines.values():
        s.set_color("#d8d7d2")
    ax.grid(color="#e7e6e1", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title(f"campus_gyor_ground – ground height (z, map frame), {lo:.0f} … {hi:.0f} m, contours every 1 m",
                 color=INK, fontsize=11, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("ground height z [m]", color=INK2, fontsize=9)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    cb.outline.set_edgecolor("#d8d7d2")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=110, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {args.out}  (land z {np.nanmin(zl):.2f} … {np.nanmax(zl):.2f} m)")


if __name__ == "__main__":
    main()
