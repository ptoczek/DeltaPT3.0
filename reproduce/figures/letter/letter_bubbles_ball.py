"""Bubbles and one coarse-graining ball (Fig. fig:ball of the letter).

A region of the false vacuum (light blue) during the transition. Bubbles of true vacuum
(white) expand at the speed of light and their walls (red) carry the released vacuum
energy. Where two bubbles overlap the walls have collided and continue as fragments
(dashed). One comoving ball of radius L (dashed black) is drawn. A wall crossing its
boundary carries energy into it: the green arc is the part of the boundary swept by that
wall, and the green arrow the direction of the flow. The legend below the drawing names
what the letter adds to previous works.

The geometry is hard-coded. There are no data and no random numbers.

Inputs: none. Run: python figures/letter/letter_bubbles_ball.py [--out DIR]
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Rectangle

from deltapt.colors import LETTER_BLUE, LETTER_GREEN, LETTER_LIGHT_BLUE, LETTER_RED
from deltapt.files import save_figure
from deltapt.style import apply_letter_style

L = 1.15                      # radius of the coarse-graining ball
BALL = (0.0, -0.05)           # its centre

# (x, y, R) of the bubbles: old bubbles are large, young ones small
BUBBLES = [
    (-0.30, 0.45, 0.40),                       # 0 inside the ball
    (0.10, -0.75, 0.20),                       # 1 young, inside
    (1.40, -0.55, 0.78),                       # 2 its wall crosses the boundary
    (-2.35, 0.55, 0.75), (-2.25, -0.85, 0.70), # 3, 4 a collided pair
    (1.95, 1.38, 0.50),                        # 5
    (0.30, 1.72, 0.36),                        # 6
    (-1.15, -1.78, 0.42),                      # 7
    (2.70, -1.55, 0.38), (2.80, 0.42, 0.26),   # 8, 9
]
CROSS = 2                     # the bubble whose wall carries the flux
# angles (degrees) of the small arrows that show each wall moving outward
WALL_ARROWS = {0: (30, 150, 270), 1: (0, 180), 2: (300, 0, 60, 240), 3: (120, 180, 60),
               4: (200, 260, 320), 5: (20, 90, 160, 300), 6: (40, 140), 7: (200, 300, 30),
               8: (60, 200, 320), 9: (0, 120, 240)}
XL, YL = (-3.2, 3.2), (-2.12, 2.12)


def inside_other(px, py, skip):
    """Points that lie inside any bubble other than number skip."""
    hit = np.zeros_like(px, dtype=bool)
    for k, (x, y, R) in enumerate(BUBBLES):
        if k != skip:
            hit |= (px - x) ** 2 + (py - y) ** 2 < R ** 2
    return hit


def arrow(ax, p0, p1, color=LETTER_RED, lw=1.5, ms=10, z=5):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0))


def wall_arrow(ax, k, deg, ln=0.18):
    """An outward arrow on the wall of bubble k at angle deg, unless that point has
    already collided."""
    x, y, R = BUBBLES[k]
    a = np.deg2rad(deg)
    p = np.array([x + R * np.cos(a), y + R * np.sin(a)])
    n = np.array([np.cos(a), np.sin(a)])
    if inside_other(np.array([p[0]]), np.array([p[1]]), k)[0]:
        return
    arrow(ax, tuple(p), tuple(p + ln * n))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    apply_letter_style()
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.set_aspect("equal")
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    ax.axis("off")

    # ---- false vacuum, bubbles and their walls
    ax.add_patch(Rectangle((XL[0], YL[0]), XL[1] - XL[0], YL[1] - YL[0],
                           facecolor=LETTER_LIGHT_BLUE, edgecolor="0.15", lw=1.5, zorder=0))
    for (x, y, R) in BUBBLES:
        ax.add_patch(Circle((x, y), R, facecolor="white", edgecolor="none", zorder=1))
    th = np.linspace(0, 2 * np.pi, 2000)
    for k, (x, y, R) in enumerate(BUBBLES):
        px, py = x + R * np.cos(th), y + R * np.sin(th)
        col = inside_other(px, py, k)
        ax.plot(px, np.where(col, np.nan, py), color=LETTER_RED, lw=2.4, zorder=4,
                solid_capstyle="butt")
        ax.plot(px, np.where(col, py, np.nan), color=LETTER_RED, lw=1.1, ls=(0, (2.0, 1.8)),
                alpha=0.6, zorder=3)
    for k, degs in WALL_ARROWS.items():
        for d in degs:
            wall_arrow(ax, k, d, ln=0.15 if BUBBLES[k][2] < 0.3 else 0.19)

    # ---- the coarse-graining ball
    ax.add_patch(Circle(BALL, L, facecolor="none", edgecolor="0.08", lw=2.0,
                        ls=(0, (5, 3)), zorder=6))

    # ---- flux of wall energy across the boundary of the ball: the swept arc, and one
    # arrow at its circular mean along the motion of the wall
    x, y, R = BUBBLES[CROSS]
    phi = np.linspace(0, 2 * np.pi, 5000)
    bx, by = BALL[0] + L * np.cos(phi), BALL[1] + L * np.sin(phi)
    inb = (bx - x) ** 2 + (by - y) ** 2 < R ** 2
    ax.plot(np.where(inb, bx, np.nan), np.where(inb, by, np.nan), color=LETTER_GREEN, lw=4.4,
            zorder=6.5, solid_capstyle="round")
    pm = np.angle(np.mean(np.exp(1j * phi[np.where(inb)[0]])))
    mx, my = BALL[0] + L * np.cos(pm), BALL[1] + L * np.sin(pm)
    n = np.array([mx - x, my - y])
    n /= np.hypot(*n)
    arrow(ax, (mx - 0.30 * n[0], my - 0.30 * n[1]), (mx + 0.34 * n[0], my + 0.34 * n[1]),
          color=LETTER_GREEN, lw=2.8, ms=16, z=7)

    # ---- radius of the ball and the labels
    ang = np.deg2rad(200)
    arrow(ax, BALL, (BALL[0] + L * np.cos(ang), BALL[1] + L * np.sin(ang)), color="0.08",
          lw=1.6, ms=12, z=7)
    ax.plot(*BALL, "o", color="0.08", ms=4, zorder=7)
    ax.text(BALL[0] - 0.50, BALL[1] - 0.62, r"$L$", fontsize=19, color="0.08", zorder=7,
            ha="center", va="center")
    ax.text(-1.0, 1.75, "false vacuum", fontsize=14.5, color=LETTER_BLUE, ha="center",
            va="center", zorder=8)
    x3, y3, _ = BUBBLES[3]
    ax.text(x3, y3 + 0.05, "true\nvacuum", fontsize=13, color="0.35", ha="center",
            va="center", zorder=8, linespacing=0.95)

    # ---- legend below the drawing
    fig.legend(handles=[
        Patch(facecolor=LETTER_LIGHT_BLUE, edgecolor="0.3", lw=0.8,
              label=r"false vacuum fraction $F_L$ (previous works)"),
        Line2D([], [], color=LETTER_RED, lw=2.4,
               label="wall energy, momentum, anisotropic stress (new)"),
        Line2D([], [], color=LETTER_GREEN, lw=4.0,
               label="energy flux across the ball boundary (new)"),
        Line2D([], [], color=LETTER_RED, lw=1.4, ls=(0, (2.0, 1.8)),
               label="collided walls, scenarios A and B (new)")],
        loc="upper center", bbox_to_anchor=(0.5, 0.075), ncol=1, fontsize=12.5,
        handlelength=2.0, frameon=False)

    save_figure(fig, "letter_bubbles_ball.pdf", args.out)


if __name__ == "__main__":
    main()
