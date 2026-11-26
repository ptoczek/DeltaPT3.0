"""How the bubbles source one ball (Fig. fig:big_picture of the long paper).

A strip of false vacuum (beige) holds true-vacuum bubbles (white) whose walls (slate) move
outward. Collided wall segments are thin and dashed. One comoving ball D_L of radius L
(dashed) holds the vacuum energy Delta V F_L of Eq. (eq:rhocomp). A wall crossing its
boundary carries energy and momentum into the ball, the flux <nabla^2 v>_L of
Eq. (eq:sources), drawn in purple. Two zooms on one collision show the two closures of
the collided walls: in scenario A the fragments keep free streaming, Eq. (eq:sysA), and
in scenario B they thermalise into radiation, Eq. (eq:sysB).

The geometry is hard-coded. There are no data and no random numbers.

Inputs: none. Run: python figures/long/big_picture.py [--out DIR]
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from deltapt.files import save_figure
from deltapt.style import apply_paper_style

FS = 11.0                       # size of every label on the canvas

FALSE_VAC = "#efe5cf"
WALL = "#2b3a42"
FLUX = "#8E3A9C"
FV_TEXT = "#7a5c2e"
COL_A = "#0072B2"               # scenario colours of the whole long paper
COL_B = "#D55E00"
INK = "0.08"
ZOOM = "0.45"

W, H = 7.0, 2.55                # canvas, in inches
XL, XR = -2.30, 2.60            # horizontal data range
FX0, FX1 = XL + 0.02, 0.98      # the strip of false vacuum, the zooms sit to its right

BALL, L = (-0.78, -0.04), 0.60  # centre and radius of the ball D_L
# (x, y, R) of the bubbles
BUB = [
    (-1.82, 0.42, 0.44),       # 0 old and large, "true vacuum"
    (-1.28, 0.84, 0.26),       # 1 collides with 0, leaves the strip
    (-0.98, 0.16, 0.12),       # 2 inside the ball
    (-0.52, -0.30, 0.075),     # 3 inside, young
    (-0.06, 0.06, 0.31),       # 4 crosses the boundary: the flux
    (0.42, 0.40, 0.29),        # 5 collides with 4: the zooms
    (-1.40, -0.50, 0.24),      # 6 crosses the boundary
    (0.52, -0.46, 0.18),       # 7 outside
    (-2.02, -0.52, 0.15),      # 8 outside
]
# angles (degrees) of the small arrows that show each wall moving outward
WALL_ARROWS = {0: (205, 255, 300), 1: (200,), 2: (15, 290), 3: (60, 240), 4: (335,),
               5: (20, 70), 6: (200, 250, 300), 7: (20, 120, 250, 330), 8: (90, 200, 300)}

ZR = 0.36                       # radius of the two zoom circles
ZC = {"A": np.array([1.50, 0.46]), "B": np.array([1.50, -0.46])}
LENS_R = 0.085                  # radius of the mark on the zoomed collision


def circ(c, r, a0=0.0, a1=2 * np.pi, n=1600):
    t = np.linspace(a0, a1, n)
    return c[0] + r * np.cos(t), c[1] + r * np.sin(t)


def runs(mask):
    """Contiguous True runs of a boolean array, as index slices."""
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [slice(s, e) for s, e in zip(idx[::2], idx[1::2])]


def arrow(ax, p0, p1, color=WALL, lw=1.1, ms=7, z=6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color,
                                 lw=lw, zorder=z, shrinkA=0, shrinkB=0))


def lab(ax, xy, s, color=INK, fontsize=FS, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    return ax.text(xy[0], xy[1], s, fontsize=fontsize, color=color, zorder=9, **kw)


def in_field(px, py, yh, pad=0.0):
    return ((px > FX0 + pad) & (px < FX1 - pad)
            & (py > -yh + 0.02 + pad) & (py < yh - 0.02 - pad))


def draw_walls(ax, yh, lw=1.7, z=4):
    """Uncollided walls solid, collided segments thin and dashed, all clipped to the strip."""
    for k, (cx, cy, R) in enumerate(BUB):
        px, py = circ((cx, cy), R)
        inside = np.zeros_like(px, dtype=bool)
        for j, (ox, oy, oR) in enumerate(BUB):
            if j != k:
                inside |= (px - ox) ** 2 + (py - oy) ** 2 < oR ** 2
        keep = in_field(px, py, yh)
        for s in runs(~inside & keep):
            ax.plot(px[s], py[s], color=WALL, lw=lw, zorder=z, solid_capstyle="butt")
        for s in runs(inside & keep):
            ax.plot(px[s], py[s], color=WALL, lw=0.8, ls=(0, (2.2, 1.6)), zorder=z - 1)


def tangent_lines(c_small, r_small, c_big, r_big):
    """The two outer tangents of two circles, as segments."""
    d = c_big - c_small
    dist = np.hypot(*d)
    base = np.arctan2(d[1], d[0])
    th = np.arccos((r_small - r_big) / dist)
    segs = []
    for sgn in (+1, -1):
        a = base + sgn * th
        n = np.array([np.cos(a), np.sin(a)])
        segs.append((c_small + r_small * n, c_big + r_big * n))
    return segs


def closure_glyph(ax, c, kind, s=0.62):
    """Two walls that have met, uncollided parts in slate. In A the segments that entered
    the other bubble keep moving (blue, free streaming). In B radiation (orange quanta)
    fills the lens where the walls met."""
    sep, rr, half = 0.15 * s, 0.30 * s, 1.85
    L0, R0 = (c[0] - sep, c[1]), (c[0] + sep, c[1])
    for (ox, oy), a0, other in ((L0, 0.0, R0), (R0, np.pi, L0)):
        t = np.linspace(a0 - half, a0 + half, 600)
        px, py = ox + rr * np.cos(t), oy + rr * np.sin(t)
        ins = (px - other[0]) ** 2 + (py - other[1]) ** 2 < rr ** 2
        for s_ in runs(~ins):
            ax.plot(px[s_], py[s_], color=WALL, lw=1.6, zorder=11, solid_capstyle="butt")
        if kind == "A":
            for s_ in runs(ins):
                ax.plot(px[s_], py[s_], color=COL_A, lw=1.6, zorder=11, solid_capstyle="butt")
            p_ = np.array([ox + rr * np.cos(a0), oy + rr * np.sin(a0)])
            n_ = np.array([np.cos(a0), np.sin(a0)])
            arrow(ax, p_, p_ + 0.10 * n_, color=COL_A, lw=1.0, ms=6, z=12)
    if kind == "B":
        pts = s * np.array([(0.0, 0.20), (-0.05, 0.11), (0.05, 0.08), (0.0, 0.0),
                            (-0.06, -0.05), (0.06, -0.07), (0.0, -0.13), (-0.03, -0.21),
                            (0.035, 0.17), (0.03, -0.24)])
        pts = pts + np.asarray(c)
        ax.plot(pts[:, 0], pts[:, 1], "o", color=COL_B, ms=2.4, zorder=12, ls="none")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    apply_paper_style()
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.004, 0.008, 0.992, 0.984])
    yh = 0.5 * (XR - XL) * (0.984 * H) / (0.992 * W)    # equal aspect on the full canvas
    ax.set_xlim(XL, XR)
    ax.set_ylim(-yh, yh)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(which="both", top=False, right=False, left=False, bottom=False)
    for s in ax.spines.values():
        s.set_visible(False)

    # ---- the strip of false vacuum and its bubbles
    field = Rectangle((FX0, -yh + 0.02), FX1 - FX0, 2 * yh - 0.04, facecolor=FALSE_VAC,
                      edgecolor="0.55", lw=0.8, zorder=0)
    ax.add_patch(field)
    for (cx, cy, R) in BUB:
        d = Circle((cx, cy), R, facecolor="white", edgecolor="none", zorder=1)
        ax.add_patch(d)
        d.set_clip_path(field)
    draw_walls(ax, yh)
    for k, degs in WALL_ARROWS.items():
        cx, cy, R = BUB[k]
        for dd in degs:
            a = np.deg2rad(dd)
            p = np.array([cx + R * np.cos(a), cy + R * np.sin(a)])
            n = np.array([np.cos(a), np.sin(a)])
            if in_field(*(p + 0.11 * n), yh, pad=0.02):
                arrow(ax, p, p + 0.10 * n, color=WALL, lw=1.0, ms=6.0, z=5)

    # ---- the ball, its radius and the vacuum energy it holds
    bx, by = circ(BALL, L, n=5000)
    ax.plot(bx, by, color=INK, lw=1.3, ls=(0, (4.5, 2.6)), zorder=7)
    ang = np.deg2rad(208)
    tip = (BALL[0] + L * np.cos(ang), BALL[1] + L * np.sin(ang))
    arrow(ax, BALL, tip, color=INK, lw=1.0, ms=7, z=7)
    ax.plot(*BALL, "o", color=INK, ms=2.6, zorder=7)
    u = np.array([np.cos(ang), np.sin(ang)])
    lab(ax, np.asarray(BALL) + 0.5 * L * u + 0.13 * np.array([-u[1], u[0]]), r"$L$")
    lab(ax, (-0.52, 0.20), r"$\Delta V F_L$")
    lab(ax, (-0.98, 0.40), r"$\mathcal{D}_L$")

    # ---- the flux: the part of the ball boundary swept by the crossing wall of bubble 4,
    # with one arrow at the circular mean of that arc, along the motion of the wall
    cx, cy, R = BUB[4]
    inb = (bx - cx) ** 2 + (by - cy) ** 2 < R ** 2
    for s in runs(inb):
        ax.plot(bx[s], by[s], color=FLUX, lw=3.2, zorder=6.5, solid_capstyle="butt")
    phi = np.linspace(0, 2 * np.pi, 5000)[inb]
    pm = np.angle(np.mean(np.exp(1j * phi)))
    mx, my = BALL[0] + L * np.cos(pm), BALL[1] + L * np.sin(pm)
    nrm = np.array([mx - cx, my - cy])
    nrm /= np.hypot(*nrm)
    arrow(ax, (mx - 0.13 * nrm[0], my - 0.13 * nrm[1]),
          (mx + 0.20 * nrm[0], my + 0.20 * nrm[1]), color=FLUX, lw=2.0, ms=11, z=8)
    lab(ax, (-0.02, -0.40), "flux", color=FLUX)

    lab(ax, (-1.86, 0.44), "true\nvacuum", color="0.30", linespacing=0.95)
    lab(ax, (-0.02, -0.80), "false vacuum", color=FV_TEXT)

    # ---- zooms on the lens where walls 4 and 5 meet
    (x4, y4, r4), (x5, y5, r5) = BUB[4], BUB[5]
    dd = np.hypot(x5 - x4, y5 - y4)
    aa = (r4 ** 2 - r5 ** 2 + dd ** 2) / (2 * dd)
    ex, ey = (x5 - x4) / dd, (y5 - y4) / dd
    lens = np.array([x4 + aa * ex, y4 + aa * ey])
    ax.add_patch(Circle(lens, LENS_R, facecolor="none", edgecolor=ZOOM, lw=0.9, zorder=8))
    for k, c in ZC.items():
        for p0, p1 in tangent_lines(lens, LENS_R, c, ZR):
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=ZOOM, lw=0.7, zorder=8)
        ax.add_patch(Circle(c, ZR, facecolor="white", edgecolor=ZOOM, lw=0.9, zorder=10))
        closure_glyph(ax, c, k)
    for k, word in (("A", "free\nstreaming"), ("B", "thermalised\nradiation")):
        col = COL_A if k == "A" else COL_B
        lab(ax, ZC[k] + np.array([ZR + 0.13, 0.13]), k, color=col, ha="left")
        lab(ax, ZC[k] + np.array([ZR + 0.13, -0.02]), word, color=col, fontsize=FS - 1.5,
            ha="left", va="top", linespacing=0.95)

    save_figure(fig, "big_picture.pdf", args.out)


if __name__ == "__main__":
    main()
