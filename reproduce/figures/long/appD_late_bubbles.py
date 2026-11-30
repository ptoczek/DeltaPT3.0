"""Integration domain of the late bubbles (Fig. fig:appD_late of the long paper).

Appendix app:late_time replaces the bubbles after the first j_c by their ensemble average and
evaluates the boundary flux <nabla^2 v>_L and <nabla^2 Pi>_L of these bubbles. After the
reparametrisation by nucleation time (app:late_eta_n) every source is a double integral
over the nucleation time eta_n and the distance d~ of the nucleation site from the centre
of the ball of radius r = 1/k, at fixed evaluation time eta. The walls move on the null
trajectory R(eta; eta_n) = eta - eta_n of Eq. (eq:Rapprox), so every limit is a straight
line in the (d~, eta_n) plane:

    r + R_n      the wall is tangent to the sphere from outside
    |r - R_n|    tangent from inside (R_n < r) or enclosing the ball (R_n > r)
    d~_star      = r + eta_* - eta_n, the wall reached the sphere exactly at eta_*,
                 Eq. (eq:d_star_def). Above this line a bubble arrived after eta_* and
                 is averaged. Below it, it is one of the first j_c bubbles.
    eta_n = eta_*   the split into recent and remnant bubbles of app:late_split.

(a) The four positions of one wall relative to the ball, drawn to scale. They are the four
regions of the (d~, eta_n) plane: wall inside the ball, wall crossing the boundary (the
support of the flux kernel), bubble enclosing the ball (hatched), wall outside the ball.

(b), (c) The (d~, eta_n) plane at Delta eta = eta - eta_* below and above 2r. Each
horizontal bar is one d~ integral at fixed eta_n. For a recent bubble it spans the whole
support, where the flux kernel changes sign on the dotted curve d~^2 = R_n^2 + r^2 and
integrates to zero, Eq. (eq:kernels_vanish). For a remnant bubble it starts at d~_star,
which gives the window W_k of Eqs. (eq:I_trunc_identity) and (eq:W_k_def). Above 2r the
remnant bar covers the whole support again, and its left part lies in the full-overlap
region, which feeds only <nabla^2 Pi>, Eq. (eq:Pi_rem_regime2).

Every region name is placed by place_label, which scans positions around a preferred
point and keeps the first one whose box lies inside the intended region and touches no
line and no other label.

Inputs: none. Run: python figures/long/appD_late_bubbles.py [--out DIR]
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

from deltapt.files import save_figure
from deltapt.style import apply_paper_style

R = 1.0                       # ball radius r = 1/k, the unit of every axis
DELTAS = (1.3, 2.5)           # Delta eta / r in panels (b) and (c), below and above 2r
TOP_PAD = (0.5, 0.3)          # room above the apex eta_n = eta: tag, and a label in (b)
Y_SPAN = 3.5                  # same vertical span in both panels, equal aspect
X_HI = 4.0

# the four sketches of panel (a): (R_n, d~) in units of r
SKETCHES = (("inside", 0.42, 0.30, "wall inside ball"),
            ("cross", 0.70, 1.20, "wall crosses boundary"),
            ("enclose", 1.30, 0.20, "bubble encloses ball"),
            ("outside", 0.45, 1.80, "wall outside ball"))
SK_X, SK_Y = (-1.12, 2.30), (-1.78, 1.36)

# colours: the two averaged populations against the neutral explicit one
C_REC = "#A9C4DC"             # recent bubbles, their flux cancels
C_REM = "#E0892F"             # remnant bubbles, their flux survives
C_EXP = "0.88"                # first j_c bubbles, tracked one by one
C_HATCH = "0.42"              # full overlap
C_EDGE = "0.12"               # support edges
C_CONE = "0.12"               # past light cone at eta_*
C_ZERO = "0.30"               # zero of the flux kernel
C_CUT = "#14285F"             # d~ integration ranges
C_BALL = "0.12"               # the ball D_L in the sketches
C_WALL = "#A8322A"            # a bubble wall in the sketches
C_BUB = "#F5DCD6"             # bubble interior in the sketches
C_TXT = "0.15"                # region names
C_TXT_REC = "#24496B"
C_TXT_REM = "#7A3E06"
FS_IN = 8.8                   # region names
FS_SYM = 10.0                 # in-panel symbols

_NO_LINE = (None, "None", "none", "", " ")


# =========================================================================== #
#  geometry, all in units of r
# =========================================================================== #
def edges(y, D):
    """Inner and outer edge of the boundary support at eta_n - eta_* = y, R_n = D - y."""
    Rn = D - y
    return np.abs(R - Rn), R + Rn


def cone(y):
    """d~_star = r + eta_* - eta_n, defined below eta_*."""
    return R - y


def region_tests(D):
    """Membership tests of the named regions of one (d~, eta_n) panel."""
    def lo(y): return abs(R - (D - y))
    def hi(y): return R + D - y
    def fo(y): return D - y - R
    def inside(x, y): return y < D and (D - y) < R and x < R - (D - y)
    return {
        "recent": lambda x, y: 0.0 < y < D and lo(y) < x < hi(y),
        "remnant": lambda x, y: y < 0.0 and max(lo(y), cone(y)) < x < hi(y),
        "explicit": lambda x, y: (y < 0.0 and x < min(cone(y), hi(y))
                                  and not inside(x, y)),
        "fo_recent": lambda x, y: 0.0 < y < D and x < fo(y),
        "outside": lambda x, y: y < D and x > hi(y),
    }


def fill(ax, y, x1, x2, mask, **kw):
    """fill_betweenx on the rows where mask holds."""
    if not np.any(mask & (x2 > x1)):
        return
    ax.fill_betweenx(y, x1, x2, where=mask & (x2 > x1), lw=0.0, **kw)


def hatch(ax, y, x1, x2, mask):
    if not np.any(mask & (x2 > x1)):
        return
    ax.fill_betweenx(y, x1, x2, where=mask & (x2 > x1), facecolor="none",
                     edgecolor=C_HATCH, hatch="////", lw=0.0)


def draw_domain(ax, D, ylo):
    """Regions, edges and light cone of one panel at Delta eta = D."""
    y = np.linspace(ylo, D, 4001)
    lo, hi = edges(y, D)
    fo = np.maximum(D - y - R, 0.0)              # full overlap below d~ = R_n - r
    cn = np.where(y < 0, cone(y), 0.0)           # averaged bubbles lie right of cn
    above, below = y >= 0, y < 0
    z = np.zeros_like(y)

    # boundary support, split into recent, remnant and explicit
    fill(ax, y, lo, hi, above, color=C_REC, zorder=1)
    fill(ax, y, np.maximum(lo, cn), hi, below, color=C_REM, zorder=1)
    fill(ax, y, lo, np.minimum(cn, hi), below, color=C_EXP, zorder=1)
    # full overlap, coloured by population and hatched
    fill(ax, y, z, fo, above, color=C_REC, zorder=1)
    fill(ax, y, np.minimum(cn, fo), fo, below, color=C_REM, zorder=1)
    fill(ax, y, z, np.minimum(cn, fo), below, color=C_EXP, zorder=1)
    hatch(ax, y, z, fo, y <= D)

    # support edges: |r - R_n| (a V with its vertex at eta_n = eta - r) and r + R_n
    ax.plot(lo, y, color=C_EDGE, lw=1.3, zorder=4, solid_capstyle="butt")
    ax.plot(hi, y, color=C_EDGE, lw=1.3, zorder=4, solid_capstyle="butt")
    # zero of the flux kernel inside the support, d~^2 = R_n^2 + r^2
    ax.plot(np.sqrt((D - y) ** 2 + R ** 2), y, color=C_ZERO, lw=1.0, ls=(0, (1.2, 1.6)),
            zorder=3)
    # past light cone of D_L at eta_*: flat inside the ball, d~_star outside it
    yc = np.linspace(ylo, 0.0, 200)
    ax.plot(np.concatenate([[0.0], cone(yc[::-1])]), np.concatenate([[0.0], yc[::-1]]),
            color=C_CONE, lw=1.3, ls=(0, (5, 2.6)), zorder=5)


def cut(ax, x0, x1, y, ticks=()):
    """One d~ integral at fixed eta_n, with end bars and optional inner bars."""
    ax.plot([x0, x1], [y, y], color=C_CUT, lw=1.25, zorder=6, solid_capstyle="butt",
            clip_on=False)
    for xv in (x0, x1) + tuple(ticks):          # unclipped, so a bar on d~ = 0 shows whole
        ax.plot([xv, xv], [y - 0.07, y + 0.07], color=C_CUT, lw=1.25, zorder=6,
                solid_capstyle="butt", clip_on=False)


def frame(ax, D, ylo, ylabel=True):
    ax.set_xlim(0.0, X_HI)
    ax.set_ylim(ylo, ylo + Y_SPAN)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels([r"$0$", r"$r$", r"$2r$", r"$3r$", r"$4r$"])
    yt = [v for v in (-2.0, -1.0, 0.0, 1.0, 2.0) if ylo + 0.05 < v < D - 0.45] + [D]
    lab = {-2.0: r"$\eta_*-2r$", -1.0: r"$\eta_*-r$", 0.0: r"$\eta_*$",
           1.0: r"$\eta_*+r$", 2.0: r"$\eta_*+2r$"}
    ax.set_yticks(yt)
    ax.set_yticklabels([lab.get(v, r"$\eta$") for v in yt])
    ax.tick_params(axis="both", which="major", length=4.0)
    ax.set_xlabel(r"distance of nucleation site $\tilde d$", fontsize=11.5)
    if ylabel:
        ax.set_ylabel(r"nucleation time $\eta_n$", fontsize=11.5)


# =========================================================================== #
#  label placement inside a named region
# =========================================================================== #
def line_pixels(line, r, step=0.8):
    """Points along a drawn line in display pixels, sampled every `step` pixels and kept
    inside its axes when it is clipped, with its half width (or marker radius)."""
    xy = line.get_transform().transform(np.asarray(line.get_xydata(), float))
    xy = xy[np.all(np.isfinite(xy), axis=1)]
    if len(xy) == 0 or not line.get_visible():
        return np.empty((0, 2)), 0.0
    if line.get_linestyle() not in _NO_LINE and len(xy) > 1:
        pts = np.vstack([p0 + (p1 - p0) * np.linspace(
            0.0, 1.0, max(2, int(np.hypot(*(p1 - p0)) / step) + 1))[:, None]
            for p0, p1 in zip(xy[:-1], xy[1:])])
    else:
        pts = xy
    px = line.figure.dpi / 72.0
    rad = 0.5 * line.get_linewidth() * px
    if line.get_marker() not in _NO_LINE:
        rad = max(rad, 0.5 * (line.get_markersize() + line.get_markeredgewidth()) * px)
    if line.get_clip_on() and line.axes is not None:
        bb = line.axes.get_window_extent(r)
        pts = pts[(pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1)
                  & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)]
    return pts, rad


def place_label(ax, s, inside, pref, placed, pad=2.0, step=0.025, rmax=1.6, **kw):
    """Put text s (centred) at the candidate nearest to pref (data units) whose padded
    box lies inside the region test `inside` and inside the axes, and touches no line of
    the axes and no box in `placed`. Appends the box to `placed`. Returns the Text."""
    fig = ax.figure
    t = ax.text(pref[0], pref[1], s, ha="center", va="center", **kw)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bb = t.get_window_extent(r)
    w, h = bb.width + 2 * pad, bb.height + 2 * pad
    axbb = ax.get_window_extent(r)
    lines = [line_pixels(ln, r) for ln in ax.lines]
    inv = ax.transData.inverted()
    g = np.arange(-rmax, rmax + step / 2, step)
    gx, gy = np.meshgrid(g, g)
    order = np.argsort(np.hypot(gx, gy), axis=None)
    fx, fy = np.linspace(0, 1, 5), np.linspace(0, 1, 3)
    for k in order:
        x, y = pref[0] + gx.flat[k], pref[1] + gy.flat[k]
        cx, cy = ax.transData.transform((x, y))
        x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
        if x0 < axbb.x0 + 2 or x1 > axbb.x1 - 2 or y0 < axbb.y0 + 2 or y1 > axbb.y1 - 2:
            continue
        pts = inv.transform([(x0 + a * (x1 - x0), y0 + b * (y1 - y0)) for a in fx for b in fy])
        if not all(inside(px, py) for px, py in pts):
            continue
        hit = False
        for p, rad in lines:
            if len(p) and np.any((p[:, 0] >= x0 - rad) & (p[:, 0] <= x1 + rad)
                                 & (p[:, 1] >= y0 - rad) & (p[:, 1] <= y1 + rad)):
                hit = True
                break
        if hit or any(x0 < q[2] and q[0] < x1 and y0 < q[3] and q[1] < y1 for q in placed):
            continue
        t.set_position((x, y))
        placed.append((x0, y0, x1, y1))
        return t
    t.remove()
    return None


def label_extent(ax, t):
    """Box of a placed text, in data units of ax."""
    ax.figure.canvas.draw()
    return t.get_window_extent(ax.figure.canvas.get_renderer()).transformed(
        ax.transData.inverted())


def leader(ax, xy, xytext, color):
    """A thin arrow from a label to the region it names."""
    ax.annotate("", xy=xy, xytext=xytext,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.7, shrinkA=0.0,
                                shrinkB=0.0, mutation_scale=7), zorder=8)


def halo(color):
    """A stroke in the local fill colour, so a name stays legible over hatching."""
    return [pe.withStroke(linewidth=2.6, foreground=color)]


# =========================================================================== #
#  panel (a): the four positions of a wall relative to the ball
# =========================================================================== #
def circle(x0, rad, n=361):
    th = np.linspace(0.0, 2.0 * np.pi, n)
    return x0 + rad * np.cos(th), rad * np.sin(th)


def draw_sketch(ax, kind, Rn, d, name):
    bx, by = circle(d, Rn)
    if kind == "enclose":
        ax.fill(bx, by, facecolor="white", edgecolor=C_HATCH, hatch="////", lw=0.0)
    else:
        ax.fill(bx, by, color=C_BUB, lw=0.0)
    cx, cy = circle(0.0, R)
    ax.plot(cx, cy, color=C_BALL, lw=1.2, zorder=4)
    ax.plot(bx, by, color=C_WALL, lw=1.6, zorder=5)
    ax.plot([0.0], [0.0], ls="none", marker="o", ms=2.8, color=C_BALL, zorder=6)
    ax.plot([d], [0.0], ls="none", marker="o", ms=2.8, color=C_WALL, zorder=6)
    if kind == "cross":
        # where the wall crosses the sphere
        xi = (R ** 2 + d ** 2 - Rn ** 2) / (2.0 * d)
        yi = np.sqrt(R ** 2 - xi ** 2)
        ax.plot([xi, xi], [yi, -yi], ls="none", marker="o", ms=3.4, mfc=C_BALL, mec="white",
                mew=0.6, zorder=7)
        # r, R_n and d~
        a = np.deg2rad(128.0)
        ax.plot([0.0, R * np.cos(a)], [0.0, R * np.sin(a)], color=C_BALL, lw=0.8, zorder=5)
        b = np.deg2rad(58.0)
        ax.plot([d, d + Rn * np.cos(b)], [0.0, Rn * np.sin(b)], color=C_WALL, lw=0.8,
                zorder=5)
        ax.plot([0.0, d], [0.0, 0.0], color="0.35", lw=0.8, zorder=5)
        # each symbol sits off the middle of its segment, on the side away from the others
        ua, ub = np.array([np.cos(a), np.sin(a)]), np.array([np.cos(b), np.sin(b)])
        pa = 0.5 * R * ua + 0.34 * np.array([-ua[1], ua[0]])
        pb = np.array([d, 0.0]) + (Rn + 0.36) * ub      # beyond the end of the radius
        ax.text(pa[0], pa[1], r"$r$", ha="center", va="center", fontsize=FS_SYM,
                color=C_BALL, zorder=8)
        ax.text(pb[0], pb[1], r"$R_n$", ha="center", va="center", fontsize=FS_SYM,
                color=C_WALL, zorder=8)
        ax.text(0.30, -0.30, r"$\tilde d$", ha="center", va="center", fontsize=FS_SYM,
                color="0.25", zorder=8)
    ax.text(0.5 * (SK_X[0] + SK_X[1]), SK_Y[0] + 0.16, name, ha="center", va="bottom",
            fontsize=9.6, color=C_TXT, zorder=8)
    ax.set_xlim(*SK_X)
    ax.set_ylim(*SK_Y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()


# =========================================================================== #
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    apply_paper_style()
    plt.rcParams["hatch.linewidth"] = 0.55
    plt.rcParams["savefig.bbox"] = "standard"   # the layout is set in inches, no cropping

    # layout in inches, from the bottom: legend, x labels, the two planes, the sketches
    W = 7.4
    pw = 2.91                                   # width of each (d~, eta_n) panel
    ph = pw * Y_SPAN / X_HI
    left_b, gap, bot = 0.86, 0.60, 1.10
    left_c = left_b + pw + gap
    sw = 1.62                                   # width of each sketch
    sh = sw * (SK_Y[1] - SK_Y[0]) / (SK_X[1] - SK_X[0])
    sk_bot = bot + ph + 0.10
    H = sk_bot + sh + 0.04
    fig = plt.figure(figsize=(W, H))
    fx = lambda inch: inch / W
    fy = lambda inch: inch / H

    axB = fig.add_axes([fx(left_b), fy(bot), fx(pw), fy(ph)])
    axC = fig.add_axes([fx(left_c), fy(bot), fx(pw), fy(ph)])
    # four sketches, evenly spread over the width of the two panels
    span0, span1 = 0.30, left_c + pw
    step = (span1 - span0 - sw) / 3.0
    axS = [fig.add_axes([fx(span0 + i * step), fy(sk_bot), fx(sw), fy(sh)]) for i in range(4)]

    # ---- (a) sketches
    for ax, (kind, Rn, d, name) in zip(axS, SKETCHES):
        draw_sketch(ax, kind, Rn, d, name)

    # ---- (b) Delta eta < 2r
    D = DELTAS[0]
    ylo = D + TOP_PAD[0] - Y_SPAN
    draw_domain(axB, D, ylo)
    frame(axB, D, ylo)
    yr = 0.75                                       # a recent bar: full support
    lo, hi = edges(yr, D)
    cut(axB, lo, hi, yr)
    ym = -1.05                                      # a remnant bar: from d~_star
    lo, hi = edges(ym, D)
    cut(axB, cone(ym), hi, ym)

    # ---- (c) Delta eta > 2r
    D2 = DELTAS[1]
    ylo2 = D2 + TOP_PAD[1] - Y_SPAN
    draw_domain(axC, D2, ylo2)
    frame(axC, D2, ylo2, ylabel=False)          # same quantity as (b), its ticks suffice
    yr2 = 1.25                                      # a recent bar with R_n > r
    lo2, hi2 = edges(yr2, D2)
    cut(axC, 0.0, hi2, yr2, ticks=(lo2,))
    ym2 = -0.42                                     # the remnant bar covers the support
    lo2m, hi2m = edges(ym2, D2)
    cut(axC, cone(ym2), hi2m, ym2, ticks=(lo2m,))

    # ---- panel tags, whose boxes the region names must avoid
    placed = {id(a): [] for a in [axB, axC]}
    fig.text(fx(0.08), fy(H - 0.10), "(a)", fontsize=11.0, va="top", ha="left", color="0.25")
    for ax, tag in ((axB, "(b)"), (axC, "(c)")):
        t = ax.text(0.03, 0.965, tag, transform=ax.transAxes, fontsize=11.0, va="top",
                    ha="left", color="0.25", zorder=9)
        fig.canvas.draw()
        e = t.get_window_extent(fig.canvas.get_renderer())
        placed[id(ax)].append((e.x0 - 2, e.y0 - 2, e.x1 + 2, e.y1 + 2))

    # ---- region names
    TB, TC = region_tests(D), region_tests(D2)
    kw = dict(fontsize=FS_IN, zorder=8)
    pB, pC = placed[id(axB)], placed[id(axC)]
    # Delta eta under the remnant bar of (b): the bar has width Delta eta
    place_label(axB, r"$\Delta\eta$", lambda x, y: TB["remnant"](x, y) and y < ym - 0.03,
                (0.5 * (cone(ym) + hi) + 0.2, ym - 0.17), pB, rmax=0.5,
                fontsize=FS_SYM, color=C_CUT, zorder=8)
    place_label(axB, "recent", TB["recent"], (0.75, 0.38), pB, color=C_TXT_REC, **kw)
    # the remnant strip of (b) is cut by the dotted curve and has no room for its name:
    # the name sits in the empty corner with a leader
    trm = place_label(axB, "remnant", TB["outside"], (3.2, -0.25), pB, color=C_TXT_REM,
                      **kw)
    e = label_extent(axB, trm)
    yt = -0.62
    leader(axB, (R + D - yt - 0.28, yt), (0.5 * (e.x0 + e.x1), e.y0 - 0.03), C_TXT_REM)
    place_label(axB, r"first $j_c$ bubbles", TB["explicit"], (0.75, -1.85), pB,
                color=C_TXT, path_effects=halo(C_EXP), **kw)
    place_label(axB, "wall outside ball", TB["outside"], (3.15, 1.0), pB, color=C_TXT, **kw)
    # the wall-inside triangle is too small for its name: a leader from just above it
    tin = place_label(axB, "wall inside ball",
                      lambda x, y: y > D + 0.12 and x > 1.0, (1.95, D + 0.27), pB,
                      rmax=0.4, color=C_TXT, **kw)
    e = label_extent(axB, tin)
    leader(axB, (0.33, D - 0.30), (e.x0 - 0.04, 0.5 * (e.y0 + e.y1)), C_TXT)

    place_label(axC, "bubble\nencloses ball", TC["fo_recent"], (0.45, 0.45), pC,
                color=C_TXT, path_effects=halo(C_REC), linespacing=1.0, **kw)
    place_label(axC, "remnant", TC["remnant"], (3.45, -0.25), pC, color=C_TXT_REM, **kw)
    place_label(axC, r"first $j_c$ bubbles", TC["explicit"], (0.62, -0.62), pC,
                color=C_TXT, path_effects=halo(C_EXP), **kw)
    # the band is narrow everywhere: its name sits in the empty corner with a leader
    tcr = place_label(axC, "wall crosses\nboundary", TC["outside"], (3.35, 2.25), pC,
                      color=C_TXT, linespacing=1.0, **kw)
    e = label_extent(axC, tcr)
    leader(axC, (1.62, 1.55), (e.x0 - 0.04, 0.5 * (e.y0 + e.y1)), C_TXT)

    # ---- legend of the lines
    hs = [Line2D([], [], color=C_EDGE, lw=1.3, label=r"tangent wall, $|r-R_n|$ and $r+R_n$"),
          Line2D([], [], color=C_CONE, lw=1.3, ls=(0, (5, 2.6)),
                 label=r"arrival at $\eta_*$, $\tilde d_\star$"),
          Line2D([], [], color=C_ZERO, lw=1.0, ls=(0, (1.2, 1.6)),
                 label=r"flux kernel zero, $\tilde d^{\,2}=R_n^2+r^2$"),
          Line2D([], [], color=C_CUT, lw=1.25, marker="|", ms=7, mew=1.25,
                 label=r"$\tilde d$-integration range")]
    fig.legend(handles=hs, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(fx(0.5 * (left_b + left_c + pw)), 0.0), columnspacing=2.0,
               handlelength=2.0, handletextpad=0.6, labelspacing=0.35, borderaxespad=0.25,
               fontsize=9.8)

    save_figure(fig, "appD_late_bubbles.pdf", args.out)


if __name__ == "__main__":
    main()
