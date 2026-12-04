"""Collision-averaged wall energy per unit area, Eq. (eq:sigmgamma_avg) (Fig. fig:sigmagamma_avg of the long paper).

The ball L_BALL of the beta/H_* = 5 catalogue history, with wall energies in units of
DeltaV/H_*. Panel (a) follows the first wall to reach the ball (rank j = 1). It shows
the wall that never collides, sigma gamma(eta, eta_j, eta_c > eta), the walls that
collide at three times eta_c, where F_L^{neq j} of Eq. (eq:FLneqj) has fallen to 0.9,
0.5 and 0.1, and the two terms of the second line of Eq. (eq:sigmgamma_avg). These are
the uncollided part, the only one kept in scenario B, and the full average, used in
scenario A. Panel (b) shows the average and its uncollided part for the walls
j = 1, 3, 5, 18 and 100 (deltapt.catalogue.WALLS). The first two nucleate outside D_L and
enter it with sigma gamma already grown, the other three nucleate inside and start from
zero.

The averages and their uncollided parts are the solver's own, written by the dump
data/catalogue/sigmagamma_dump_A_g1692999.dat.gz with one row per step and rank,

    t tau j eta_nuc d jtn Fnotj sg_free unc frag siggam a H

where j is the rank minus one, jtn the nucleation step, Fnotj = F_L^{neq j}, sg_free
the wall that never collides, unc = Fnotj sg_free, frag the collided part and siggam =
unc + frag. The single post-collision walls of (a) are not stored by the solver, which
keeps only their weighted sum. They are rebuilt here with the solver's own recursions
for Eq. (eq:EOM_wall_UR), on its own time grid.

Inputs: data/catalogue/{sigmagamma_dump_A,bkg_A}_g1692999.dat(.gz).
Run: python figures/long/sigmagamma_avg.py [--out DIR]
"""
import argparse
import gzip

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, LogLocator, MultipleLocator, NullFormatter

from deltapt.background import RefBackground
from deltapt.catalogue import (C_LINE, CSTAR, L_BALL, RANK_COLORS, WALLS, t_max,
                               t_reentry)
from deltapt.conformal import add_cosmic_axis, conformal_maps
from deltapt.files import data_path, save_figure
from deltapt.style import apply_paper_style

DUMP_COLUMNS = "t tau j eta_nuc d jtn Fnotj sg_free unc frag siggam a H".split()

T_VIEW = (-0.9, 3.4)               # window in cosmic time t H_*, drawn in eta H_*
T_TICKS = (-0.5, 0, 0.5, 1, 2, 3)  # top axis, t H_*
Y_VIEW = (2.0e-3, 1.0)
FC_LEVELS = (0.9, 0.5, 0.1)        # the eta_c of panel (a), where F_L^{neq j} = these values
C_FREE = "0.15"                    # the wall that never collides
C_FRAG = "0.55"                    # single walls after a collision
C_FRAG_TXT = "0.42"                # their name, a shade darker so the small text stays legible
X_BEFORE = -1.0                    # eta H_* at the middle of the "before collision" name
FS_LAB = 9.6                       # names written next to curves and lines
Y_LINES = 0.60                     # height of the t_max and t_L names


# --------------------------------------------------------------------------- wall recursions
def gamma_free(bg, jn, rhoV0, jt_end):
    """sigma gamma of a wall nucleated at step jn that never collides, Eq. (eq:EOM_wall_UR)
    with the driving term on. Explicit Euler in dR = d tau on the solver grid, as the
    solver integrates it. Index = jt - jn."""
    tau, a, H = bg.eta, bg.a, bg.H
    g = np.zeros(jt_end - jn)
    if len(g) < 2:
        return g
    gam = rhoV0 * (tau[jn + 1] - tau[jn]) * a[jn + 1] / 2.0
    g[1] = gam
    for jt in range(jn + 2, jt_end):
        dR = tau[jt] - tau[jt - 1]
        R = tau[jt] - tau[jn]
        gam += dR * (a[jt] * rhoV0 - (2.0 * gam / R) * (1.0 + 3.0 * R * a[jt] * H[jt] / 2.0))
        g[jt - jn] = gam
    return g


def decay_factor(bg, jn, jt):
    """Factor by which a collided wall decays over step jt, Eq. (eq:EOM_wall_UR) with the
    driving term off."""
    dR = bg.eta[jt] - bg.eta[jt - 1]
    R = bg.eta[jt] - bg.eta[jn]
    return 1.0 - dR * (2.0 / R) * (1.0 + 3.0 * R * bg.a[jt] * bg.H[jt] / 2.0)


def gamma_after(bg, jn, jc, gfree, jt_end):
    """sigma gamma(eta, eta_j, eta_c) of a wall that collides at step jc, on steps
    jc .. jt_end - 1."""
    out = np.empty(jt_end - jc)
    g = gfree[jc - jn]
    out[0] = g
    for i, jt in enumerate(range(jc + 1, jt_end), start=1):
        g *= decay_factor(bg, jn, jt)
        out[i] = g
    return out


def load_dump(bg):
    """Rows of the dump per rank j, with the solver step jt of each row."""
    # the solver does not flush the dump at exit, so its last line can be cut short
    with gzip.open(data_path("catalogue", f"sigmagamma_dump_A_{CSTAR}.dat.gz"), "rt") as fh:
        good = [ln for ln in fh if not ln.startswith("#") and len(ln.split()) == 13]
    table = np.loadtxt(good)
    rows = {}
    for jcode in np.unique(table[:, 2]).astype(int):
        sub = table[table[:, 2] == jcode]
        r = {c: sub[:, i] for i, c in enumerate(DUMP_COLUMNS)}
        r["jt"] = np.rint((r["t"] - bg.t[0]) / bg.dt).astype(int)
        rows[jcode + 1] = r
    return rows


# --------------------------------------------------------------------------- tilted names
def label_along(ax, xs, ys, x0, text, color, side, fs):
    """A name written along a curve, parallel to the chord of the curve under the label on
    screen, and set off by half a font size plus 2.5 points on side +1 (above a rising
    curve) or -1."""
    fig = ax.figure
    fig.canvas.draw()
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    ok = np.isfinite(xs) & np.isfinite(ys) & (ys > 0)
    xs, ys = xs[ok], ys[ok]
    P = ax.transData.transform(np.column_stack([xs, ys]))
    i = int(np.argmin(np.abs(xs - x0)))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    half = 0.5 * 0.5 * fs * len(text) * fig.dpi / 72.0          # about half the label, in px
    i0 = max(0, int(np.searchsorted(s, s[i] - half)))
    i1 = min(len(s) - 1, int(np.searchsorted(s, s[i] + half)))
    dP = P[i1] - P[i0]
    ang = float(np.degrees(np.arctan2(dP[1], dP[0])))
    ang = ang - 180.0 if ang > 90.0 else (ang + 180.0 if ang < -90.0 else ang)
    th = np.radians(ang)
    dist = 0.5 * fs + 2.5
    off = side * dist * np.array([-np.sin(th), np.cos(th)])
    return ax.annotate(text, (xs[i], ys[i]), xytext=(float(off[0]), float(off[1])),
                       textcoords="offset points", ha="center", va="center", rotation=ang,
                       rotation_mode="anchor", fontsize=fs, color=color, zorder=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    bg = RefBackground(tag="A", cstar=CSTAR)
    rhoV0 = float(bg.rhoV0)            # DeltaV in the solver's units, H_* = 1
    norm = 1.0 / rhoV0
    tmax, tL = t_max(bg), t_reentry(bg, L_BALL)
    # every time is drawn as eta H_*, with a(0) = 1 and eta(0) = 0
    t2eta, _ = conformal_maps(bg.t, bg.a)
    eta_bg = t2eta(bg.t)

    rows = load_dump(bg)
    cols = dict(zip(WALLS, RANK_COLORS))

    # panel (a): rank 1
    r1 = rows[1]
    jn1 = int(r1["jtn"][0])
    jt_hi = int(np.searchsorted(bg.t, T_VIEW[1])) + 2
    gf1 = gamma_free(bg, jn1, rhoV0, jt_hi)
    # the wall that never collides is drawn only while false vacuum is left for it to
    # sweep, so it ends where Fbar = 1e-10 Fbar(0)
    jt_win = min(jt_hi, int(np.argmax(bg.F <= 1e-10 * bg.F[0])) + 1)
    x_free, g_free = eta_bg[jn1:jt_win], gf1[:jt_win - jn1]
    live = r1["Fnotj"] >= 0             # rows where the solver still stores F_L^{neq j}
    jcs = [int(r1["jt"][live][np.argmax(r1["Fnotj"][live] <= lev)]) for lev in FC_LEVELS]

    apply_paper_style()
    plt.rcParams["legend.fontsize"] = 9.4
    plt.rcParams["savefig.bbox"] = "standard"
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.4, 3.75), sharey=True)
    fig.subplots_adjust(left=0.090, right=0.988, bottom=0.215, top=0.868, wspace=0.07)

    # (a) one wall
    axA.plot(x_free, g_free * norm, color=C_FREE, lw=1.3, ls=(0, (1.2, 1.6)), zorder=3)
    for jc in jcs:
        g = gamma_after(bg, jn1, jc, gf1, jt_hi)
        axA.plot(eta_bg[jc:jt_hi], g * norm, color=C_FRAG, lw=0.9, zorder=2)
    axA.plot(t2eta(r1["t"]), np.where(r1["unc"] > 0, r1["unc"], np.nan) * norm,
             color=cols[1], lw=1.6, ls=(0, (4.0, 2.0)), zorder=4)
    axA.plot(t2eta(r1["t"]), r1["siggam"] * norm, color=cols[1], lw=1.9, zorder=5)

    # (b) every rank
    for j in WALLS:
        r = rows[j]
        axB.plot(t2eta(r["t"]), np.where(r["unc"] > 0, r["unc"], np.nan) * norm,
                 color=cols[j], lw=1.3, ls=(0, (4.0, 2.0)), zorder=3)
        axB.plot(t2eta(r["t"]), r["siggam"] * norm, color=cols[j], lw=1.7, zorder=4)

    eta_max, eta_L = float(t2eta(tmax)), float(t2eta(tL))
    for ax, tag in ((axA, "(a)"), (axB, "(b)")):
        ax.axvline(eta_max, color=C_LINE, lw=1.1, ls=":", zorder=1)
        ax.axvline(eta_L, color=C_LINE, lw=1.1, ls="--", zorder=1)
        ax.set_xlim(*t2eta(np.array(T_VIEW)))
        ax.set_yscale("log")
        ax.set_ylim(*Y_VIEW)
        ax.set_xlabel(r"conformal time $\eta\,H_\star$")
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * 0.1),
                                              numticks=100))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.text(0.025, 0.955, tag, transform=ax.transAxes, fontsize=11.0, va="top",
                ha="left", color="0.25", zorder=9)
    axA.set_ylabel(r"wall energy per area $\sigma\gamma\,H_\star/\Delta V$")

    # names next to what they name: t_max and t_L at the top of their lines, j = 1 at the
    # start of its curve in (a)
    def name(ax, x, y, s, color, dx=0.0, dy=0.0, ha="right", va="center"):
        ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va=va, fontsize=FS_LAB, color=color, zorder=9)

    for ax in (axA, axB):
        name(ax, eta_max, Y_LINES, r"$t_{\max}$", C_LINE, dx=-3.0)
        name(ax, eta_L, Y_LINES, r"$t_L$", C_LINE, dx=-3.0)
    name(axA, float(t2eta(r1["t"][0])), float(r1["siggam"][0]) * norm, r"$j=1$", cols[1],
         dy=-5.0, ha="center", va="top")

    # the walls of (b) in a legend: the three that nucleate inside D_L all start from
    # zero within 0.4 of each other in eta, too close to name them along the curves
    legW = axB.legend(handles=[Line2D([], [], color=cols[j], lw=1.7, label=r"$j=%d$" % j)
                               for j in WALLS],
                      loc="lower left", bbox_to_anchor=(0.015, 0.015), ncol=1,
                      fontsize=FS_LAB, handlelength=1.6, labelspacing=0.25,
                      borderpad=0.4, framealpha=0.93, edgecolor="0.75", fancybox=False)
    legW.get_frame().set_linewidth(0.7)

    # the benchmark of this realisation, in the empty lower-left corner of (a), boxed like
    # the walls of (b)
    axA.text(0.035, 0.04, r"$\beta/H_\star=%g$" "\n" r"$L\mathcal{H}_{\max}=%.2f$"
             % (bg.beta, L_BALL * float(np.max(bg.calH))), transform=axA.transAxes,
             ha="left", va="bottom", fontsize=FS_LAB, color="0.15", linespacing=1.35,
             zorder=9, bbox=dict(boxstyle="square,pad=0.4", fc="white", alpha=0.93,
                                 ec="0.75", lw=0.7))

    # the two line styles mean the same in both panels, so one legend under them
    handles = [
        Line2D([], [], color="0.25", lw=1.9,
               label=r"average over collision times $\overline{\sigma\gamma}_j$ (used for scenario A)"),
        Line2D([], [], color="0.25", lw=1.6, ls=(0, (4.0, 2.0)),
               label=r"uncollided part $F_L^{\neq j}\,\sigma\gamma(\eta,\eta_j,\eta_c>\eta)$ "
                     r"(used for scenario B)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               frameon=False, handlelength=2.2, columnspacing=1.2, borderpad=0.3)

    # cosmic time on top. Minor ticks every 0.1 up to t H_* = 1, then every 0.5, where a
    # has grown and 0.1 in t is less than two points in eta.
    t_minor = [round(v, 1) for v in np.arange(-0.9, 1.05, 0.1)] + [1.5, 2.5]
    for ax in (axA, axB):
        add_cosmic_axis(ax, bg.t, bg.a, major=T_TICKS,
                        minor=[v for v in t_minor if v not in T_TICKS],
                        label=r"cosmic time $t\,H_\star$")

    # the single-wall names of (a), written along their curves, before and after the
    # earliest of the three collisions
    g_c1 = gamma_after(bg, jn1, jcs[0], gf1, jt_hi) * norm
    x_c1 = eta_bg[jcs[0]:jt_hi]
    y_after = 0.055
    x_after = float(np.interp(-np.log(y_after), -np.log(g_c1), x_c1))
    label_along(axA, x_free, g_free * norm, X_BEFORE, "before collision", C_FREE, +1, FS_LAB)
    label_along(axA, x_c1, g_c1, x_after, "after collision", C_FRAG_TXT, -1, FS_LAB)

    save_figure(fig, "sigmagamma_avg.pdf", args.out)


if __name__ == "__main__":
    main()
