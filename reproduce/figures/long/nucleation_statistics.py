"""Arrival time and nucleation distance of the j-th bubble of a ball (Fig. fig:nuc_walls of the long paper).

Panel (a) is the arrival-time law of the j-th bubble to reach D_L, Eq. (eq:p_etaj), as a
density per unit cosmic time. Panel (b) is the law of its nucleation distance, Eq.
(eq:pd) averaged over the arrival time, Eq. (eq:p_dj). Both are evaluated on the
background of the beta/H_* = 5 catalogue, for the ball L_BALL. The triangles mark one
draw from these laws, the history of the catalogue itself, with bubbles ranked by
arrival (bubbles from outside the ball included).

Inputs: data/catalogue/{bkg_A,catalogue_A}_g1692999.dat.
Run: python figures/long/nucleation_statistics.py [--out DIR]
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Annotation, Text
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter
from scipy.special import gammaln

from deltapt.background import RefBackground, nucleation_rate
from deltapt.catalogue import (C_LINE, CSTAR, L_BALL, RANK_COLORS, RANKS, arrival_eta,
                               load_catalogue, t_max)
from deltapt.conformal import add_conformal_axis
from deltapt.files import save_figure
from deltapt.style import apply_paper_style

T_GRID_HI = 1.8           # end of the time grid. N_L(1.8) ~ 1e5, so every rank <= 100 has arrived
T_VIEW = (-0.92, 1.18)    # window of panel (a), t H_*
X_VIEW = (0.0, 3.6)       # window of panel (b), d_j / L
Y_VIEW_B = (2.0e-4, 6.0)
RANK_FS = 9.8             # rank names on panel (a)
TOP_FS = 9.6              # names of the vertical lines


class ArrivalLaw:
    """N_L, dN_L/deta and the rank laws of one ball, on the solver's time grid."""

    def __init__(self, bg, L, t_hi=T_GRID_HI):
        self.L = float(L)
        n = int(np.searchsorted(bg.t, t_hi)) + 1
        self.t, self.eta, self.a = bg.t[:n].copy(), bg.eta[:n].copy(), bg.a[:n].copy()
        # Gamma a^4, nucleations per unit comoving volume and conformal time
        self.G = nucleation_rate(self.t, bg.beta, bg.gpb) * self.a ** 4
        e, G = self.eta, self.G

        # trapezoid weights in eta_n from the start of the grid up to eta
        de = np.diff(e)
        w = np.zeros((n, n))
        for k in range(1, n):
            w[k, :k] += 0.5 * de[:k]
            w[k, 1:k + 1] += 0.5 * de[:k]
        R = np.clip(e[:, None] - e[None, :], 0.0, None)

        # the two channels of Eq. (eq:dNLdeta): nucleation inside D_L and arrival at its
        # boundary, with R' = 1
        rate_in = 4.0 * np.pi / 3.0 * G * L ** 3
        rate_out = 4.0 * np.pi * np.sum(w * G[None, :] * (L + R) ** 2, axis=1)
        self.rate = rate_in + rate_out
        # N_L as the integral of its rate, so that p(eta_j) integrates to one exactly.
        # It agrees with Eq. (eq:Nkbar) evaluated directly.
        self.N = np.concatenate([[0.0], np.cumsum(0.5 * (self.rate[1:] + self.rate[:-1]) * de)])
        # deta/dt of the grid itself, so that int p dt = int p deta to quadrature accuracy
        self.deta_dt = np.gradient(e, self.t)

    def log_poisson(self, j):
        """log of N^(j-1) e^(-N) / (j-1)!"""
        N = np.maximum(self.N, 1e-300)
        return (j - 1) * np.log(N) - N - gammaln(j)

    def p_t(self, j):
        """Eq. (eq:p_etaj) per unit t H_*, the density in eta times deta/dt = 1/a."""
        return np.exp(np.log(self.rate) + self.log_poisson(j)) * self.deta_dt

    def p_d(self, j, d):
        """Eq. (eq:p_dj). The factor dN_L/deta of Eq. (eq:p_etaj) cancels the one of
        Eq. (eq:pd), which leaves

            p(d_j) = 4 pi d_j^2 int deta N^(j-1)/(j-1)! e^(-N) Gamma a^4 (eta - max(d_j - L, 0)).
        """
        e, L = self.eta, self.L
        weight = np.exp(self.log_poisson(j))
        logG = np.log(self.G)
        out = np.empty_like(d)
        for i, di in enumerate(d):
            en = e - max(di - L, 0.0)                     # nucleation time for arrival at e
            Gn = np.where(en >= e[0], np.exp(np.interp(en, e, logG)), 0.0)
            out[i] = 4.0 * np.pi * di ** 2 * np.trapezoid(weight * Gn, e)
        return out


# --------------------------------------------------------------------------- label placement
# A rank name is put at the first of a list of candidate spots where it touches no other
# text, legend, arrow, line or marker, all measured in display pixels.
_NOMARK = (None, "None", "none", "", " ")


def _line_points(line, renderer, step=0.8):
    """Pixels covered by a Line2D (its densified polyline, or its markers) and a radius."""
    if not line.get_visible():
        return np.empty((0, 2)), 0.0
    px = line.figure.dpi / 72.0
    xy = line.get_transform().transform(np.asarray(line.get_xydata(), float))
    xy = xy[np.all(np.isfinite(xy), axis=1)]
    if len(xy) == 0:
        return np.empty((0, 2)), 0.0
    has_line = line.get_linestyle() not in _NOMARK
    has_mark = line.get_marker() not in _NOMARK
    if has_line and len(xy) > 1:
        seg = []
        for p0, p1 in zip(xy[:-1], xy[1:]):
            m = max(2, int(np.hypot(*(p1 - p0)) / step) + 1)
            seg.append(p0 + (p1 - p0) * np.linspace(0.0, 1.0, m)[:, None])
        pts = np.vstack(seg)
    else:
        pts = xy
    rad = 0.5 * line.get_linewidth() * px if has_line else 0.0
    if has_mark:
        rad = max(rad, 0.5 * (line.get_markersize() + line.get_markeredgewidth()) * px)
    if line.get_clip_on() and line.axes is not None:
        bb = line.axes.get_window_extent(renderer)
        keep = ((pts[:, 0] >= bb.x0 - 0.5) & (pts[:, 0] <= bb.x1 + 0.5)
                & (pts[:, 1] >= bb.y0 - 0.5) & (pts[:, 1] <= bb.y1 + 0.5))
        pts = pts[keep]
    return pts, rad


def _box_hits_points(bb, pts, rad, pad):
    if len(pts) == 0:
        return False
    r = rad + pad
    return bool(np.any((pts[:, 0] >= bb.x0 - r) & (pts[:, 0] <= bb.x1 + r)
                       & (pts[:, 1] >= bb.y0 - r) & (pts[:, 1] <= bb.y1 + r)))


def _boxes_meet(a, b, pad):
    return a.x0 < b.x1 + pad and b.x0 < a.x1 + pad and a.y0 < b.y1 + pad and b.y0 < a.y1 + pad


def _drawn_tick_labels(fig):
    """Tick labels that are drawn. Ticks outside the view keep stale Text objects."""
    keep, every = set(), set()
    for ax in [x for a in fig.axes for x in [a] + list(getattr(a, "child_axes", []))]:
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                every.update((id(tk.label1), id(tk.label2)))
            if not axis.get_visible():
                continue
            for tk in axis._update_ticks():
                for lab in (tk.label1, tk.label2):
                    if lab.get_visible():
                        keep.add(id(lab))
    return keep, every


def _obstacles(fig):
    """Display boxes of every drawn text, legend frame and arrow, and the pixels of
    every line, after a draw of the canvas."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    keep, every = _drawn_tick_labels(fig)
    texts = []
    for t in fig.findobj(Text):
        if not (t.get_visible() and t.get_text().strip()):
            continue
        if id(t) in every and id(t) not in keep:
            continue
        texts.append((t, t.get_window_extent(r)))
    legends = [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    frames = [lg.get_window_extent(r) for lg in legends]
    arrows = [an.arrow_patch.get_window_extent(r) for an in fig.findobj(Annotation)
              if an.arrow_patch is not None and an.get_visible()]
    lines = [_line_points(ln, r) for ax in fig.axes for ln in ax.lines]
    return texts, frames, arrows, lines


def place_label(ax, text, candidates, color, fs, pad=1.6):
    """Put text at the first candidate (x, y, dx_pt, dy_pt, ha, va) that stays inside the
    axes and touches nothing. Falls back to the first candidate."""
    fig = ax.figure
    for (x, y, dx, dy, ha, va) in candidates:
        t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=fs, color=color, zorder=9)
        texts, frames, arrows, lines = _obstacles(fig)
        bb = t.get_window_extent(fig.canvas.get_renderer())
        axbb = ax.get_window_extent(fig.canvas.get_renderer())
        clash = (bb.x0 < axbb.x0 + 2 or bb.x1 > axbb.x1 - 2
                 or bb.y0 < axbb.y0 + 2 or bb.y1 > axbb.y1 - 2)
        clash = clash or any(_box_hits_points(bb, pts, rad, pad) for pts, rad in lines)
        clash = clash or any(_boxes_meet(bb, ob, pad) for o, ob in texts if o is not t)
        clash = clash or any(_boxes_meet(bb, fb, pad) for fb in frames)
        clash = clash or any(_boxes_meet(bb, ab, pad) for ab in arrows)
        if not clash:
            return t
        t.remove()
    x0, y0, dx, dy, ha, va = candidates[0]
    return ax.annotate(text, (x0, y0), xytext=(dx, dy), textcoords="offset points",
                       ha=ha, va=va, fontsize=fs, color=color, zorder=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    bg = RefBackground(tag="A", cstar=CSTAR)
    L = L_BALL
    tmax = t_max(bg)
    law = ArrivalLaw(bg, L)

    # the history of the catalogue, ranked by arrival at D_L
    eta_nuc, d = load_catalogue()
    eta_arr = arrival_eta(eta_nuc, d, L)
    order = np.argsort(eta_arr)
    t_hist, d_hist = bg.t_of_eta(eta_arr[order]), d[order]

    dgrid = np.unique(np.concatenate([np.linspace(1e-3, L, 160),
                                      np.linspace(L, X_VIEW[1] * L * 1.02, 420)]))
    PT = {j: law.p_t(j) for j in RANKS}
    PD = {j: law.p_d(j, dgrid) for j in RANKS}

    apply_paper_style()
    plt.rcParams["legend.fontsize"] = 9.6
    plt.rcParams["savefig.bbox"] = "standard"
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.4, 3.60))
    fig.subplots_adjust(left=0.084, right=0.988, bottom=0.132, top=0.858, wspace=0.245)
    cols = dict(zip(RANKS, RANK_COLORS))

    # (a) arrival-time laws
    m = (law.t >= T_VIEW[0] - 0.05) & (law.t <= T_VIEW[1] + 0.05)
    for j in RANKS:
        axA.plot(law.t[m], PT[j][m], "-", color=cols[j], lw=1.7, zorder=4,
                 solid_capstyle="round")
    for j in RANKS:
        th = float(t_hist[j - 1])
        axA.plot([th], [float(np.interp(th, law.t, PT[j]))], ls="none", marker="v", ms=5.6,
                 mfc=cols[j], mec="white", mew=0.7, zorder=6)
    axA.axvline(tmax, color=C_LINE, lw=1.1, ls=":", zorder=1)
    axA.set_xlim(*T_VIEW)
    axA.set_yscale("log")
    axA.set_ylim(1.0e-2, 1.2e2)
    axA.set_xlabel(r"$\tilde t_j\,H_\star$")
    axA.set_ylabel(r"$p(\tilde t_j;L)$")

    # (b) distance laws
    x = dgrid / L
    mb = x <= X_VIEW[1]
    for j in RANKS:
        axB.plot(x[mb], (L * PD[j])[mb], "-", color=cols[j], lw=1.7, zorder=4,
                 solid_capstyle="round")
    for j in RANKS:
        xh = float(d_hist[j - 1] / L)
        axB.plot([xh], [float(np.interp(xh, x, L * PD[j]))], ls="none", marker="v", ms=5.6,
                 mfc=cols[j], mec="white", mew=0.7, zorder=6)
    axB.axvline(1.0, color=C_LINE, lw=1.0, ls=(0, (4, 3)), zorder=1)
    axB.set_xlim(*X_VIEW)
    axB.set_yscale("log")
    axB.set_ylim(*Y_VIEW_B)
    axB.set_xlabel(r"$d_j/L$")
    axB.set_ylabel(r"$p(d_j/L)$")

    for ax, tag in ((axA, "(a)"), (axB, "(b)")):
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * 0.1),
                                              numticks=100))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.text(0.025, 0.955, tag, transform=ax.transAxes, fontsize=11.0, va="top",
                ha="left", color="0.25", zorder=9)

    handles = [Line2D([], [], color=cols[j], lw=2.0, label=r"$j=%d$" % j) for j in RANKS]
    handles.append(Line2D([], [], ls="none", marker="v", ms=5.6, mfc="0.35", mec="white",
                          mew=0.7, label="one history"))
    legend = axB.legend(handles=handles, loc="upper right", ncol=1, handlelength=1.5,
                        labelspacing=0.22, borderpad=0.40, handletextpad=0.5,
                        borderaxespad=0.5)
    legend.get_frame().set_linewidth(0.7)

    # the d_j = L line is named above panel (b), with a short connector
    y_top = 1.045
    axB.plot([1.0, 1.0], [1.0, y_top - 0.012], color=C_LINE, lw=0.8, alpha=0.8,
             clip_on=False, transform=axB.get_xaxis_transform(), zorder=8)
    axB.text(1.0, y_top, r"$d_j=L$", ha="center", va="bottom", fontsize=TOP_FS, color=C_LINE,
             transform=axB.get_xaxis_transform(), clip_on=False, zorder=9)

    # The top of (a) carries the conformal-time axis, so t_max and t_L are named inside
    # the frame, in the empty upper right corner. t_L lies to the right of the window,
    # so its name carries an arrow pointing past the frame.
    y_in = 0.965
    axA.annotate(r"$t_{\max}$", (tmax, y_in), xycoords=axA.get_xaxis_transform(),
                 xytext=(3.0, 0.0), textcoords="offset points", ha="left", va="top",
                 fontsize=TOP_FS, color=C_LINE, zorder=9)
    w_arrow = 0.045                                   # arrow length in axes fraction
    tl = axA.text(1.0 - w_arrow - 0.022, y_in - 0.085, r"$t_L$", ha="right", va="top",
                  fontsize=TOP_FS, color=C_LINE, transform=axA.transAxes, zorder=9)
    fig.canvas.draw()
    tb = tl.get_window_extent(fig.canvas.get_renderer()).transformed(axA.transAxes.inverted())
    yc = 0.5 * (tb.y0 + tb.y1)
    axA.annotate("", xy=(0.996, yc), xytext=(0.996 - w_arrow, yc), xycoords="axes fraction",
                 annotation_clip=False,
                 arrowprops=dict(arrowstyle="-|>", color=C_LINE, lw=0.8, shrinkA=0.0,
                                 shrinkB=0.0, mutation_scale=7))

    # conformal time on the top axis of (a)
    add_conformal_axis(axA, bg.t, bg.a, major=(-1, -0.5, 0, 0.5),
                       minor=[round(v, 1) for v in np.arange(-1.5, 0.75, 0.1)
                              if round(v, 1) not in (-1.0, -0.5, 0.0, 0.5)])

    # Rank names on (a). Upper left of the peak is tried first. It names this curve
    # unambiguously, because the next rank always peaks further right.
    for j in RANKS:
        p = PT[j]
        ip = int(np.argmax(p))
        tp, pp = float(law.t[ip]), float(p[ip])
        cands = [(tp, pp, -1, dy, "right", "bottom") for dy in (3, 4, 6, 9)]
        cands += [(tp, pp, 0, dy, "center", "bottom") for dy in (4, 6, 9)]
        for h in np.geomspace(0.9, 0.05, 14):
            lf = law.t[:ip][np.argmin(np.abs(p[:ip] - h * pp))]
            cands.append((float(lf), h * pp, -3, 0, "right", "center"))
        cands += [(tp, pp, 1, dy, "left", "bottom") for dy in (3, 4, 6, 9)]
        place_label(axA, r"$j=%d$" % j, cands, cols[j], RANK_FS)

    save_figure(fig, "nucleation_statistics.pdf", args.out)


if __name__ == "__main__":
    main()
