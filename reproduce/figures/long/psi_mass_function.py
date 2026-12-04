"""PBH mass function of the scenario B population (Fig. fig:psi_mass_function of the long paper).

Panels (a) and (b) open the beta/H_* = 3 mass function into bands of the collapse scale.
The kept histories of the precise scenario B population are split into eight quantile
bands of L_max. The survival of x = delta/delta_c in each band is fitted on its far tail
with the compressed exponential S(x) = exp[-(x/x0)^c], Eq. (eq:S_comp) without prefactor
since S is conditional on the band. The bands of one rate share the exponent c and each
has its own x0. Fitting c band by band let one band with a slower fitted decay set the
high-mass end of the curve, from a tail extrapolated far beyond its last history. The
fitted density goes through the mass law, Eqs. (eq:Mcrit) and (eq:xofM), into
beta(M; L_max) of Eq. (eq:beta_pbh). Summing the bands with their population share and
the growth factor [H(t_L)/H_*]^{1/2} gives psi(M) of Eq. (eq:psi_M) up to a constant.

Panel (c) draws the band sum of (b) at every rate (solid), and for comparison the
single-mass form of Eq. (eq:PBH_final) (dashed): the joint compressed fit of the survival
integrated over L_max (tail_fits_B.json, Eq. eq:joint_fit), dbar_c of Eq. (eq:Delta_of_x)
(tail_threshold_B.json), and one horizon mass Mbar, the average of M_{L_max}^{-1/2} over the
top 1% in x as for xi = [H(t_L)/H_*]^{1/2}. With one mass the curve stops at the mass of
maximal compaction for Mbar, while the band sum continues to the heavier holes of the
larger collapse scales.

Every curve is divided by its own integral Omega_PBH, Eq. (eq:Omega_PBH), in which the
constant prefactor cancels.

(a) Density of x per band at beta/H_* = 3, measured with its 1 sigma band, and fitted.
(b) The beta/H_* = 3 mass function split into its bands, all divided by the same
    Omega_PBH, so they add up to the black sum.
(c) psi/Omega_PBH for beta/H_* = 3 to 8, band sum (solid, peaks marked) and Eq.
    (eq:PBH_final) (dashed), each divided by its own integral.

Masses are in units of the horizon mass at L_max calH_max = 1, Eq. (eq:MH_of_L).

Inputs: data/reduced/{precise_B, tail_fits_B}.json.
Run: python figures/long/psi_mass_function.py [--out DIR]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, LogLocator, NullFormatter

from deltapt.collapse import GAMMA_CC, K_CC
from deltapt.colors import SCALE_CMAP, rate_colors
from deltapt.files import load_json, save_figure
from deltapt.scale_bands import quantile_bands
from deltapt.survival import band_ranks, binomial_band, empirical_survival
from deltapt.style import apply_paper_style
from deltapt.threshold import F_W

BETAS = (3, 4, 5, 6, 7, 8)
NBAND = 8
MIN_BAND = 40              # fewest histories a band needs to be fitted
DECOMPOSE_BETA = 3         # the rate opened into its bands in (a) and (b)

# d ln M_H / d ln L_max at re-entry. There calH L = 1, so M_H is proportional to
# 1/H = a L. With a ~ t^{1/2} and re-entry times t_L ~ L^s it is 1 + s/2, and s = 1.564
# is the slope taken from the re-entry times of the solver grid.
DLNMH_DLNL = 1.78

# 1/calH_max per rate, the values of data/reduced/inv_calH_max.json (written by
# pipeline/inv_calH_max.py) rounded to three decimals. The paper figure uses these
# rounded values. The full values move the mass axis by up to 0.2 percent.
INV_CALH_MAX = {3: 0.569, 4: 0.539, 5: 0.536, 6: 0.542, 7: 0.552, 8: 0.563}

# Windows in the survival S on which the compressed exponential is fitted, from the most
# extreme down. The first window holding COMP_MIN_PTS histories is used, so every band is
# fitted on the farthest part of its tail that it resolves.
COMP_WINDOWS = ((1e-6, 1e-3), (1e-5, 1e-2), (1e-4, 1e-1), (1e-3, 3e-1))
COMP_MIN_PTS = 40

# Fraction of the histories, ranked by x, over which the horizon mass Mbar of Eq.
# (eq:PBH_final) is averaged. The same top 1% sets xi in the abundance of Fig. bound_treh.
TOP_TAIL = 0.01

XLO, XHI = 1.5e-2, 30.0                       # mass window of (b) and (c)
SUM_LABEL_M = 0.12                            # mass at which "sum" is written in (b)
SLOPE_X, SLOPE_Y0 = (2.4e-2, 1.2e-1), 6.0e-8   # ends of the slope guide in (c)


# ---------------------------------------------------------------- tail of one band
def tail_points(x):
    """(log x, log(-log S)) on the far tail of one band, or None.

    S is the survival within the band, rank/n. For S = exp[-(x/x0)^c] these points lie on
    the straight line log(-log S) = c log x - c log x0. They are taken in the first window
    of COMP_WINDOWS that holds enough histories.
    """
    xs = np.sort(x)[::-1]
    S = np.arange(1, xs.size + 1) / float(x.size)
    for s_lo, s_hi in COMP_WINDOWS:
        win = (S >= s_lo) & (S < s_hi)
        if int(win.sum()) >= COMP_MIN_PTS:
            break
    else:
        return None
    xf, log_s = xs[win], np.log(S[win])
    ok = (log_s < 0) & (xf > 0)
    if int(ok.sum()) < COMP_MIN_PTS:
        return None
    return np.log(xf[ok]), np.log(-log_s[ok])


def fit_shared_exponent(points):
    """Common c and one x0 per band of S(x) = exp[-(x/x0)^c], from the tail points of the
    bands of one rate: straight lines of one slope c and one intercept -c log x0 per band,
    fitted together by least squares. Returns (c, [x0 per band]), or None."""
    dx = np.concatenate([u - u.mean() for u, _ in points])
    dy = np.concatenate([v - v.mean() for _, v in points])
    c = float(np.dot(dx, dy) / np.dot(dx, dx))
    if not np.isfinite(c) or c <= 0:
        return None
    return c, [float(np.exp(u.mean() - v.mean() / c)) for u, v in points]


def density_x(x, band):
    """P(x) = -dS/dx = (c/x0) (x/x0)^{c-1} exp[-(x/x0)^c] of the band's fitted tail."""
    c, x0 = band["c"], band["x0"]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        u = np.asarray(x, float) / x0
        out = (c / x0) * u ** (c - 1.0) * np.exp(-(u ** c))
    return np.where(np.isfinite(out), out, 0.0)


def bands_of_rate(x, L_max, dc, n_tot, inv_calH_max):
    """The fitted L_max bands of one rate, as a list of dicts.

    frac    share of the histories attempted, so discarded histories count as not
            collapsing
    weight  growth factor [H(t_L)/H_*]^{1/2} of Eq. (eq:psi_M), proportional to
            M_H^{-1/2}, set to 1 at the median L_max
    dc      median threshold delta_c of the band
    c, x0   fitted compressed exponential, c common to the bands of the rate
    u, M    median L_max calH_max of the band and its horizon mass M_{L_max}
    x       the measured ratios of the band
    x_lo    lower edge in x of the window the tail is fitted on
    """
    _, masks = quantile_bands(L_max, NBAND, min_count=MIN_BAND)
    kept = [(m, tail_points(x[m])) for _, m in masks]
    kept = [(m, p) for m, p in kept if p is not None]
    fit = fit_shared_exponent([p for _, p in kept])
    if fit is None:
        return []
    c, x0s = fit
    L_ref = float(np.median(L_max))
    bands = []
    for (m, pts), x0 in zip(kept, x0s):
        L_c = float(np.median(L_max[m]))
        u = L_c / inv_calH_max
        bands.append(dict(frac=float(m.sum()) / n_tot,
                          weight=(L_c / L_ref) ** (-0.5 * DLNMH_DLNL),
                          dc=float(np.median(dc[m])), c=c, x0=x0,
                          u=u, M=u ** DLNMH_DLNL, x=x[m], x_lo=float(np.exp(pts[0].min()))))
    return bands


def single_scale(x, L_max, inv_calH_max, fits, beta, dbar_c):
    """The population of Eq. (eq:PBH_final) for one rate, in the dict layout of a band.

    c, x0   joint compressed fit of the survival integrated over L_max, Eq. (eq:joint_fit),
            evaluated at this rate: c + c' t and x0 = s exp(-(m + m' t)/c), t = beta - rate_ref
    dc      dbar_c of Eq. (eq:Delta_of_x), the mean delta_c over the top 5% in x
    M       Mbar, the horizon mass M_{L_max} averaged as M^{-1/2} over the top TOP_TAIL in x
    frac    P(>0), so that the integral over ln M is beta_PBH of Eq. (eq:beta_tot)
    """
    joint = fits["joint"]["precise"]
    q = joint["coef"]["stretched"]
    t = beta - joint["rate_ref"]
    c = q[0] + q[1] * t
    x0 = joint["scale"][str(beta)] * np.exp(-(q[2] + q[3] * t) / c)
    top = np.argsort(x)[::-1][:max(1, int(TOP_TAIL * x.size))]
    M_L = (L_max[top] / inv_calH_max) ** DLNMH_DLNL
    entry = fits["precise"][str(beta)]
    return dict(frac=float((x > 0).sum()) / entry["n_ref"], weight=1.0,
                dc=float(dbar_c), c=float(c), x0=float(x0),
                M=float(np.mean(M_L ** -0.5) ** -2))


# ---------------------------------------------------------------- mass function
def dbeta_dlnM(M, band):
    """beta(M; L_max) of Eq. (eq:beta_pbh) for one band, M in units of the horizon mass
    at L_max calH_max = 1.

    With m = M/(K M_{L_max}), Eq. (eq:xofM) gives C(M) = Cbar_c + m^{1/gamma} and
    delta(M) = 2f (1 - s), s = sqrt(1 - C/f). Integrating the delta function over x,
    with dC/dx = dbar_c s, gives

        beta = (K/gamma) m^{1 + 1/gamma} P(delta(M)) / s,   P(delta) = P(x)/dbar_c.

    Masses with C(M) >= f do not exist, since the compaction saturates at f.
    """
    m = np.asarray(M, float) / (K_CC * band["M"])
    dcb = band["dc"]
    Ccb = dcb - dcb * dcb / (4.0 * F_W)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        C = Ccb + m ** (1.0 / GAMMA_CC)
        s = np.sqrt(1.0 - C / F_W)
        delta = 2.0 * F_W * (1.0 - s)
        out = ((K_CC / GAMMA_CC) * m ** (1.0 + 1.0 / GAMMA_CC)
               * (density_x(delta / dcb, band) / dcb) / s)
    return np.where(np.isfinite(out) & (C < F_W), out, 0.0)


def peak_mass(band, n=4001):
    """Mass at which beta(M; L_max) of one band peaks, found on a grid.

    The grid is centred on the closed-form peak of an exponential tail with the local slope
    lambda = c x0^{-c} of the fit at x = 1 and the mass law written in delta,
    M = K M_{L_max} [delta_c (1 + gamma)/lambda]^gamma. It is widened until the maximum is
    interior. Only the mass grid of the figure depends on this.
    """
    lam_eff = band["c"] * band["x0"] ** (-band["c"])
    M0 = float(K_CC * band["M"] * (band["dc"] * (1.0 + GAMMA_CC) / lam_eff) ** GAMMA_CC)
    if not np.isfinite(M0) or M0 <= 0.0:
        M0 = float(K_CC * band["M"])
    for span in (2.0, 4.0, 8.0, 16.0):
        Mg = M0 * np.logspace(-span, span, int(n))
        y = dbeta_dlnM(Mg, band)
        y = np.where(np.isfinite(y), y, 0.0)
        if not (y.max() > 0.0):
            continue
        i = int(np.argmax(y))
        if 0 < i < Mg.size - 1:
            return float(Mg[i])
    return M0


def psi_of_M(M, bands):
    """psi(M) up to a constant, Eq. (eq:psi_M) as a sum over bands, and the band terms."""
    parts = [b["frac"] * b["weight"] * dbeta_dlnM(M, b) for b in bands]
    return np.sum(parts, axis=0), parts


# ---------------------------------------------------------------- drawing helpers
def panel_tag(ax, text, pad=0.028):
    """Panel letter in the upper left corner, at the axis-label size."""
    ax.text(pad, 1 - pad, text, transform=ax.transAxes, ha="left", va="top",
            fontsize=plt.rcParams["axes.labelsize"], zorder=9)


def slope_guide(ax, x0, x1, y0, slope, label, off_pt=(5.0, -3.0)):
    """Power-law guide from x0 to x1, with a horizontal label below its middle."""
    y1 = y0 * (x1 / x0) ** slope
    ax.plot([x0, x1], [y0, y1], "-", color="0.35", lw=1.1, zorder=3)
    xm, ym = np.sqrt(x0 * x1), np.sqrt(y0 * y1)
    ax.annotate(label, xy=(xm, ym), xytext=off_pt, textcoords="offset points",
                ha="left", va="top", fontsize=plt.rcParams["legend.fontsize"],
                color="0.25", zorder=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    apply_paper_style(scale=1.6)      # the 11.4 in canvas is printed at text width
    precise = load_json("reduced", "precise_B.json")
    fits = load_json("reduced", "tail_fits_B.json")
    dbar = {int(b): v["p5"]["dc_mean"]
            for b, v in load_json("reduced", "tail_threshold_B.json")["rates"].items()}

    bands, single = {}, {}
    for beta in BETAS:
        pop = precise[str(beta)]
        x = np.asarray(pop["ratio"], float)
        L_max = np.asarray(pop["Lmax"], float)
        bands[beta] = bands_of_rate(x, L_max, np.asarray(pop["dc"], float),
                                    int(pop["n_tot"]), INV_CALH_MAX[beta])
        single[beta] = single_scale(x, L_max, INV_CALH_MAX[beta], fits, beta, dbar[beta])

    # One mass grid for every rate, set by the peaks. Sixteen e-folds below the lowest
    # peak the m^{1+1/gamma} rise has fallen by tens of decades.
    peaks = np.array([peak_mass(b) for beta in BETAS
                      for b in bands[beta] + [single[beta]]])
    lnM = np.linspace(np.log(peaks.min()) - 16.0, np.log(peaks.max()) + 2.5, 6000)
    Mg = np.exp(lnM)

    # (a) and (b): the band sum of Eq. (eq:psi_M) at the rate opened into its bands
    tot_c, parts_c = psi_of_M(Mg, bands[DECOMPOSE_BETA])
    Om_c = float(np.trapezoid(tot_c, lnM))

    # (c): the band sum at every rate, and Eq. (eq:PBH_final) for comparison
    curves = {}
    for beta in BETAS:
        tot = psi_of_M(Mg, bands[beta])[0]
        one = dbeta_dlnM(Mg, single[beta])
        curves[beta] = dict(tot=tot, Om=float(np.trapezoid(tot, lnM)),
                            Mpk=float(Mg[int(np.argmax(tot))]),
                            one=one, Om1=float(np.trapezoid(one, lnM)))

    fig = plt.figure(figsize=(11.4, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.06],
                          left=0.072, right=0.935, bottom=0.070, top=0.985,
                          wspace=0.30, hspace=0.265)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # (a) and (b) are keyed on the collapse scale, so they use SCALE_CMAP and not the
    # rate ramp. The ramp starts a little below the smallest band so that no band is
    # drawn near black, the colour of the sum.
    rows = bands[DECOMPOSE_BETA]
    uu = np.array([b["u"] for b in rows])
    span = float(uu.max() - uu.min())
    norm = Normalize(vmin=uu.min() - 0.10 * span, vmax=uu.max())
    band_colors = [SCALE_CMAP(norm(b["u"])) for b in rows]

    # ---------------------------------------------------------------- panel (a)
    # the survival within each band, Eq. (eq:S_comp), measured with its 68% binomial
    # band and fitted
    XA, YA_FLOOR = 1.12, 1e-6
    for b, col in zip(rows, band_colors):
        xs = np.sort(b["x"])[::-1]
        S = empirical_survival(xs, xs.size)
        lo, hi = binomial_band(xs.size, xs.size)
        sel = band_ranks(xs.size)
        ax_a.fill_between(xs[sel], np.maximum(lo[sel], YA_FLOOR),
                          np.nan_to_num(hi[sel], nan=1.0), color=col, alpha=0.30, lw=0.0,
                          zorder=2)
        ax_a.plot(xs, S, "-", color=col, lw=1.6, solid_capstyle="round", zorder=4)
        xf = np.linspace(b["x_lo"], XA, 200)     # fitted tail, from the start of its window
        ax_a.plot(xf, np.exp(-(xf / b["x0"]) ** b["c"]), ls=(0, (3.6, 2.0)), color=col,
                  lw=1.15, zorder=3)
    ax_a.axvline(1.0, color="k", ls=":", lw=1.4, zorder=2)
    ax_a.set_yscale("log")
    ax_a.set_xlim(0.0, XA)
    ax_a.set_ylim(YA_FLOOR, 40.0)       # room above S = 1 for the panel tag
    ax_a.set_xlabel(r"$x=\delta^{(C)}/\delta^{(C)}_c$", labelpad=5)
    ax_a.set_ylabel(r"$P(>x\,|\,L_{\rm max})$", labelpad=4)
    ax_a.xaxis.set_minor_locator(AutoMinorLocator(5))
    # "0" at the origin, so the label stays clear of the 10^-4 of the y axis
    ax_a.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _p: "0" if abs(v) < 1e-12 else "%.1f" % v))
    ax_a.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax_a.yaxis.set_minor_locator(
        LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * 0.1), numticks=200))
    ax_a.yaxis.set_minor_formatter(NullFormatter())
    ax_a.grid(which="major", axis="both", color="0.75", lw=0.5, alpha=0.5, zorder=0)
    panel_tag(ax_a, r"(a)  $\beta/H_\star=%.0f$" % DECOMPOSE_BETA)
    handles_a = [Line2D([], [], color="0.35", lw=1.6, label="measured"),
                 Patch(facecolor="0.35", alpha=0.35, lw=0, label=r"$1\sigma$"),
                 Line2D([], [], color="0.35", lw=1.15, ls=(0, (3.6, 2.0)),
                        label="fitted tail")]
    leg = ax_a.legend(handles=handles_a, loc="lower left", bbox_to_anchor=(0.020, 0.018),
                      frameon=True, framealpha=0.93, edgecolor="0.75", fancybox=False,
                      handlelength=2.0, borderpad=0.45, labelspacing=0.30)
    leg.get_frame().set_linewidth(0.7)
    leg.set_zorder(8)

    # ---------------------------------------------------------------- panel (b)
    for part, col in zip(parts_c, band_colors):
        ax_b.plot(Mg, part / Om_c, "-", color=col, lw=1.5, zorder=4)
    ax_b.plot(Mg, tot_c / Om_c, "-", color="k", lw=2.4, zorder=5)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(XLO, XHI)
    ax_b.set_ylim(max(1e-30, tot_c.max() / Om_c * 1e-9), tot_c.max() / Om_c * 60.0)
    ax_b.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax_b.yaxis.set_minor_locator(
        LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * 0.1), numticks=200))
    ax_b.yaxis.set_minor_formatter(NullFormatter())
    ax_b.set_ylabel(r"$\psi(M)\,/\,\Omega_{\rm PBH}$", labelpad=4)
    cax = ax_b.inset_axes([1.028, 0.0, 0.032, 1.0])
    sm = ScalarMappable(norm=norm, cmap=SCALE_CMAP)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r"$L_{\rm max}\mathcal{H}_{\max}$", fontsize=plt.rcParams["axes.labelsize"])
    cb.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"])
    cb.outline.set_linewidth(plt.rcParams["axes.linewidth"])
    # The sum is named on its rising side rather than in a one-entry legend.
    i_lab = int(np.argmin(np.abs(np.log(Mg / SUM_LABEL_M))))
    ax_b.annotate("sum", xy=(Mg[i_lab], tot_c[i_lab] / Om_c), xytext=(-3.0, 3.0),
                  textcoords="offset points", ha="right", va="bottom",
                  fontsize=plt.rcParams["legend.fontsize"], zorder=7)
    panel_tag(ax_b, r"(b)  $\beta/H_\star=%.0f$" % DECOMPOSE_BETA)

    # ---------------------------------------------------------------- panel (c)
    colors = rate_colors(BETAS)
    handles_c = []
    for beta in BETAS:
        col = colors[beta]
        tot, Om, Mpk = curves[beta]["tot"], curves[beta]["Om"], curves[beta]["Mpk"]
        ax_c.plot(Mg, tot / Om, "-", color=col, lw=2.0, zorder=4)
        ax_c.plot(Mg, curves[beta]["one"] / curves[beta]["Om1"], ls=(0, (4.0, 2.2)),
                  color=col, lw=1.4, zorder=3)
        ax_c.plot([Mpk], [tot.max() / Om], marker="o", ms=5.0, color=col,
                  mec="white", mew=0.8, zorder=6)
        handles_c.append(Line2D([], [], color=col, lw=2.4, label="%.0f" % beta))
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(XLO, XHI)
    ax_c.set_ylim(1e-9, 6.0)
    ax_c.set_yticks(10.0 ** np.arange(-9.0, 0.5, 3.0))
    ax_c.set_yticks(10.0 ** np.arange(-9.0, 0.5, 1.0), minor=True)
    ax_c.yaxis.set_minor_formatter(NullFormatter())
    ax_c.set_ylabel(r"$\psi(M)\,/\,\Omega_{\rm PBH}$", labelpad=4)
    panel_tag(ax_c, r"(c)")
    leg = ax_c.legend(handles=handles_c, ncol=3, loc="upper right",
                      bbox_to_anchor=(0.985, 0.965), frameon=True, framealpha=0.92,
                      edgecolor="0.75", fancybox=False, handlelength=1.6,
                      columnspacing=1.0, handletextpad=0.5, labelspacing=0.30,
                      borderpad=0.45, title=r"rate $\beta/H_\star$")
    leg.get_frame().set_linewidth(0.7)
    leg.set_zorder(8)
    # matplotlib sizes a legend title from font.size, so it is set to the label size
    leg.get_title().set_fontsize(plt.rcParams["legend.fontsize"])
    ax_c.add_artist(leg)
    styles = [Line2D([], [], color="0.3", lw=2.0, label=r"sum over $L_{\rm max}$ bins"),
              Line2D([], [], color="0.3", lw=1.4, ls=(0, (4.0, 2.2)),
                     label=r"pooled tail, one mass $\bar M$")]
    # under the rate legend, right of the beta/H = 3 tail
    leg2 = ax_c.legend(handles=styles, loc="upper right", bbox_to_anchor=(0.985, 0.70),
                       frameon=True, framealpha=0.92, edgecolor="0.75", fancybox=False,
                       handlelength=1.6, handletextpad=0.5, borderpad=0.45,
                       labelspacing=0.30)
    leg2.get_frame().set_linewidth(0.7)
    leg2.set_zorder(8)

    for ax in (ax_b, ax_c):
        ax.set_xlabel(r"$M\,/\,M_{\mathcal{H}_{\max}}$", labelpad=5)
        ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
        ax.xaxis.set_minor_locator(
            LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * 0.1), numticks=200))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(which="major", axis="both", color="0.75", lw=0.5, alpha=0.5, zorder=0)

    # Below its peak every curve rises as M^{1 + 1/gamma}, the critical-collapse slope.
    slope_guide(ax_c, SLOPE_X[0], SLOPE_X[1], SLOPE_Y0, 1.0 + 1.0 / GAMMA_CC,
                r"$\psi\propto M^{\,1+1/\gamma_{\rm c}}$")

    # The gridspec margins were set for a page cropped to the drawn content, which
    # includes the colorbar outside the axes of (b).
    save_figure(fig, "psi_mass_function.pdf", args.out, bbox_inches="tight")


if __name__ == "__main__":
    main()
