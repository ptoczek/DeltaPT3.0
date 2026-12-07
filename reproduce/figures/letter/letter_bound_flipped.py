"""Reheating temperature above which PBHs exceed the dark matter (Fig. fig:bound of the letter).

T_reh runs along the horizontal axis and beta/H_* up the vertical one, so the excluded
side of each curve is to its right. The points are the precise estimate with the
compressed exponential of Eq. (eq:compressed) fitted jointly over the rates. f_PBH
follows from Eq. (eq:fPBH), with beta_PBH weighted by the tail average
xi = <[H(t_L)/H_*]^{1/2}> of Eq. (eq:Omega_PBH) of the long paper. The lines interpolate
the points in log10 T_reh (PCHIP). Scenario B shades its excluded region. The scenario A
points at the rates of deltapt.bounds.HIGH_RATES, above the computed ones, are the
precise points of the long paper's Fig. fig:bound_treh, from 1e4 fast histories per rate
(pipeline/highrate.py).
The dotted lines are the earlier bounds of Gouttenoire and Volansky and of Lewicki,
Toczek and Vaskonen, labelled along the curves. The arrow marks the bound of
Franciolini, Gouttenoire and Jinno, which lies below the panel. The top axis gives the
peak mass of Eq. (eq:mass).

Inputs: data/reduced/{tail_fits_A, tail_fits_B, xi_tail, highrate_A}.json and
data/external/ltv2402_bound_digitised.json.
Run: python figures/letter/letter_bound_flipped.py [--out DIR]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

from deltapt import bounds
from deltapt.bounds import COLOR_A, COLOR_B, COLOR_FGJ, COLOR_GV, COLOR_LTV
from deltapt.files import load_json, save_figure
from deltapt.style import LETTER_FIGSIZE, apply_letter_style

T_LO, T_HI = 1e-4, 1e16            # panel range in T_reh [GeV]
Y_HI = 11.5                        # top of the panel, the bottom is the slowest computed rate
Y_EXT_A = 12.0                     # the scenario A line runs up to this rate, above the top
GV_BETA_MAX = 12.0                 # upper end of the root search for the GV bound
TXT = 17.0                         # one size for every word on the canvas (axis-label size)
LW_P = 2.6
MS, MEW = 6.0, 1.4
LW_REF = 1.8                       # the two earlier bounds
LS_REF = (0, (0.01, 2.0))          # both dotted, round dots, told apart by colour and label
FGJ_LOG10_T = 1.5                  # log10 T_reh [GeV] of the arrow marking the FGJ bound


def label_along(ax, x_log, y_of, text, color, above, size, shift=(0.0, 0.0)):
    """A label written along the curve y_of(log10 T) at log10 T = x_log, rotated to the
    slope of the curve on screen measured over +-0.6 decades, set just above or below it
    and moved by `shift` points after the rotation.
    Call it once the limits and scales of the axes are set."""
    p0 = ax.transData.transform((10.0 ** (x_log - 0.6), y_of(x_log - 0.6)))
    p1 = ax.transData.transform((10.0 ** (x_log + 0.6), y_of(x_log + 0.6)))
    angle = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    return ax.annotate(text, xy=(10.0 ** x_log, y_of(x_log)),
                       xytext=(shift[0], (6 if above else -10) + shift[1]),
                       textcoords="offset points", ha="center",
                       va="bottom" if above else "top", rotation=angle,
                       rotation_mode="anchor", fontsize=size, color=color, zorder=6)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    fits, xi = bounds.load_inputs()
    rates = {s: bounds.computed_rates(fits[s]) for s in ("A", "B")}
    treh = {s: bounds.treh_bound(fits[s], xi, s, "precise", rates[s]) for s in ("A", "B")}
    high = load_json("reduced", "highrate_A.json")["rates"]
    y_lo = min(rates["B"])

    apply_letter_style()
    fig, ax = plt.subplots(figsize=LETTER_FIGSIZE)

    ax.axvspan(T_LO, bounds.T_BBN, color="0.85", lw=0, zorder=0)
    ax.text(np.sqrt(T_LO * bounds.T_BBN), 4.65, "BBN", ha="center", va="center",
            fontsize=TXT, color="0.30", rotation=90)

    # The two earlier bounds, thin lines under ours.
    x_ltv, y_ltv = bounds.ltv_curve(np.log10(T_LO), np.log10(T_HI))
    ax.plot(10.0 ** x_ltv, y_ltv, color=COLOR_LTV, lw=LW_REF, ls=LS_REF,
            dash_capstyle="round", zorder=3)
    lg = np.linspace(np.log10(T_LO), np.log10(T_HI), 801)
    ax.plot(10.0 ** lg, bounds.gv_curve(lg, GV_BETA_MAX, y_lo, Y_HI), color=COLOR_GV,
            lw=LW_REF, ls=LS_REF, dash_capstyle="round", zorder=3)

    # Precise lines between the first and the last computed rate. Scenario A continues
    # straight above the last rate, off the top of the panel.
    rB = np.array(rates["B"], float)
    line_B = bounds.log_treh_line(rB, treh["B"])
    yy = np.linspace(rB[0], rB[-1], 600)
    ax.plot(10.0 ** line_B(yy), yy, color=COLOR_B, lw=LW_P, zorder=4, solid_capstyle="butt")
    yf = np.linspace(rB[0], rB[-1], 1500)
    tf = 10.0 ** line_B(yf)
    ax.fill_betweenx(yf, np.minimum(tf, T_HI), T_HI, where=tf < T_HI, color=COLOR_B,
                     alpha=0.17, lw=0, zorder=1.5)
    rA = np.array(rates["A"], float)
    yy = np.linspace(rA[0], max(rA[-1], Y_EXT_A), 600)
    ax.plot(10.0 ** bounds.log_treh_line(rA, treh["A"])(yy), yy, color=COLOR_A, lw=LW_P,
            zorder=4.5, solid_capstyle="butt")

    # The joint fit at each computed rate. Points outside the panel in T_reh are not
    # drawn, and markers on the bottom edge are drawn whole.
    for s, col in (("B", COLOR_B), ("A", COLOR_A)):
        t = treh[s]
        ins = (t < T_HI) & (t > T_LO)
        ax.plot(t[ins], np.array(rates[s], float)[ins], ls="none", marker="o", ms=MS,
                color=col, mec=col, mfc=col, mew=MEW, zorder=6, clip_on=False)

    # Scenario A above the computed rates, precise estimate of the joint fit over 6 to 12
    # (pipeline/highrate.py), drawn like the other rates.
    for b in bounds.HIGH_RATES:
        ax.plot(10.0 ** high[str(b)]["log10_T_precise"], b, ls="none", marker="o", ms=MS,
                color=COLOR_A, mec=COLOR_A, mew=MEW, zorder=6)

    ax.text(10 ** 8.5, 4.4, r"$f_{\rm PBH}>1$", fontsize=TXT, color=bounds.COLOR_B_TEXT,
            ha="center", va="center", zorder=6)
    ax.text(10 ** -2.0, 8.4, "scenario A", fontsize=TXT, color=COLOR_A, ha="left",
            va="center", zorder=6)
    ax.text(10 ** 15.7, 5.55, "scenario B", fontsize=TXT, color=COLOR_B, ha="right",
            va="center", zorder=6)

    ax.set_xscale("log")
    ax.set_xlim(T_LO, T_HI)
    ax.set_ylim(y_lo, Y_HI)
    ax.set_xlabel(r"Reheating temperature $T_{\rm reh}$ [GeV]")
    ax.set_ylabel(r"Transition rate $\beta/H_\star$")
    ax.xaxis.set_major_locator(FixedLocator([1e-3, 1, 1e3, 1e6, 1e9, 1e12, 1e15]))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=40))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="both", top=False)

    top = ax.secondary_xaxis("top", functions=(bounds.peak_mass, bounds.treh_of_peak_mass))
    top.set_xlabel(r"$M_\star$ [$M_\odot$]", labelpad=6)
    top.xaxis.set_major_locator(FixedLocator([1e5, 1e-1, 1e-7, 1e-13, 1e-19, 1e-25, 1e-31]))
    top.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=80))
    top.xaxis.set_minor_formatter(NullFormatter())
    top.tick_params(axis="x", which="both", direction="in")

    # The FGJ bound lies below the panel: an arrow at the bottom edge points down to it.
    ax.annotate("", xy=(10 ** FGJ_LOG10_T, y_lo + 0.02),
                xytext=(10 ** FGJ_LOG10_T, y_lo + 0.42),
                arrowprops=dict(arrowstyle="-|>", color=COLOR_FGJ, lw=0.9, mutation_scale=8,
                                shrinkA=0, shrinkB=0), zorder=6)
    ax.annotate("Franciolini, Gouttenoire, Jinno 2025", xy=(10 ** FGJ_LOG10_T, y_lo + 0.20),
                xytext=(4, 4.32), textcoords="offset points", ha="left", va="center",
                fontsize=0.6 * TXT, color=COLOR_FGJ, zorder=6)

    label_along(ax, 4.8, lambda v: float(np.interp(v, x_ltv, y_ltv)),
                "Lewicki, Toczek, Vaskonen 2024", COLOR_LTV, False, 0.6 * TXT)
    # Moved 1 mm left and 1 mm down on the page (4.32 pt on the canvas, which is set at
    # 0.48 textwidth), away from the right edge of the frame.
    label_along(ax, 12.6, lambda v: bounds.gv_beta(v, GV_BETA_MAX),
                "Gouttenoire, Volansky 2023", COLOR_GV, True, 0.6 * TXT, shift=(-4.32, -4.32))

    save_figure(fig, "letter_bound_flipped.pdf", args.out)


if __name__ == "__main__":
    main()
