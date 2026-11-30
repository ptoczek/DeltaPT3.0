"""Reheating temperature above which PBHs exceed the dark matter (Fig. fig:bound_treh of the long paper).

At fixed rate f_PBH grows linearly with T_reh, Eq. (eq:Omega_PBH), so each scenario and
rate has a temperature above which f_PBH > 1. Lines and points use the compressed
exponential of Eq. (eq:S_comp) fitted jointly over the rates, Eq. (eq:joint_fit), solid
lines and filled points for the precise estimate, dashed lines and open points for the
fast one. Bands span the four tail forms of Eq. (eq:tail_forms) around the precise line.
Lines and bands are interpolated in log10 T_reh between the computed rates and continued
straight beyond them. Diamonds are scenario A at the rates of deltapt.bounds.HIGH_RATES,
from the fast arm fitted at each rate alone. Thin lines are the earlier bounds of
Gouttenoire and Volansky and of Lewicki, Toczek and Vaskonen, and the arrow marks the
bound of Franciolini, Gouttenoire and Jinno, which lies below the panel.

Inputs: data/reduced/{tail_fits_A, tail_fits_B, xi_tail, highrate_A}.json and
data/external/ltv2402_bound_digitised.json.
Run: python figures/long/bound_treh.py [--out DIR]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

from deltapt import bounds
from deltapt.bounds import COLOR_A, COLOR_B, COLOR_FGJ, COLOR_GV, COLOR_LTV, FORM
from deltapt.files import load_json, save_figure
from deltapt.style import apply_paper_style

T_LO, T_HI = 1e-4, 1e16            # panel range in T_reh [GeV]
Y_LO, Y_HI = 2.88, 12.0            # panel range in beta/H_*
Y_EXT = 12.5                       # lines and bands run up to this rate, above the top edge
TXT = 12.5                         # one size for every word on the canvas (axis-label size)
LW_P, LW_F = 2.0, 1.5              # precise (solid) and fast (dashed) lines
DASH = (0, (5, 2.5))
MS, MEW = 4.6, 1.1
MS_D = MS + 0.4                    # diamonds of the high-rate points
DY = {"fast": -0.08, "precise": 0.08}    # fast and precise points set apart vertically
LW_REF = 1.3                       # the two earlier bounds
LS_GV = (0, (0.01, 2.0))           # dotted, round dots
LS_LTV = (0, (6.0, 2.2, 1.2, 2.2))       # dash-dotted
FGJ_LOG10_T = 5.0                  # log10 T_reh [GeV] of the arrow marking the FGJ bound
LEGEND_GREY = "0.25"


def treh_form_band(fits, xi, scenario, rates):
    """Lowest and highest T_reh at f_PBH = 1 over the four tail forms, precise estimate.
    A form whose abundance vanishes is put at T_reh = 1e30 GeV, far off the panel."""
    T = []
    for form in bounds.TAIL_FORMS:
        v = np.array([fits["precise"][str(b)]["beta_weighted"][form] for b in rates], float)
        n = np.array([bounds.norm(xi, scenario, b) for b in rates])
        T.append(np.where(v > 0, 1.0 / (n * np.where(v > 0, v, 1.0)), 1e30))
    T = np.minimum(np.array(T), 1e30)
    return T.min(axis=0), T.max(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    fits, xi = bounds.load_inputs()
    high = load_json("reduced", "highrate_A.json")
    rates = {s: bounds.computed_rates(fits[s]) for s in ("A", "B")}
    y = {s: np.array(rates[s], float) for s in ("A", "B")}
    treh = {(s, side): bounds.treh_bound(fits[s], xi, s, side, rates[s])
            for s in ("A", "B") for side in ("fast", "precise")}
    color = {"A": COLOR_A, "B": COLOR_B}

    apply_paper_style()
    plt.rcParams["savefig.bbox"] = "standard"
    plt.rcParams["hatch.linewidth"] = 0.5
    # The legend under the panel has four rows. The axes keep the height and the top
    # margin they have on a 7.0 x 4.27 in canvas with axes from 0.2892 to 0.8712, and the
    # canvas grows at the bottom by one legend row of 0.217 in.
    h0, row = 4.27, 0.217
    hf = h0 + row
    fig, ax = plt.subplots(figsize=(7.0, hf))
    fig.subplots_adjust(left=0.088, right=0.985, bottom=(0.2892 * h0 + row) / hf,
                        top=1.0 - (1.0 - 0.8712) * h0 / hf)

    ax.axvspan(T_LO, bounds.T_BBN, color="0.85", lw=0, zorder=0)
    ax.text(np.sqrt(T_LO * bounds.T_BBN), Y_LO + 0.80 * (Y_HI - Y_LO), "BBN", ha="center",
            va="center", fontsize=TXT, color="0.30", rotation=90, zorder=1)

    # Scenario B excluded region, hatched, right of the precise line.
    yd = np.linspace(Y_LO, Y_EXT, 1200)
    td = 10.0 ** bounds.log_treh_line(y["B"], treh["B", "precise"])(yd)
    ax.fill_betweenx(yd, np.minimum(td, T_HI), T_HI, where=td < T_HI, facecolor="none",
                     edgecolor=COLOR_B, alpha=0.32, hatch="//", lw=0, zorder=1.5)

    # The two earlier bounds, thin lines under ours.
    xL, yL = bounds.ltv_curve(np.log10(T_LO), np.log10(T_HI))
    ax.plot(10.0 ** xL, yL, color=COLOR_LTV, lw=LW_REF, ls=LS_LTV, dash_capstyle="round",
            zorder=3)
    lg = np.linspace(np.log10(T_LO), np.log10(T_HI), 801)
    ax.plot(10.0 ** lg, bounds.gv_curve(lg, 16.0, Y_LO, Y_HI), color=COLOR_GV, lw=LW_REF,
            ls=LS_GV, dash_capstyle="round", zorder=3)

    def precise_line(s, zorder):
        line = bounds.log_treh_line(y[s], treh[s, "precise"])
        yy = np.linspace(min(Y_LO, y[s][0]), max(y[s][-1], Y_EXT), 600)
        ax.plot(10.0 ** line(yy), yy, color=color[s], lw=LW_P, zorder=zorder,
                solid_capstyle="butt")

    precise_line("B", 4)
    for s in ("B", "A"):
        yy = np.linspace(Y_LO, Y_EXT, 400)
        ax.plot(10.0 ** bounds.log_treh_line(y[s], treh[s, "fast"])(yy), yy, color=color[s],
                lw=LW_F, ls=DASH, zorder=5)
    precise_line("A", 4.5)

    for s, zorder in (("B", 3.6), ("A", 3.7)):
        lo, hi = treh_form_band(fits[s], xi, s, rates[s])
        yy = np.linspace(Y_LO, Y_EXT, 600)
        ax.fill_betweenx(yy, 10.0 ** bounds.log_treh_line(y[s], lo)(yy),
                         10.0 ** bounds.log_treh_line(y[s], hi)(yy), color=color[s],
                         alpha=0.28, lw=0, zorder=zorder)

    # The joint fit at each computed rate. Points right of the panel are not drawn.
    for s in ("B", "A"):
        for side in ("fast", "precise"):
            t = treh[s, side]
            ins = t < T_HI
            ax.plot(t[ins], (y[s] + DY[side])[ins], ls="none", marker="o", ms=MS,
                    color=color[s], mec=color[s],
                    mfc=color[s] if side == "precise" else "white", mew=MEW, zorder=6)

    # Scenario A above the computed rates (pipeline/highrate.py). The precise diamond is
    # the fast one shifted by the precise/fast gain continued from the computed rates.
    for b in bounds.HIGH_RATES:
        e = high[str(b)]
        for side in ("fast", "precise"):
            ax.plot(10.0 ** e["log10_T_" + side][FORM], b + DY[side], ls="none", marker="D",
                    ms=MS_D, color=COLOR_A, mec=COLOR_A,
                    mfc=COLOR_A if side == "precise" else "white", mew=MEW, zorder=6)

    box = dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.9)
    ax.text(1e12, 4.45, r"$f_{\rm PBH}>1$", fontsize=TXT, color=bounds.COLOR_B_TEXT,
            ha="center", va="center", zorder=6, bbox=box)
    ax.text(10 ** 1.2, 7.85, "scenario A", fontsize=TXT, color=COLOR_A, ha="right",
            va="center", zorder=6)
    ax.text(10 ** 15.8, 7.62, "scenario B", fontsize=TXT, color=COLOR_B, ha="right",
            va="center", zorder=6)

    ax.set_xscale("log")
    ax.set_xlim(T_LO, T_HI)
    ax.set_ylim(Y_LO, Y_HI)
    ax.set_xlabel(r"reheating temperature $T_{\rm reh}$ [GeV]", labelpad=3)
    ax.set_ylabel(r"transition rate $\beta/H_\star$")
    ax.xaxis.set_major_locator(FixedLocator([1e-3, 1, 1e3, 1e6, 1e9, 1e12, 1e15]))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=40))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="both", top=False)

    top = ax.secondary_xaxis("top", functions=(bounds.peak_mass, bounds.treh_of_peak_mass))
    top.set_xlabel(r"$M_\star$ [$M_\odot$]", labelpad=5)
    top.xaxis.set_major_locator(FixedLocator([1e5, 1e-1, 1e-7, 1e-13, 1e-19, 1e-25, 1e-31]))
    top.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=80))
    top.xaxis.set_minor_formatter(NullFormatter())
    top.tick_params(axis="x", which="both", direction="in")

    # Under the panel: the two estimators in the words of Sec. sec:fast_approx, the tail
    # band, the high-rate diamonds and the three earlier bounds.
    k = LEGEND_GREY
    entries = [
        (Line2D([], [], color=k, lw=LW_P, marker="o", ms=MS, mec=k, mew=MEW), "precise"),
        (Line2D([], [], color=k, lw=LW_F, ls=DASH, marker="o", ms=MS, mfc="white", mec=k,
                mew=MEW), "fast"),
        (Patch(fc="0.55", alpha=0.45, lw=0), "tail continuations"),
        ((Line2D([], [], ls="none", marker="D", ms=MS_D, color=k, mec=k, mew=MEW),
          Line2D([], [], ls="none", marker="D", ms=MS_D, mfc="white", mec=k, mew=MEW)),
         r"one rate, $10^4$ histories"),
        (Line2D([], [], color=COLOR_LTV, lw=LW_REF, ls=LS_LTV, dash_capstyle="round"),
         "Lewicki, Toczek, Vaskonen 2024"),
        (Line2D([], [], color=COLOR_GV, lw=LW_REF, ls=LS_GV, dash_capstyle="round"),
         "Gouttenoire, Volansky 2023"),
        (Line2D([], [], color=COLOR_FGJ, ls="none", marker=r"$\downarrow$", ms=1.15 * MS + 3),
         "Franciolini, Gouttenoire, Jinno 2025"),
    ]
    leg = ax.legend([h for h, _ in entries], [lab for _, lab in entries],
                    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
                    loc="upper center", bbox_to_anchor=(0.5, -0.175), ncol=2, fontsize=TXT,
                    frameon=False, handlelength=2.8, handletextpad=0.6, labelspacing=0.25,
                    columnspacing=2.5, borderpad=0.2)
    leg.set_zorder(8)

    # The FGJ bound lies below the panel: an arrow at the bottom edge points down to it.
    ax.annotate("", xy=(10 ** FGJ_LOG10_T, Y_LO + 0.02),
                xytext=(10 ** FGJ_LOG10_T, Y_LO + 0.42),
                arrowprops=dict(arrowstyle="-|>", color=COLOR_FGJ, lw=0.9, mutation_scale=8,
                                shrinkA=0, shrinkB=0), zorder=6)

    save_figure(fig, "bound_treh.pdf", args.out)


if __name__ == "__main__":
    main()
