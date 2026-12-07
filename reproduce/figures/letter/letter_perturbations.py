"""The density contrast of one ball and its two wall sources (Fig. fig:perturbations of the letter).

On the ball of the long paper's fig:bkg_and_pert (beta/H_* = 5 catalogue): <delta^(C)>_L
and the two terms that source it per e-fold in the continuity equation of the letter,

    d<delta^(C)>_L/dN = 3 w <delta^(C)>_L + (1 + w)(2 <nabla^2 Pi>_L - <nabla^2 v>_L)/calH^2,

namely the flux term -(1 + w) <nabla^2 v>_L/calH^2 (positive when energy flows into the
ball) and the stress term 2 (1 + w) <nabla^2 Pi>_L/calH^2, signed, on a linear axis.
Colour is the quantity, in the colours of the letter's Fig. fig:ball (flux across the
boundary green, walls red), and line style the scenario (A solid, B dashed).

The flux of a thin wall through the sharp surface of the ball jumps when the wall touches
it, because the wall area inside the ball then changes linearly in time (the solver's
dArea is dA_in/dR / V_L, finite at contact, of size proportional to the wall radius at
contact over its distance d to the centre). The walls j = 1, 2 and 3 enter from outside
with large radii and give the early upward jumps. j = 4 nucleates just outside (d - L
~ 0.01 L), so it is still small when it enters and its jump is invisible. In scenario A
the collided walls free-stream as fragments, and the shell of j = 5, which nucleates
near the centre (d ~ 0.22 L), touches the surface from inside at t H_* ~ 1.9: energy
starts to leave and the flux drops (arrow). The smaller steps around it are other inner
walls doing the same. In scenario B the walls turn into plasma when they collide, so
there is no such step. The thin vertical lines mark the arrival in D_L of the walls
j = 1, 2, 3, 4, 5, 10 and 100, counted in order of arrival as in the long paper (j = 5
and 100 nucleate inside, so they arrive when they nucleate). The dotted line is the
horizon crossing t_L.

Inputs: data/catalogue/{bkg_A,catalogue_A}_g1692999.dat, data/catalogue/dense/profile_{A,B}_g1692999.dat.
Run: python figures/letter/letter_perturbations.py [--out DIR]
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator

from deltapt.background import RefBackground
from deltapt.catalogue import CSTAR, L_BALL, arrival_eta, load_catalogue, t_reentry
from deltapt.colors import LETTER_GREEN, LETTER_RED
from deltapt.files import save_figure
from deltapt.kinetic import ball_perturbations, load_profile
from deltapt.style import LETTER_FIGSIZE, apply_letter_style

TLO, THI = -0.5, 4.0                 # window in t H_*, as in fig:bkg_and_pert
JMARK = (1, 2, 3, 4, 5, 10, 100)     # ranks j, in order of arrival at D_L, of the lines drawn
J_EXIT = 5                           # the wall whose fragments leave the ball, arrowed in A
C_J = "0.45"                         # thin lines of the wall arrivals
C_TL = "0.25"
C_INK = "0.2"                        # neutral ink of the scenario legend

# quantity -> (sign, colour, width, label). The flux enters with a minus sign.
QUANTITIES = (("dC", +1, "0.1", 2.7, r"$\langle\delta^{(C)}\rangle_L$"),
              ("lapv", -1, LETTER_GREEN, 2.3,
               r"$-(1+w)\langle\nabla^2 v\rangle_L/\mathcal{H}^2$"),
              ("lapPi", +1, LETTER_RED, 2.3,
               r"$2(1+w)\langle\nabla^2\Pi\rangle_L/\mathcal{H}^2$"))
# scenario -> (line style, extra width, zorder). B dashed and wider underneath, A solid on
# top, so that the early stretch where the two coincide still shows both.
DASH_B = (0, (3.2, 1.6))
SCEN = (("B", DASH_B, 0.8, 4), ("A", "-", 0.0, 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    bg = RefBackground(tag="A", cstar=CSTAR)
    prof = {s: load_profile(s, CSTAR, folder="catalogue/dense") for s in "AB"}
    iL = int(np.argmin(np.abs(np.log(prof["B"]["Lg"] / L_BALL))))  # nearest grid radius
    L = float(prof["B"]["Lg"][iL])
    P = {}
    for s in "AB":
        t, P[s] = ball_perturbations(prof[s], iL, bg)
    tL = t_reentry(bg, L)
    m = (t >= TLO) & (t <= THI)

    eta_nuc, d = load_catalogue()
    eta_arr = arrival_eta(eta_nuc, d, L)
    order = np.argsort(eta_arr, kind="stable")
    t_arr = bg.t_of_eta(eta_arr[order[[j - 1 for j in JMARK]]])
    # first contact of the shell of J_EXIT with the surface from inside, R = L - d
    k = order[J_EXIT - 1]
    t_exit = float(bg.t_of_eta(eta_nuc[k] + L - d[k]))

    apply_letter_style()
    fig, ax = plt.subplots(figsize=LETTER_FIGSIZE)
    ax.axhline(0.0, color="0.6", lw=0.8, zorder=1)
    for s, ls, extra, z in SCEN:
        for key, sign, c, lw, _ in QUANTITIES:
            ax.plot(t[m], sign * P[s][key][m], ls=ls, color=c, lw=lw + extra, zorder=z,
                    solid_capstyle="round")
    for tn in t_arr:
        ax.axvline(tn, color=C_J, lw=0.9, zorder=0)
    ax.axvline(tL, color=C_TL, lw=1.3, ls=":", zorder=0)

    # the step of the A flux when the fragments of J_EXIT start to leave the ball
    flux_A = -P["A"]["lapv"]
    y_exit = float(np.interp(t_exit - 0.03, t, flux_A))
    ax.annotate(r"$j=%d$" % J_EXIT, xy=(t_exit - 0.02, y_exit + 0.01),
                xytext=(t_exit + 0.32, y_exit + 0.085), ha="left", va="center",
                fontsize=12, color=C_TL,
                arrowprops=dict(arrowstyle="-|>", color=C_TL, lw=1.0, shrinkA=1, shrinkB=0,
                                mutation_scale=9), zorder=9)

    ax.set_xlim(TLO, THI)
    ax.set_xlabel(r"$t\,H_\star$")
    ax.set_ylabel(r"$X$")
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    # the vertical lines are named on the top edge by their rank alone, alternating between
    # two rows in time order (several walls arrive close together), with one j = in front
    # of the first row
    tops = [(tn, r"$%d$" % j, C_J) for j, tn in zip(JMARK, t_arr)]
    for i, (tn, lab, col) in enumerate(sorted(tops) + [(tL, r"$t_L$", C_TL)]):
        y = 1.015 if i % 2 == 0 or lab == r"$t_L$" else 1.095
        ax.plot([tn, tn], [1.0, y - 0.01], color=col, lw=0.8,
                transform=ax.get_xaxis_transform(), clip_on=False, zorder=8)
        ax.text(tn, y, lab, ha="center", va="bottom", fontsize=10.5, color=C_TL,
                transform=ax.get_xaxis_transform(), clip_on=False, zorder=9)
    ax.text(t_arr[0] - 0.07, 1.015, r"$j=$", ha="right", va="bottom", fontsize=10.5,
            color=C_TL, transform=ax.get_xaxis_transform(), clip_on=False, zorder=9)

    # colour names the quantity, line style the scenario, in one legend above the names
    handles = [Line2D([], [], color=c, lw=lw, label=lab) for _, _, c, lw, lab in QUANTITIES]
    handles += [Line2D([], [], color=C_INK, lw=2.3, label="scenario A"),
                Line2D([], [], color=C_INK, lw=2.3 + 0.8, ls=DASH_B, label="scenario B")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.19), ncol=2,
              fontsize=12.5, columnspacing=1.2, handlelength=2.4)
    save_figure(fig, "letter_perturbations.pdf", args.out)


if __name__ == "__main__":
    main()
