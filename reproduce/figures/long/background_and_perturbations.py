"""Background and linear perturbations of one nucleation history (Fig. fig:bkg_and_pert of the long paper).

Panel (a) is the background of the beta/H_* = 5 catalogue run: rho_V/rho, rho_R/rho,
Fbar, the equation of state w and the adiabatic sound speed c_s^2 = dp/drho. It comes
from RefBackground, which re-runs the solver's background integrator on its own time
step. Panel (b) is |X| for delta^(C), R, Phi and Pi on one ball of that history, for
scenario B, Eq. (eq:sysB), solid, and scenario A, Eq. (eq:sysA), dashed. Both closures
are run on the same catalogue, so every difference between a solid and a dashed curve
is the closure. The vertical lines are the nucleations of the bubbles j = 5, 18 and 100,
counted in order of arrival at D_L as in sigmagamma_avg, which all nucleate inside D_L,
and t_max and t_L.

Panel (b) is drawn from the dense profile tables, which keep every solver step.

Inputs: data/catalogue/{bkg_A,catalogue_A}_g1692999.dat, data/catalogue/dense/profile_{A,B}_g1692999.dat.
Run: python figures/long/background_and_perturbations.py [--out DIR]
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter

from deltapt.background import RefBackground
from deltapt.catalogue import (CSTAR, L_BALL, WALLS_INSIDE, arrival_eta, load_catalogue,
                               t_max, t_reentry)
from deltapt.conformal import add_conformal_axis
from deltapt.files import save_figure
from deltapt.kinetic import load_profile
from deltapt.style import apply_paper_style

JMARK = WALLS_INSIDE            # ranks j, in order of arrival, of the nucleations marked
TLO, THI = -0.5, 4.0            # window in t H_*

# background curves on the rate ramp of the paper, perturbations in the Okabe-Ito set
C_RV, C_RR, C_F = "#14285F", "#E8912F", "#6FA95C"
C_W, C_CS = "#1C5A79", "#C8371F"
C_DC, C_R, C_PHI, C_PI = "#0072B2", "#D55E00", "#009E73", "#7B3294"
C_NUC = "#8E1F48"
C_CLOS = "0.25"                 # neutral ink of the closure legend
LS_A = (0, (4.0, 2.0))          # scenario A, dashed
LW = 1.8
TAG_Y = 0.935                   # panel tags, axes fraction, top-aligned


def perturbations(prof, iL, calH, rho, p):
    """delta^(C), R, Phi and Pi on the ball iL of a profile table.

    R = Psi - calH q/(rho + p), Eq. (eq:R_def). The solver's Pi column is
    (rho + p) <Pi>_L / calH^2, the combination that enters Phi = Psi - 8 pi a^2 Pi_column,
    Eq. (eq:sysA), so <Pi>_L is that column times calH^2/(rho + p).
    """
    return {"dC": prof["deltaC"][iL],
            "R": prof["psi"][iL] - calH * prof["q"][iL] / (rho + p),
            "phi": prof["phi"][iL],
            "Pi": prof["Pi"][iL] * calH ** 2 / (rho + p)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    bg = RefBackground(tag="A", cstar=CSTAR)
    profA = load_profile("A", CSTAR, folder="catalogue/dense")
    profB = load_profile("B", CSTAR, folder="catalogue/dense")
    iL = int(np.argmin(np.abs(np.log(profB["Lg"] / L_BALL))))     # nearest grid radius
    L = float(profB["Lg"][iL])

    # background on the solver's own step, with the split rho_V = rhoV0 Fbar, rho_R of
    # its integrator
    td, Fbar, rhoR = bg.t, bg.F, bg.rhoR
    rhoV = bg.rhoV0 * Fbar
    rho = rhoV + rhoR
    p = rhoR / 3.0 - rhoV
    w = p / rho
    cs2 = np.gradient(p, td) / np.gradient(rho, td)      # adiabatic, along the background

    tmax, tL = t_max(bg), t_reentry(bg, L)

    # bubbles ranked by arrival at D_L. The marked ones nucleate inside, so they arrive
    # when they nucleate. Times are mapped to t with the solver's eta.
    eta_nuc, d = load_catalogue()
    order = np.argsort(arrival_eta(eta_nuc, d, L))
    marked = order[[j - 1 for j in JMARK]]
    assert (d[marked] < L).all(), "a marked bubble nucleates outside D_L"
    t_nuc = bg.t_of_eta(eta_nuc[marked])

    # perturbations, with the background interpolated onto the profile times
    tb = profA["t1"]
    calHb = np.interp(tb, td, bg.calH)
    rhoRb = np.interp(tb, td, rhoR)
    rhoVb = np.interp(tb, td, rhoV)
    rhob, pb = rhoRb + rhoVb, rhoRb / 3.0 - rhoVb
    PA = perturbations(profA, iL, calHb, rhob, pb)
    PB = perturbations(profB, iL, calHb, rhob, pb)

    apply_paper_style()
    plt.rcParams["legend.fontsize"] = 11.2
    # the gap between the panels carries the names of the vertical lines
    fig, (axA, axB) = plt.subplots(2, 1, figsize=(7.4, 7.2), sharex=True,
                                   gridspec_kw=dict(hspace=0.19))
    md = (td >= TLO) & (td <= THI)
    mb = (tb >= TLO) & (tb <= THI)

    def marks(ax):
        for tn in t_nuc:
            ax.axvline(tn, color=C_NUC, lw=0.9, ls="-", alpha=0.45, zorder=1)
        ax.axvline(tmax, color="0.35", lw=1.1, ls=":", zorder=1)
        ax.axvline(tL, color="0.35", lw=1.1, ls="--", zorder=1)

    # (a) background
    for y, c, lw, ls, z in ((rhoV / rho, C_RV, 2.0, "-", 4),
                            (rhoR / rho, C_RR, 2.0, "-", 4),
                            (Fbar, C_F, 1.5, (0, (5, 2)), 3),
                            (w, C_W, 2.0, "-", 5),
                            (cs2, C_CS, 2.0, "-", 5)):
        axA.plot(td[md], y[md], color=c, lw=lw, ls=ls, zorder=z)
    for level in (1.0 / 3.0, -1.0):
        axA.axhline(level, color="0.55", lw=0.7, ls=":", zorder=0)
    axA.axhline(0.0, color="0.55", lw=0.7, zorder=0)
    axA.set_ylim(-3.25, 1.20)
    axA.set_ylabel("background")
    axA.yaxis.set_minor_locator(AutoMinorLocator(4))
    marks(axA)
    axA.text(0.012, TAG_Y, "(a)", transform=axA.transAxes, fontsize=12.0,
             va="top", ha="left", color="0.25", zorder=9)
    handles = [Line2D([], [], color=C_RV, lw=2.0, label=r"$\rho_V/\rho$"),
               Line2D([], [], color=C_RR, lw=2.0, label=r"$\rho_R/\rho$"),
               Line2D([], [], color=C_F, lw=1.5, ls=(0, (5, 2)), label=r"$\bar F$"),
               Line2D([], [], color=C_W, lw=2.0, label=r"$w$"),
               Line2D([], [], color=C_CS, lw=2.0, label=r"$c_s^2$")]
    legend = axA.legend(handles=handles, loc="lower right", ncol=1, framealpha=0.93,
                        edgecolor="0.75", fancybox=False, handlelength=1.7,
                        labelspacing=0.28, borderpad=0.42)
    legend.get_frame().set_linewidth(0.7)

    # (b) perturbations, B solid underneath, A dashed on top
    quantities = (("dC", C_DC, r"$\delta^{(C)}$"), ("R", C_R, r"$\mathcal{R}$"),
                  ("phi", C_PHI, r"$\Phi$"), ("Pi", C_PI, r"$\Pi$"))
    for key, c, _ in quantities:
        axB.plot(tb[mb], np.abs(PB[key][mb]), ls="-", color=c, lw=LW, zorder=4,
                 solid_capstyle="round")
        axB.plot(tb[mb], np.abs(PA[key][mb]), ls=LS_A, color=c, lw=LW, zorder=5,
                 dash_capstyle="butt")
    axB.set_yscale("log")
    # R peaks above unity while the vacuum still dominates (rho + p is small there)
    axB.set_ylim(1e-7, 2e1)
    axB.set_xlim(TLO, THI)
    axB.set_xlabel(r"$t\,H_\star$")
    axB.set_ylabel(r"$|X|$ on $\mathcal{D}_L$")
    axB.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
    axB.yaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * .1),
                                           numticks=200))
    axB.yaxis.set_minor_formatter(NullFormatter())
    axB.xaxis.set_minor_locator(AutoMinorLocator(5))
    marks(axB)
    axB.text(0.012, TAG_Y, "(b)", transform=axB.transAxes, fontsize=12.0,
             va="top", ha="left", color="0.25", zorder=9)

    # colour names the quantity, line style names the closure. The quantity legend sits
    # right of t_L, the closure legend between t_max and t_L, where nothing is drawn low.
    hQ = [Line2D([], [], color=c, lw=LW, label=lab) for _, c, lab in quantities]
    hC = [Line2D([], [], color=C_CLOS, lw=LW, ls=LS_A, label="A"),
          Line2D([], [], color=C_CLOS, lw=LW, ls="-", label="B")]
    xfrac = lambda x: (x - TLO) / (THI - TLO)
    legQ = axB.legend(handles=hQ, loc="lower right", ncol=2, framealpha=0.93,
                      edgecolor="0.75", fancybox=False, handlelength=1.7,
                      columnspacing=1.0, labelspacing=0.28, borderpad=0.42,
                      bbox_to_anchor=(1.0, 0.0), borderaxespad=0.5)
    legQ.get_frame().set_linewidth(0.7)
    axB.add_artist(legQ)
    legC = axB.legend(handles=hC, loc="lower center", ncol=1, framealpha=0.93,
                      edgecolor="0.75", fancybox=False, handlelength=2.2,
                      labelspacing=0.28, borderpad=0.42,
                      bbox_to_anchor=(0.5 * (xfrac(tmax) + xfrac(tL)), 0.0),
                      borderaxespad=0.5)
    legC.get_frame().set_linewidth(0.7)

    # Every vertical line is named on the top edge of (b), in the gap between the panels,
    # in the colour it is drawn in. The names alternate between two rows in time order,
    # which keeps the close pair j = 100 and t_max apart.
    tops = [(tn, r"$j=%d$" % j, C_NUC) for j, tn in zip(JMARK, t_nuc)]
    tops += [(tmax, r"$t_{\max}$", "0.35"), (tL, r"$t_L$", "0.35")]
    tops = [x for x in sorted(tops) if TLO <= x[0] <= THI]
    for i, (tn, lab, col) in enumerate(tops):
        y = 1.020 if i % 2 == 0 else 1.098
        axB.plot([tn, tn], [1.0, y - 0.012], color=col, lw=0.8, alpha=0.7,
                 transform=axB.get_xaxis_transform(), clip_on=False, zorder=8)
        axB.text(tn, y, lab, ha="center", va="bottom", fontsize=9.0, color=col,
                 transform=axB.get_xaxis_transform(), clip_on=False, zorder=9)

    fig.subplots_adjust(left=0.105, right=0.975, top=0.900, bottom=0.075)

    # Conformal time on the top axis of (a). The window spans eta H_* from -0.65 to 1.36.
    # Majors every 0.25 from -0.25, minors half way between. -0.5 gets no label, because
    # deta/dt = 1/a is largest early on and -0.5 sits too close to -0.25 in t.
    eta_major = (-0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
    eta_minor = [x for x in np.arange(-0.625, 1.3501, 0.125)
                 if not any(abs(x - mj) < 1e-9 for mj in eta_major)]
    add_conformal_axis(axA, bg.t, bg.a, major=eta_major, minor=eta_minor)

    save_figure(fig, "background_and_perturbations.pdf", args.out)


if __name__ == "__main__":
    main()
