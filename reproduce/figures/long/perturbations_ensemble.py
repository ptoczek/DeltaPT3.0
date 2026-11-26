"""Six perturbations over ten nucleation histories, scenarios A and B (Fig. fig:scenarioAB_ensemble of the long paper).

|delta^(C)|, |delta^(N)|, |R|, |Phi|, |Pi| and |<q>_L| against t H_* at beta/H_* = 8 on
the scale k = 0.9 k_max, so L calH_max = 1/0.9 = 1.11. Each history feeds the same
bubble catalogue to scenario A, Eq. (eq:sysA), and scenario B, Eq. (eq:sysB). The ten
histories are drawn faint, and history 0 opaque. The spread between histories at fixed
closure can then be read against the gap between the closures.

Inputs: data/validation/run{A,B}/ (results_combined_rand_*, bkg_*, klist_*).
Run: python figures/long/perturbations_ensemble.py [--out DIR]
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

from deltapt.conformal import add_conformal_axis
from deltapt.files import data_path, save_figure
from deltapt.style import apply_paper_style

RUN = "beta_8.000_gammaperbeta_0.000"

# column of each quantity in results_combined_rand_*.dat, whose columns are
# t F deltaC deltaN Phi Psi q Boundary R Pi LaplPi
COLUMN = dict(dC=2, dN=3, R=8, Phi=4, Pi=9, q=6)

# (axis symbol, key, panel tag) in the 3 x 2 reading order
QUANTITIES = [
    (r"\delta^{(C)}", "dC", "a"),
    (r"\delta^{(N)}", "dN", "b"),
    (r"\mathcal{R}", "R", "c"),
    (r"\Phi", "Phi", "d"),
    (r"\Pi", "Pi", "e"),
    (r"\langle q\rangle_L", "q", "f"),
]

HISTORIES = range(10)
HIGHLIGHT = 0           # the history drawn opaque
NROW, NCOL = 3, 2
MAX_DECADES = 7         # a log axis never spans more than this below its maximum

# Okabe-Ito, colour-blind safe
C_A, C_B = "#0072B2", "#D55E00"
C_TMAX, C_TL = "#7B3294", "#4D4D4D"

# (run folder, colour, line width of the opaque history, zorder)
CLOSURES = [("runA", C_A, 1.7, 3), ("runB", C_B, 1.7, 6)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    # background columns t, a, H, tau, rho_V, rho_R (the same file in both runs)
    bkg = np.loadtxt(data_path("validation", "runA", f"bkg_{RUN}.dat"))
    # k ladder, columns k, t_L, ... Row 12 is k = 0.9 k_max, and t_L its horizon re-entry
    # L calH(t_L) = 1, Eq. (eq:tL_general).
    klist = np.loadtxt(data_path("validation", "runA", f"klist_{RUN}.dat"))
    tL = klist[12, 1]
    tmax = bkg[np.argmax(bkg[:, 1] * bkg[:, 2]), 0]       # largest calH = aH, Eq. (eq:tmax_def)

    # The solver's Pi column is (rho+p) <Pi>_L / calH^2, the combination that enters
    # Phi = Psi - 8 pi a^2 Pi_column, Eq. (eq:sysA). The paper's <Pi>_L is that column
    # times calH^2/(rho+p), with rho + p = (4/3) rho_R since the vacuum has rho + p = 0.
    pi_factor = (bkg[:, 1] * bkg[:, 2]) ** 2 / (4.0 / 3.0 * bkg[:, 5])

    def column(history, key):
        v = history[:, COLUMN[key]]
        if key == "Pi":
            v = v * np.interp(history[:, 0], bkg[:, 0], pi_factor)
        return v

    data = {run: {js: np.loadtxt(data_path("validation", run,
                                           f"results_combined_rand_{RUN}_{js}.dat"))
                  for js in HISTORIES}
            for run, *_ in CLOSURES}

    apply_paper_style()
    fig, axes = plt.subplots(NROW, NCOL, figsize=(8.6, 9.0), sharex=True)

    for i, (sym, key, tag) in enumerate(QUANTITIES):
        ax = axes[i // NCOL, i % NCOL]

        values = np.concatenate([np.abs(column(h, key))
                                 for run, *_ in CLOSURES for h in data[run].values()])
        values = values[np.isfinite(values) & (values > 0)]
        ymax = 10 ** np.ceil(np.log10(values.max()))
        # sign changes of |x| dive to zero, so the floor is taken at the 3rd percentile and
        # the range clamped to MAX_DECADES
        ymin = 10 ** np.floor(np.log10(np.percentile(values, 3)))
        ymin = max(ymin, ymax * 10.0 ** (-MAX_DECADES))

        for run, color, lw, z in CLOSURES:
            for js, h in sorted(data[run].items()):
                hl = (js == HIGHLIGHT)
                ax.plot(h[:, 0], np.abs(column(h, key)), color=color,
                        lw=lw if hl else 0.85, zorder=z + (2 if hl else 0), ls="-",
                        alpha=1.0 if hl else 0.38, solid_capstyle="round")

        ax.axvline(tmax, color=C_TMAX, ls=":", lw=1.1, zorder=1)
        ax.axvline(tL, color=C_TL, ls="--", lw=1.1, zorder=1)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.1, 105)
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel(rf"$|{sym}|$", labelpad=2)
        if i // NCOL == NROW - 1:
            ax.set_xlabel(r"$t\,H_\star$")

        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1,
                                              numticks=100))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1,
                                              numticks=100))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major", lw=0.4, alpha=0.22, color="0.4")

        ax.text(0.035, 0.955, f"({tag})", transform=ax.transAxes,
                fontsize=10.5, va="top", ha="left", color="0.25")

    handles = [
        Line2D([], [], color=C_A, lw=1.7, label="scenario A"),
        Line2D([], [], color=C_B, lw=1.7, label="scenario B"),
        Line2D([], [], color="0.45", lw=0.85, alpha=0.5, label="one of 10 histories"),
        Line2D([], [], color=C_TMAX, lw=1.1, ls=":", label=r"$t_{\max}$"),
        Line2D([], [], color=C_TL, lw=1.1, ls="--", label=r"$t_L$"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.9955),
               handlelength=1.9, columnspacing=1.4, borderaxespad=0.0)

    # conformal time on the top axis of the top row, from this run's own background
    for c in range(NCOL):
        add_conformal_axis(axes[0, c], bkg[:, 0], bkg[:, 1], major=(0.2, 0.5, 1, 2, 5),
                           minor=(0.1, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 3, 4, 6, 7))

    fig.tight_layout(rect=(0, 0, 1, 0.963))
    fig.subplots_adjust(hspace=0.10, wspace=0.26)

    save_figure(fig, "perturbations_ensemble.pdf", args.out)


if __name__ == "__main__":
    main()
