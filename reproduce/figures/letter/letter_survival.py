"""How often a Hubble patch reaches its collapse threshold (Fig. fig:survival of the letter).

Survival P(>x) of the collapse ratio x = delta/delta_c at beta/H_* = 3..6, normalised to
the histories attempted, scenario A left and scenario B right. Solid: each history on its
own collapse scale and its own threshold (the precise sample), over its 68% binomial band.
Dotted: the compressed exponential of Eq. (eq:compressed), fitted jointly over the rates.
The y axis stops at 1e-8, so that the measured curves fill the panels.

Faint solid lines, right panel only: scenario B with the wall terms switched off
(PTL_NOWALL=1, pipeline/reduce_nowall.py), the same histories, no band and no fit. They are
drawn when data/reduced/precise_nowall_B.json exists. Scenario A has none: without the
walls nothing moves energy across the ball, and its delta^(C) is zero in every history.

--markers restores the earlier version (until 2026-12-06): open markers on x = 1 at the
P(>1) where f_PBH = 1, Eq. (eq:fPBH), for four reheating temperatures, with the y axis
down to 1e-12. They convert P(>1) to beta_PBH with one fixed factor per scenario
(BETA_OVER_P1), which the letter does not give, and Fig. fig:bound shows the same result
with the full Eq. (eq:beta), so they were removed. The markers take [H(t_L)/H_*]^{1/2}
from xi_tail.json, averaged over the rates drawn.

Inputs: data/reduced/{precise,tail_fits}_{A,B}.json, data/reduced/precise_nowall_B.json
(if present), data/reduced/xi_tail.json (--markers)
Run: python figures/letter/letter_survival.py [--out DIR] [--markers]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

from deltapt.colors import LETTER_BLUE, LETTER_GREEN, LETTER_LIGHT_RED, LETTER_OLIVE, LETTER_RED
from deltapt.files import DATA, load_json, save_figure
from deltapt.style import apply_letter_style
from deltapt.survival import (band_ranks, binomial_band, empirical_survival, load_precise,
                              precise_ratio, tail_survival)

RATES = (3, 4, 5, 6)
COLORS = {3: LETTER_RED, 4: LETTER_OLIVE, 5: LETTER_GREEN, 6: LETTER_BLUE}
XMAX = 1.3
NOWALL_ALPHA = 0.35   # opacity of the walls-off curves
# beta_PBH/P(>1): K = 3 times the mean over beta/H_* = 3..8 of the precise
# choptuik_factor in tail_fits_<S>.json, rounded.
BETA_OVER_P1 = {"A": 0.71, "B": 0.55}
# reheating temperatures of the markers, in GeV
T_MARKERS = ((1e-3, "o", r"$10^{-3}$"), (1e-1, "s", r"$10^{-1}$"), (10.0, "^", r"$10$"),
             (1e3, "D", r"$10^{3}$"))


def f_pbh_norm(scenario):
    """f_PBH / (beta_PBH T_reh/GeV) of Eq. (eq:fPBH): 2e8/(Omega_DM h^2), Omega_DM h^2 =
    0.12, times [H(t_L)/H_*]^{1/2} averaged over the top 1% in x and over the rates."""
    xi = load_json("reduced", "xi_tail.json")[scenario]
    return 2.0e8 / 0.12 * float(np.mean([xi[str(b)]["top1"] for b in RATES]))


def load(scenario):
    precise = load_precise(scenario)
    fits = load_json("reduced", f"tail_fits_{scenario}.json")
    return {b: (*precise_ratio(precise[str(b)]),
                fits["precise"][str(b)]["fit_params"]["compressed"]) for b in RATES}


def load_nowall():
    """Walls-off ratios of scenario B per rate, or None if the reduction is absent."""
    if not (DATA / "reduced" / "precise_nowall_B.json").exists():
        return None
    nowall = load_json("reduced", "precise_nowall_B.json")
    return {b: precise_ratio(nowall[str(b)]) for b in RATES if str(b) in nowall}


def draw(ax, data, tag, beta_over_p1=None, norm=None, nowall=None):
    """beta_over_p1 and norm given: also draw the f_PBH = 1 markers (--markers).
    nowall given: also draw the walls-off curves, faint."""
    markers = beta_over_p1 is not None
    ax.axvspan(1.0, XMAX, color=LETTER_LIGHT_RED, lw=0, zorder=0)
    for T, marker, _ in (T_MARKERS if markers else ()):
        ax.plot([1.0], [1.0 / (norm * beta_over_p1 * T)], marker=marker, ms=8, color="0.1",
                mfc="white", mew=1.6, ls="none", zorder=8, clip_on=False)
    ax.axvline(1.0, color="k", lw=1.4, zorder=1)
    for beta in RATES:
        x, n, compressed = data[beta]
        color = COLORS[beta]
        lo, hi = binomial_band(x.size, n)
        sel = band_ranks(x.size)
        ax.fill_between(x[sel], lo[sel], hi[sel], step="post", color=color, alpha=0.22, lw=0,
                        zorder=2)
        ax.step(x, empirical_survival(x, n), where="post", color=color, lw=2.6, zorder=4)
        xx = np.linspace(0.0, XMAX, 300)
        ax.plot(xx, tail_survival("compressed", compressed, xx), color=color, lw=1.8,
                ls=(0, (1, 1.6)), zorder=3.5)
        if nowall and beta in nowall:
            xn, nn = nowall[beta]
            ax.step(xn, empirical_survival(xn, nn), where="post", color=color, lw=2.6,
                    alpha=NOWALL_ALPHA, zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(0.0, XMAX)
    if markers:
        ax.set_ylim(1e-12, 2.0)
        ax.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1])
    else:
        ax.set_ylim(1e-8, 2.0)
        ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
    # no label at x = 0, where it would sit on the lowest label of the y axis
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9, 1.1], minor=True)
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=40))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Collapse ratio $x=\delta/\delta_c$")
    ax.text(0.035, 0.045, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=15,
            zorder=9, bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="0.15", lw=1.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    parser.add_argument("--markers", action="store_true",
                        help="the earlier version, with the f_PBH = 1 markers on x = 1")
    args = parser.parse_args()

    apply_letter_style()
    nowall = None if args.markers else load_nowall()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 4.15), sharey=True)
    if args.markers:
        draw(a1, load("A"), "scenario A", BETA_OVER_P1["A"], f_pbh_norm("A"))
        draw(a2, load("B"), "scenario B", BETA_OVER_P1["B"], f_pbh_norm("B"))
    else:
        draw(a1, load("A"), "scenario A")
        draw(a2, load("B"), "scenario B", nowall=nowall)
    a1.set_ylabel(r"Probability $P(>x)$")

    # with the walls-off curves, the measured ones are named by the wall terms and the two
    # come first, next to each other
    a1.legend(handles=[Line2D([], [], color="0.2", lw=2.6,
                              label="with wall terms" if nowall else "measured")] +
                      ([Line2D([], [], color="0.2", lw=2.6, alpha=NOWALL_ALPHA,
                               label="without wall terms")] if nowall else []) +
                      [Line2D([], [], color="0.2", lw=1.8, ls=(0, (1, 1.6)),
                              label="compressed exponential, joint fit over rates")],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=12.5)
    a2.legend(handles=[Line2D([], [], color=COLORS[b], lw=2.6, label=r"$\beta/H_\star=%d$" % b)
                       for b in RATES] +
                      [Line2D([], [], marker=marker, ms=8, color="0.1", mfc="white", mew=1.6,
                              ls="none",
                              label=r"$f_{\rm PBH}=1$, $T_{\rm reh}=$" + label + r"$\,$GeV")
                       for _, marker, label in (T_MARKERS if args.markers else ())],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=12.5, ncol=2,
              columnspacing=1.2)
    fig.subplots_adjust(wspace=0.05)
    save_figure(fig, "letter_survival.pdf", args.out)


if __name__ == "__main__":
    main()
