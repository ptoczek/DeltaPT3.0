"""Scenario A bound on T_reh at rates above the joint fit, from the fast arm alone.

At these rates only the fast arm is run, 1e4 histories per rate with the settings of the
production fast arm. Each rate is fitted on its own with the four tail forms of
Eq. (eq:tail_forms), in the first survival window of WINDOWS that holds MIN_PTS histories,
and the abundance follows from Eq. (eq:beta_fast) with the fluid compaction maximum of
Eq. (eq:compaction_nl), f = 2/3.

Three inputs come from the precise arm, which is not run at these rates. They are
continued linearly in the rate from the computed rates 3 to 8 (see trends):
    dbar_c   tail-averaged threshold of the fast estimate, fitted over 5 to 8,
    xi       <[H(t_L)/H_*]^{1/2}> over the top 1% of the tail, fitted over 5 to 8,
    gain     log10(beta_precise/beta_fast) of the joint fits, fitted over 6 to 8.
The precise estimate is the fast one shifted by the gain. The output also holds the fast
abundance with dbar_c moved by +-0.01, and the precise one with the gain held at its mean
over 6 to 8, as measures of how much these continuations matter.

Inputs: data/fast_highrate/A/b<rate>/c*/*_dC.bin, data/reduced/tail_fits_A.json,
data/reduced/xi_tail.json.
Output: data/reduced/highrate_A.json.
Run: python pipeline/highrate.py [--rates 10,12] [--out DIR]
"""
import argparse
import json

import numpy as np

from deltapt.bounds import FORM, HIGH_RATES, NORM0, TAIL_FORMS
from deltapt.collapse import (GAMMA_CC, K_CC, beta_from_logsurv, logsurv_exponential,
                              logsurv_from_surv, logsurv_gaussian, logsurv_stretched)
from deltapt.files import DATA, data_path, load_json, output_dir
from deltapt.tails import fit as deltafit2, surv as deltafit2_surv

# Survival windows tried in turn, as in the per-rate fits of tail_fits_A.json. The lower
# edge is floored at 1/N, and the first window with MIN_PTS histories is used.
WINDOWS = ((1e-6, 1e-3), (1e-5, 1e-2), (1e-4, 1e-1), (1e-3, 3e-1))
MIN_PTS = 40
F_MAX = 2.0 / 3.0                  # largest compaction f (radiation), Eq. (eq:compaction_nl)
COMPUTED_RATES = np.arange(3, 9)   # rates with both arms, from which the trends are continued
DC_SHIFT = 0.01                    # shift of dbar_c for the sensitivity entries


def trends(rate, tails, xi):
    """dbar_c, xi and the precise/fast gain at `rate`, continued linearly from the computed
    rates. The gain is that of the compressed exponential fitted jointly over the rates.
    gain_flat is the gain held at its mean over 6 to 8."""
    rr = COMPUTED_RATES
    dc = np.array([tails["dc_fast_table"][str(r)] for r in rr])
    xi_r = np.array([xi["A"][str(r)]["top1"] for r in rr])
    gain = np.array([np.log10(tails["precise"][str(r)]["beta_weighted"][FORM]
                              / tails["fast"][str(r)]["beta_weighted"][FORM]) for r in rr])

    def linear(v, sel):
        return float(np.polyval(np.polyfit(rr[sel], v[sel], 1), rate))

    return dict(dbar_c=linear(dc, slice(2, 6)), xi=linear(xi_r, slice(2, 6)),
                gain_lin=linear(gain, slice(3, 6)), gain_flat=float(gain[3:].mean()))


def window(x_sorted, n_ref):
    """The first window of WINDOWS, lower edge floored at 1/n_ref, with MIN_PTS points."""
    S = np.arange(1, x_sorted.size + 1) / float(n_ref)
    for w in WINDOWS:
        w = (max(w[0], 1.0 / n_ref), w[1])
        if w[0] < w[1] and int(((S >= w[0]) & (S < w[1])).sum()) >= MIN_PTS:
            return w
    return None


def fit_forms(x, n_ref):
    """log S of the four tail forms fitted to the sample x in one window. The exponential
    and the Gaussian are straight lines in x and x^2. The compressed exponential has its
    prefactor fixed to the measured P(>0). DeltaFit2 is fitted to the whole survival."""
    x = np.sort(np.asarray(x, float))[::-1]
    win = window(x, n_ref)
    S = np.arange(1, x.size + 1) / float(n_ref)
    m = (S >= win[0]) & (S < win[1])
    xf, L = x[m], np.log(S[m])
    p1 = np.polyfit(xf, L, 1)
    p2 = np.polyfit(xf ** 2, L, 1)
    lnA = float(np.log(max((x > 0).sum(), 1) / float(n_ref)))
    ok = L - lnA < 0
    p3 = np.polyfit(np.log(xf[ok]), np.log(-(L[ok] - lnA)), 1)
    c, x0 = p3[0], np.exp(-p3[1] / p3[0])
    d2 = deltafit2(x, n_ref=n_ref, kmin=1)
    ls = dict(exponential=logsurv_exponential(p1), gaussian=logsurv_gaussian(p2),
              stretched=logsurv_stretched(c, x0, lnA))
    if d2:
        ls["deltafit2"] = logsurv_from_surv(lambda xx, p=d2["p"]: deltafit2_surv(xx, *p))
    return ls, win


def log10_beta(logsurvs, dc):
    """log10 beta_PBH of each form, Eq. (eq:beta_fast), in the ratio x = delta/dbar_c."""
    return {k: float(np.log10(max(beta_from_logsurv(v, x_c=1.0, scale=dc, gamma=GAMMA_CC,
                                                     K=K_CC, f_max=F_MAX), 1e-300)))
            for k, v in logsurvs.items()}


def load_fast(rate):
    """delta^(C) of every history at one rate, chunk folders in order. A chunk without
    done.txt has not finished and stops the reduction."""
    chunks = sorted(p for p in data_path("fast_highrate", "A", f"b{rate}").glob("c*")
                    if p.is_dir())
    out = []
    for chunk in chunks:
        if not (chunk / "done.txt").exists():
            raise SystemExit(f"unfinished chunk {chunk}")
        out.append(np.fromfile(next(chunk.glob("*_dC.bin"))))
    return np.concatenate(out)


def reduce_rate(rate, tails, xi):
    dC = load_fast(rate)
    t = trends(rate, tails, xi)
    res = {}
    for name, dc in (("dc", t["dbar_c"]), ("dc_lo", t["dbar_c"] - DC_SHIFT),
                     ("dc_hi", t["dbar_c"] + DC_SHIFT)):
        ls, win = fit_forms(dC / dc, dC.size)
        res[name] = log10_beta(ls, dc)
    lnorm = np.log10(NORM0 * t["xi"])
    fast = res["dc"]
    entry = dict(
        N=int(dC.size), sigma=float(dC.std()), x_max=float(dC.max() / t["dbar_c"]),
        window=list(win), trends=t, log10_beta_fast=fast,
        log10_beta_fast_dc_lo=res["dc_lo"], log10_beta_fast_dc_hi=res["dc_hi"],
        log10_T_fast={k: -lnorm - v for k, v in fast.items()},
        log10_T_precise={k: -lnorm - (v + t["gain_lin"]) for k, v in fast.items()},
        log10_T_precise_flatgain={k: -lnorm - (v + t["gain_flat"]) for k, v in fast.items()})
    print(f"beta/H = {rate}: N {entry['N']}, window {win}, dbar_c {t['dbar_c']:.3f}, "
          f"xi {t['xi']:.3f}, gain {t['gain_lin']:.2f}")
    for k in TAIL_FORMS:
        if k in fast:
            print(f"  {k:12s} log10 T_reh at f_PBH = 1: fast {entry['log10_T_fast'][k]:+6.2f}, "
                  f"precise {entry['log10_T_precise'][k]:+6.2f}")
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rates", default=",".join(str(b) for b in HIGH_RATES),
                        help="comma-separated rates (default: deltapt.bounds.HIGH_RATES)")
    parser.add_argument("--out", default=str(DATA / "reduced"),
                        help="output folder (default: data/reduced)")
    args = parser.parse_args()

    tails = load_json("reduced", "tail_fits_A.json")
    xi = load_json("reduced", "xi_tail.json")
    out = {str(b): reduce_rate(b, tails, xi) for b in (int(r) for r in args.rates.split(","))}

    path = output_dir(args.out) / "highrate_A.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
