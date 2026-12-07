"""Scenario A bound on T_reh at rates above the computed ones, from the fast arm alone.

At beta/H_* = 9 to 12 only the fast arm is run, 1e4 histories per rate with the settings
of the production fast arm. The compressed exponential of Eq. (eq:S_comp) is fitted
jointly over these rates and the production rates 6 to 8, in the form of Eq.
(eq:joint_fit) used by pipeline/fit_tails.py: the exponent c is linear in the rate and
the scale x0 is fitted at each rate. Every rate enters with the same weight, 1e4 points
in the window 1e-4 <= P(>x) < 1e-2. A production rate enters through every 100th of its
1e6 histories, sorted, which are its exact quantiles at that spacing. The abundance
follows from Eq. (eq:beta_fast) with the fluid compaction maximum of Eq.
(eq:compaction_nl), f = 2/3.

Three inputs come from the precise arm, which is not run above 8. They are continued
linearly in the rate from the computed rates 3 to 8 (see trends):
    dbar_c   tail-averaged threshold of the fast estimate, fitted over 5 to 8,
    xi       <[H(t_L)/H_*]^{1/2}> over the top 1% of the tail, fitted over 5 to 8,
    gain     log10(beta_precise/beta_fast) of the joint fits, fitted over 6 to 8.
The precise estimate is the fast one shifted by the gain. The 68% interval of the fast
estimate comes from refitting NBOOT resamplings of the histories above 8, the production
quantiles kept fixed.

Output, data/reduced/highrate_A.json:
    fit_rates, window, n_per_rate, nboot   the setup of the joint fit
    rates/<rate>   c, x0 and lnA_c = log P(>0) of the joint fit, the dbar_c and xi used,
                   and log10 T_reh [GeV] at f_PBH = 1 of the fast estimate, log10_T_fast.
                   Above 8 also the gain, the precise estimate log10_T_precise, and the
                   16th and 84th percentiles of log10_T_fast, log10_T_fast_1sigma.

With --per-rate each rate above 8 is instead fitted on its own with the four tail forms
of Eq. (eq:tail_forms), in the first survival window of WINDOWS holding MIN_PTS
histories, and the result goes to highrate_per_rate_A.json. The figures do not use it.
Fitted alone, the rates scatter around the joint fit, by up to 3.4 decades in the fast
T_reh of the compressed form.

Inputs: data/fast_highrate/A/b<rate>/c*/*_dC.bin, data/reduced/fast_A.npz,
data/reduced/tail_fits_A.json, data/reduced/xi_tail.json.
Output: data/reduced/highrate_A.json (highrate_per_rate_A.json with --per-rate).
Run: python pipeline/highrate.py [--nboot N] [--per-rate [--rates 9,10]] [--out DIR]
"""
import argparse
import json

import numpy as np

from deltapt.bounds import FORM, NORM0, TAIL_FORMS
from deltapt.collapse import (GAMMA_CC, K_CC, beta_from_logsurv, logsurv_exponential,
                              logsurv_from_surv, logsurv_gaussian, logsurv_stretched)
from deltapt.files import DATA, data_path, load_json, output_dir
from deltapt.survival import load_fast as load_production
from deltapt.tails import fit as deltafit2, surv as deltafit2_surv

PRODUCTION_RATES = (6, 7, 8)       # production rates in the joint fit, 1e6 histories each
FAST_ONLY_RATES = (9, 10, 11, 12)  # data/fast_highrate/A/b<rate>, 1e4 histories each
JOINT_WINDOW = (1e-4, 1e-2)        # window in P(>x) of the joint fit
N_PER_RATE = 10000                 # points per rate in the joint fit
NBOOT = 60                         # resamplings for the 68% interval
SEED = 1
F_MAX = 2.0 / 3.0                  # largest compaction f (radiation), Eq. (eq:compaction_nl)
COMPUTED_RATES = np.arange(3, 9)   # rates with both arms, from which the trends are continued
# Survival windows of the per-rate fits, tried in turn as in tail_fits_A.json. The lower
# edge is floored at 1/N, and the first window with MIN_PTS histories is used.
WINDOWS = ((1e-6, 1e-3), (1e-5, 1e-2), (1e-4, 1e-1), (1e-3, 3e-1))
MIN_PTS = 40
DC_SHIFT = 0.01                    # shift of dbar_c for the sensitivity entries (per rate)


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


def log10_beta(logsurvs, dc):
    """log10 beta_PBH of each form, Eq. (eq:beta_fast), in the ratio x = delta/dbar_c."""
    return {k: float(np.log10(max(beta_from_logsurv(v, x_c=1.0, scale=dc, gamma=GAMMA_CC,
                                                     K=K_CC, f_max=F_MAX), 1e-300)))
            for k, v in logsurvs.items()}


def load_fast(rate):
    """delta^(C) of every history at one rate above 8, chunk folders in order. A chunk
    without done.txt has not finished and stops the reduction."""
    chunks = sorted(p for p in data_path("fast_highrate", "A", f"b{rate}").glob("c*")
                    if p.is_dir())
    out = []
    for chunk in chunks:
        if not (chunk / "done.txt").exists():
            raise SystemExit(f"unfinished chunk {chunk}")
        out.append(np.fromfile(next(chunk.glob("*_dC.bin"))))
    return np.concatenate(out)


# ---------------------------------------------------------------------------
# joint fit over 6 to 12, the points of the two bound figures
# ---------------------------------------------------------------------------

def compressed_joint(points):
    """The compressed form fitted jointly over the rates, as in pipeline/fit_tails.py.
    In JOINT_WINDOW, log(-log(S/P(>0))) = (c + c' t) log x + m_b is a linear least-squares
    problem over all rates, with t the rate minus the mean rate and x0 = exp(-m_b/c).
    points: {rate: N_PER_RATE values of x, sorted descending}.
    Returns {rate: (c, x0, log P(>0))}."""
    rates = sorted(points)
    ref = float(np.mean(rates))
    rows, ys, lnP0 = [], [], {}
    for i, b in enumerate(rates):
        x = points[b]
        S = np.arange(1, x.size + 1) / float(N_PER_RATE)
        lnP0[b] = float(np.log((x > 0).sum() / float(N_PER_RATE)))
        m = (S >= JOINT_WINDOW[0]) & (S < JOINT_WINDOW[1])
        L = np.log(S[m]) - lnP0[b]
        ok = L < 0
        ln = np.log(x[m][ok])
        X = np.zeros((ln.size, 2 + len(rates)))
        X[:, 0], X[:, 1], X[:, 2 + i] = ln, (b - ref) * ln, 1.0
        rows.append(X)
        ys.append(np.log(-L[ok]))
    q = np.linalg.lstsq(np.vstack(rows), np.concatenate(ys), rcond=None)[0]
    out = {}
    for i, b in enumerate(rates):
        c = q[0] + q[1] * (b - ref)
        out[b] = (float(c), float(np.exp(-q[2 + i] / c)), lnP0[b])
    return out


def log10_T(fit, dc, xi_rate):
    """log10 T_reh [GeV] at f_PBH = 1 for the compressed form fit = (c, x0, log P(>0))."""
    lb = log10_beta({FORM: logsurv_stretched(*fit)}, dc)[FORM]
    return float(-np.log10(NORM0 * xi_rate) - lb)


def joint(tails, xi, nboot):
    """The joint fit over PRODUCTION_RATES and FAST_ONLY_RATES, in the layout of the
    module docstring."""
    rates = PRODUCTION_RATES + FAST_ONLY_RATES
    dc, xi_r, raw, points = {}, {}, {}, {}
    for b in rates:
        if b in PRODUCTION_RATES:
            dc[b], xi_r[b] = tails["dc_fast_table"][str(b)], xi["A"][str(b)]["top1"]
            x = load_production("A", b) / dc[b]          # sorted descending
            step = x.size // N_PER_RATE
            points[b] = x[step - 1::step]
        else:
            t = trends(b, tails, xi)
            dc[b], xi_r[b] = t["dbar_c"], t["xi"]
            raw[b] = load_fast(b) / dc[b]                # in the order of the histories
            points[b] = np.sort(raw[b])[::-1]
        if points[b].size != N_PER_RATE:
            raise SystemExit(f"beta/H = {b}: {points[b].size} points, expected {N_PER_RATE}")

    fits = compressed_joint(points)
    out = dict(fit_rates=list(rates), window=list(JOINT_WINDOW), n_per_rate=N_PER_RATE,
               nboot=nboot, rates={})
    for b in rates:
        c, x0, lnA = fits[b]
        e = dict(c=c, x0=x0, lnA_c=lnA, dbar_c=dc[b], xi=xi_r[b],
                 log10_T_fast=log10_T(fits[b], dc[b], xi_r[b]))
        if b in FAST_ONLY_RATES:
            e["gain"] = trends(b, tails, xi)["gain_lin"]
            e["log10_T_precise"] = e["log10_T_fast"] - e["gain"]
        out["rates"][str(b)] = e

    # Resample the histories above 8 with replacement, production quantiles kept fixed.
    if nboot:
        rng = np.random.default_rng(SEED)
        draws = []
        for _ in range(nboot):
            replica = dict(points)
            for b in FAST_ONLY_RATES:
                replica[b] = np.sort(rng.choice(raw[b], raw[b].size, replace=True))[::-1]
            refit = compressed_joint(replica)
            draws.append([log10_T(refit[b], dc[b], xi_r[b]) for b in FAST_ONLY_RATES])
        draws = np.array(draws)
        for k, b in enumerate(FAST_ONLY_RATES):
            lo, hi = np.percentile(draws[:, k], [16, 84])
            out["rates"][str(b)]["log10_T_fast_1sigma"] = [float(lo), float(hi)]

    for b in rates:
        e = out["rates"][str(b)]
        line = f"beta/H = {b:2d}: c {e['c']:.3f}, log10 T_reh fast {e['log10_T_fast']:+6.2f}"
        if b in FAST_ONLY_RATES:
            line += f", precise {e['log10_T_precise']:+6.2f}"
            if nboot:
                line += " (fast 68%: {:+.2f} to {:+.2f})".format(*e["log10_T_fast_1sigma"])
        print(line)
    return out


# ---------------------------------------------------------------------------
# each rate fitted on its own (--per-rate), not used by the figures
# ---------------------------------------------------------------------------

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
    parser.add_argument("--nboot", type=int, default=NBOOT,
                        help="resamplings for the 68%% interval (default %d)" % NBOOT)
    parser.add_argument("--per-rate", action="store_true",
                        help="fit each rate on its own instead (highrate_per_rate_A.json)")
    parser.add_argument("--rates", default=",".join(str(b) for b in FAST_ONLY_RATES),
                        help="with --per-rate: comma-separated rates (default: 9 to 12)")
    parser.add_argument("--out", default=str(DATA / "reduced"),
                        help="output folder (default: data/reduced)")
    args = parser.parse_args()

    tails = load_json("reduced", "tail_fits_A.json")
    xi = load_json("reduced", "xi_tail.json")
    if args.per_rate:
        out = {str(b): reduce_rate(b, tails, xi)
               for b in (int(r) for r in args.rates.split(","))}
        name = "highrate_per_rate_A.json"
    else:
        out = joint(tails, xi, args.nboot)
        name = "highrate_A.json"

    path = output_dir(args.out) / name
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
