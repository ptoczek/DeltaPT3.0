"""Tail fits of the collapse ratio and the abundance they give, tail_fits_{A,B}.json.

For each scenario and each rate beta/H_* = 3..8, both samples of the collapse ratio x:

    precise   x = delta/delta_c(q), each history on its own collapse scale and threshold,
              survival normalised to the n_tot histories attempted
    fast      x = delta^(C)/dbar_c, one scale and the tail threshold dbar_c of the rate
              (the mean of delta_c over the top 5% in x, tail_threshold_<S>.json)

The steps:

1. Window. The first of WINDOWS, a range of P(>x), holding at least MIN_PTS points of
   both samples, with its lower edge raised to one history of the smaller sample.
2. Per-rate fits of the four forms of Eq. (eq:tail_forms) in that window. The exponential
   and the Gaussian are straight lines in log S. The compressed exponential takes its
   prefactor from the measured P(>0), Eq. (eq:S_comp), and is a straight line in
   log(-log(S/P(>0))) against log x. DeltaFit2 is fitted to the whole survival
   (deltapt.tails.fit).
3. Joint fit over the rates, Eq. (eq:joint_fit). x is measured in units of the scale
   s_beta where P(>x) = 0.1, and every parameter of a form is linear in beta/H_*.
4. beta_PBH of each form, Eq. (eq:beta_by_parts), with the compaction weight (f = 2/3) and
   the critical-collapse constants of deltapt.collapse. The precise sample uses the median
   of its delta_c as threshold scale, the fast one dbar_c.
5. Statistical errors. Each sample is resampled with replacement NBOOT times (the precise
   one keeps its n_tot attempts and draws the usable count binomially). The per-rate fits
   are redone on the same window, DeltaFit2 started from the fit to the full sample, and
   for the precise sample the joint compressed fit too. The 16th, 50th and 84th
   percentiles of log10 beta_PBH are kept. Every resampling has a fixed seed, so the
   result does not depend on the number of worker processes.

Output, per scenario: the fast threshold table, the joint coefficients ("joint"), and for
"fast" and "precise" at each rate the sample size, the window, the joint fit parameters
in the notation of Eq. (eq:tail_forms) ("fit_params"), beta_PBH of the joint fit
("beta_weighted") and of the per-rate fit ("beta_per_rate"), and the percentiles. The
compressed form is keyed "stretched" in the beta_PBH dictionaries.

Inputs: data/reduced/{precise,tail_threshold,fast}_{A,B}.*
Run: python pipeline/fit_tails.py [--scenario A|B] [--nboot N] [--out DIR]
"""
import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from math import exp

import numpy as np
from scipy.optimize import least_squares

from deltapt.collapse import (GAMMA_CC, K_CC, beta_from_logsurv, logsurv_exponential,
                              logsurv_from_surv, logsurv_gaussian, logsurv_stretched)
from deltapt.files import data_path, load_json, output_dir
from deltapt.survival import RATES, empirical_survival, load_fast, load_precise, precise_ratio
from deltapt.tails import fit as deltafit2_fit
from deltapt.tails import surv as deltafit2_survival

# fit windows in P(>x), tried in this order
WINDOWS = ((1e-6, 1e-3), (1e-5, 1e-2), (1e-4, 1e-1), (1e-3, 3e-1))
MIN_PTS = 40                 # fewest survival points of each sample in the window
SCALE_LEVEL = 0.1            # P(>x) that defines the scale s_beta of the joint fit
F_MAX = 2.0 / 3.0            # maximal compaction f of Eq. (eq:compaction_nl), radiation
TAIL_CUT = "p5"              # dbar_c: mean delta_c over the top 5% in x
DC_FAST = 0.70               # constant fast threshold, used for a rate with no measured one
MIN_FAST = 900000            # a fast sample smaller than this is incomplete
NBOOT = 200
FORMS = ("exponential", "stretched", "gaussian", "deltafit2")
SEED_JOINT = 20261030


# ---------------------------------------------------------------------------
# per-rate fits
# ---------------------------------------------------------------------------

def in_window(x, n, win):
    S = empirical_survival(x, n)
    return (S >= win[0]) & (S < win[1])


def pick_window(samples):
    """First window holding MIN_PTS points of every (x, n) in samples."""
    lowest = 1.0 / min(n for _, n in samples)
    for lo, hi in WINDOWS:
        win = (max(lo, lowest), hi)
        if win[0] >= win[1]:
            continue
        if all(in_window(x, n, win).sum() >= MIN_PTS for x, n in samples):
            return win
    return None


def log_p0(x, n):
    """log P(>0), the measured prefactor of the compressed form."""
    return float(np.log(max((x > 0).sum(), 1) / float(n)))


def fit_rate(x, n, win, p0=None):
    """The four forms fitted to one sample (x descending, n attempts) in the window.
    p0 starts DeltaFit2 from one point instead of its nine."""
    m = in_window(x, n, win)
    if m.sum() < MIN_PTS:
        return None
    xf, L = x[m], np.log(empirical_survival(x, n)[m])
    p1 = np.polyfit(xf, L, 1)
    p2 = np.polyfit(xf ** 2, L, 1)
    lnA_c = log_p0(x, n)
    ok = L - lnA_c < 0
    p3 = np.polyfit(np.log(xf[ok]), np.log(-(L[ok] - lnA_c)), 1)
    c, x0 = p3[0], exp(-p3[1] / p3[0])
    d2 = deltafit2_fit(x, n_ref=n, kmin=1, p0=p0)
    return dict(p1=p1, p2=p2, c=c, x0=x0, lnA_c=lnA_c, win=win, npts=int(m.sum()), d2=d2,
                lam=float(-p1[0]), xlo=float(xf.min()), xhi=float(xf.max()))


def abundances(f, dc):
    """beta_PBH of each form of the fit f, Eq. (eq:beta_by_parts), and the bare K P(>1)."""
    logsurvs = dict(exponential=logsurv_exponential(f["p1"]),
                    gaussian=logsurv_gaussian(f["p2"]),
                    stretched=logsurv_stretched(f["c"], f["x0"], f["lnA_c"]))
    if f.get("d2"):
        logsurvs["deltafit2"] = logsurv_from_surv(
            lambda xx, p=f["d2"]["p"]: deltafit2_survival(xx, *p))
    full, bare = {}, {}
    for name, logsurv in logsurvs.items():
        bare[name] = float(K_CC * np.exp(np.atleast_1d(logsurv(1.0))[0]))
        full[name] = beta_from_logsurv(logsurv, x_c=1.0, scale=dc, f_max=F_MAX)
    return full, bare


def fit_params(f):
    """The parameters of the four forms in the notation of Eq. (eq:tail_forms)."""
    d2 = f.get("d2")
    return dict(
        exponential=dict(lam=float(-f["p1"][0]), log_A=float(f["p1"][1]),
                         A=float(np.exp(f["p1"][1]))),
        compressed=dict(c=float(f["c"]), x0=float(f["x0"]), log_A=float(f["lnA_c"]),
                        A=float(np.exp(f["lnA_c"]))),
        gaussian=dict(lam2=float(-f["p2"][0]), log_A=float(f["p2"][1]),
                      A=float(np.exp(f["p2"][1]))),
        deltafit2=None if not d2 else dict(
            log_N=float(d2["lnN"]), N=float(np.exp(d2["lnN"])), eps=float(d2["eps"]),
            mu=float(d2["mu"]), lam=float(d2["lam"]), b=float(d2["beta"]),
            rms_log_S=float(d2["rms"]), S_at_1=float(d2["S1"])))


# ---------------------------------------------------------------------------
# joint fit over the rates, Eq. (eq:joint_fit)
# ---------------------------------------------------------------------------

def scale(x, n):
    """x at which P(>x) of the descending sample falls to SCALE_LEVEL."""
    return float(x[int(round(SCALE_LEVEL * n)) - 1])


def scaled_points(samples):
    """Window points of every rate in units of its scale: {rate: (nu, t, log S)}, with
    t = beta/H_* minus the mean rate. Also returns the scales."""
    rate_ref = float(np.mean(sorted(samples)))
    points, scales = {}, {}
    for beta in sorted(samples):
        x, n, win = samples[beta]
        s = scale(x, n)
        S = np.arange(1, x.size + 1) / float(n)
        m = (S >= win[0]) & (S < win[1])
        points[beta] = (x[m] / s, np.full(int(m.sum()), beta - rate_ref), np.log(S[m]))
        scales[beta] = s
    return points, scales, rate_ref


def design(form, nu, t, L):
    """Linear least-squares rows of one rate. Exponential and Gaussian:
    log S = a + a' t - (k + k' t) nu^(1 or 2). Compressed, with L = log(S/P(>0)):
    log(-L) = (c + c' t) log nu + m + m' t."""
    if form == "exponential":
        return np.c_[np.ones_like(nu), t, -nu, -t * nu], L
    if form == "gaussian":
        return np.c_[np.ones_like(nu), t, -nu ** 2, -t * nu ** 2], L
    ok = L < 0
    ln, tt = np.log(nu[ok]), t[ok]
    return np.c_[ln, tt * ln, np.ones_like(ln), tt], np.log(-L[ok])


def linear_joint(form, points, lnP0=None):
    rows = [design(form, nu, t, L if lnP0 is None else L - lnP0[b])
            for b, (nu, t, L) in sorted(points.items())]
    X, y = zip(*rows)
    return np.linalg.lstsq(np.vstack(X), np.concatenate(y), rcond=None)[0]


def deltafit2_at(q, t):
    """DeltaFit2 parameters (ln N, e, mu, ln lam, b) at offset t, each linear in t. e and
    b are floored at the lower bounds of deltapt.tails.fit."""
    return (q[0] + q[5] * t, max(q[1] + q[6] * t, 0.05), q[2] + q[7] * t,
            q[3] + q[8] * t, max(q[4] + q[9] * t, 0.15))


def deltafit2_joint(samples):
    """samples: list of (t, nu, log S). Multi-start least squares, as deltapt.tails.fit."""
    def residual(q):
        out = []
        for t, nu, L in samples:
            with np.errstate(all="ignore"):
                out.append(np.log(np.maximum(deltafit2_survival(nu, *deltafit2_at(q, t)),
                                             1e-300)) - L)
        return np.concatenate(out)
    lo = np.r_[-60, 0.05, -50, -25, 0.15, -20, -50, -20, -10, -2]
    hi = np.r_[60, 2000, 50, 25, 8, 20, 50, 20, 10, 2]
    best = None
    for e0 in (2.0, 5.0, 15.0):
        for b0 in (0.6, 1.0, 1.5):
            try:
                r = least_squares(residual, np.r_[0.0, e0, 1.0, 0.0, b0, np.zeros(5)],
                                  bounds=(lo, hi), max_nfev=3000)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
    return best


def joint_fits(samples, n_df2=400):
    """samples: {rate: (x descending, n, window)}. Returns {rate: fit} in the layout of
    fit_rate(), with the parameters converted back to x, and the joint record."""
    lnP0 = {b: log_p0(x, n) for b, (x, n, _) in samples.items()}
    points, scales, rate_ref = scaled_points(samples)
    coef = {"exponential": linear_joint("exponential", points),
            "gaussian": linear_joint("gaussian", points),
            "stretched": linear_joint("stretched", points, lnP0)}
    # DeltaFit2 is fitted to the whole survival of each rate, sampled evenly in log S
    df2_samples = []
    for beta in sorted(samples):
        x, n, _ = samples[beta]
        idx = np.unique(np.round(np.geomspace(1, x.size, n_df2)).astype(int)) - 1
        df2_samples.append((beta - rate_ref, x[idx] / scales[beta],
                            np.log((idx + 1) / float(n))))
    d2 = deltafit2_joint(df2_samples)

    out = {}
    for i, beta in enumerate(sorted(samples)):
        s, t = scales[beta], beta - rate_ref
        _, _, win = samples[beta]
        xw = samples[beta][0][in_window(*samples[beta])]
        pe, pg, pc = coef["exponential"], coef["gaussian"], coef["stretched"]
        a_e, k_e = pe[0] + pe[1] * t, pe[2] + pe[3] * t
        a_g, k_g = pg[0] + pg[1] * t, pg[2] + pg[3] * t
        c, m = pc[0] + pc[1] * t, pc[2] + pc[3] * t
        f = dict(p1=np.array([-k_e / s, a_e]), p2=np.array([-k_g / s ** 2, a_g]),
                 c=float(c), x0=float(s * np.exp(-m / c)), lnA_c=float(lnP0[beta]),
                 win=win, npts=int(xw.size), lam=float(k_e / s),
                 xlo=float(xw.min()), xhi=float(xw.max()), d2=None)
        if d2 is not None:
            lnN, e, mu, lnlam, b = deltafit2_at(d2.x, t)
            p = np.array([lnN, e / s, mu * s, lnlam, b])
            _, nu, L = df2_samples[i]
            with np.errstate(all="ignore"):
                r = np.log(np.maximum(deltafit2_survival(nu * s, *p), 1e-300)) - L
            f["d2"] = dict(p=p, lnN=float(lnN), eps=float(e / s), mu=float(mu * s),
                           lam=float(np.exp(lnlam)), beta=float(b),
                           rms=float(np.sqrt(np.mean(r ** 2))),
                           S1=float(deltafit2_survival(np.array([1.0]), *p)[0]))
        out[beta] = f
    record = {k: [float(v) for v in coef[k]] for k in coef}
    if d2 is not None:
        record["deltafit2"] = [float(v) for v in d2.x]
    joint = dict(rate_ref=rate_ref, scale_level=SCALE_LEVEL,
                 scale={str(b): scales[b] for b in sorted(samples)}, coef=record)
    return out, joint


def joint_compressed(samples):
    """The compressed form of joint_fits() alone: {rate: (c, x0, log P(>0))}."""
    lnP0 = {b: log_p0(x, n) for b, (x, n, _) in samples.items()}
    points, scales, rate_ref = scaled_points(samples)
    q = linear_joint("stretched", points, lnP0)
    out = {}
    for beta in sorted(samples):
        t = beta - rate_ref
        c, m = q[0] + q[1] * t, q[2] + q[3] * t
        out[beta] = (float(c), float(scales[beta] * np.exp(-m / c)), float(lnP0[beta]))
    return out


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------

def resample(rng, x, n):
    """One bootstrap replica of the descending sample x out of n attempts."""
    k = int(rng.binomial(n, x.size / float(n)))
    return np.sort(x[rng.integers(0, x.size, k)])[::-1]


def percentiles(values):
    return [float(np.percentile(values, q)) for q in (16, 50, 84)]


def bootstrap_rate(job):
    """Percentiles of log10 beta_PBH of the per-rate fits of one sample."""
    x, n, win, p0, dc, seed, nboot = job
    rng = np.random.default_rng(seed)
    values = {k: [] for k in FORMS}
    for _ in range(nboot):
        f = fit_rate(resample(rng, x, n), n, win, p0=p0)
        if f is None:
            continue
        full, _ = abundances(f, dc)
        for k in FORMS:
            v = full.get(k, 0.0)
            values[k].append(np.log10(v) if v > 0 else -300.0)
    return {k: percentiles(v) for k, v in values.items() if v}


def bootstrap_joint(samples, dc, nboot):
    """Percentiles of log10 beta_PBH of the joint compressed fit, per rate."""
    rng = np.random.default_rng(SEED_JOINT)
    values = {b: [] for b in samples}
    for _ in range(nboot):
        replica = {b: (resample(rng, x, n), n, win) for b, (x, n, win) in samples.items()}
        try:
            fits = joint_compressed(replica)
        except Exception:
            continue
        for b, (c, x0, lnA) in fits.items():
            v = beta_from_logsurv(logsurv_stretched(c, x0, lnA), x_c=1.0, scale=dc[b],
                                  f_max=F_MAX)
            values[b].append(np.log10(v) if v > 0 else -300.0)
    return {b: percentiles(v) for b, v in values.items() if v}


# ---------------------------------------------------------------------------
# one scenario
# ---------------------------------------------------------------------------

def run(scenario, nboot, workers):
    precise = load_precise(scenario)
    threshold_file = f"tail_threshold_{scenario}.json"
    dc_table = {int(b): float(v[TAIL_CUT]["dc_mean"])
                for b, v in load_json("reduced", threshold_file)["rates"].items()}
    dc_median = {int(b): float(np.median(np.asarray(v["dc"], float)))
                 for b, v in precise.items()}

    arms = {"fast": {}, "precise": {}}
    for beta in RATES:
        # the float32 copy of the scenario B sample is the one the published fits used
        delta = load_fast(scenario, beta, single_precision=scenario == "B")
        if delta.size < MIN_FAST:
            raise SystemExit(f"scenario {scenario}, beta/H = {beta}: fast sample incomplete")
        fast = (delta / dc_table.get(beta, DC_FAST), delta.size)
        prec = precise_ratio(precise[str(beta)])
        win = pick_window([fast, prec])
        for arm, (x, n), dc_arm in (("fast", fast, dc_table.get(beta, DC_FAST)),
                                    ("precise", prec, dc_median.get(beta, DC_FAST))):
            per_rate = fit_rate(x, n, win)
            arms[arm][beta] = dict(x=x, n=n, dc=dc_arm, per_rate=per_rate,
                                   beta_per_rate=abundances(per_rate, dc_arm)[0])

    joint = {}
    for arm, rates in arms.items():
        fits, joint[arm] = joint_fits({b: (d["x"], d["n"], d["per_rate"]["win"])
                                       for b, d in rates.items()})
        for b, d in rates.items():
            d["fit"] = fits[b]
            d["beta"] = abundances(fits[b], d["dc"])

    jobs, keys = [], []
    for beta in RATES:
        for arm, offset in (("fast", 0), ("precise", 1)):
            d = arms[arm][beta]
            p0 = d["per_rate"]["d2"]["p"] if d["per_rate"].get("d2") else None
            jobs.append((d["x"], d["n"], d["per_rate"]["win"], p0, d["dc"],
                         1000 * beta + offset, nboot))
            keys.append((arm, beta))
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        boot = dict(zip(keys, pool.map(bootstrap_rate, jobs)))
    boot_joint = bootstrap_joint({b: (d["x"], d["n"], d["per_rate"]["win"])
                                  for b, d in arms["precise"].items()},
                                 {b: d["dc"] for b, d in arms["precise"].items()}, nboot)

    summary = dict(dc_fast=DC_FAST, dc_fast_table={str(b): v for b, v in dc_table.items()},
                   dc_fast_source=f"{threshold_file}, top 5% in x", tail_fit="joint",
                   collapse="typeII, gamma = %g, K = %g" % (GAMMA_CC, K_CC),
                   mass_law=dict(gamma=GAMMA_CC, K=K_CC, f_max=F_MAX), min_count=1,
                   joint=joint)
    if scenario == "A":
        # provenance of the scenario A inputs (fast_A.npz gathers data/fast/A/<fast_glob>)
        summary.update(
            scenario="A", precise_source="precise_A.json", fast_glob="b<rate>/c*/*_dC.bin",
            min_n=MIN_FAST, rates_plotted=list(RATES),
            windows_used=[list(w) for w in sorted({tuple(d["fit"]["win"])
                                                   for rates in arms.values()
                                                   for d in rates.values()})],
            single_arm_rates=[])
    for arm, rates in arms.items():
        summary[arm] = {}
        for beta, d in rates.items():
            x, n, f = d["x"], d["n"], d["fit"]
            full, bare = d["beta"]
            summary[arm][beta] = dict(
                N=int(x.size), n_ref=int(n), x_max=float(x.max()),
                n_above_xc=int((x >= 1.0).sum()), surv_at_1=float((x >= 1.0).sum()) / float(n),
                window=list(f["win"]), n_fit_pts=f["npts"], lam=f["lam"],
                x_fit_lo=float(f["xlo"]), x_fit_hi=float(f["xhi"]), delta_c=float(d["dc"]),
                # beta_PBH/(K P(>1)) of the exponential form
                choptuik_factor=float(full["exponential"] / bare["exponential"]
                                      if bare["exponential"] else float("nan")),
                fit_params=fit_params(f),
                beta_weighted={k: float(v) for k, v in full.items()},
                beta_bare_KS1={k: float(v) for k, v in bare.items()},
                beta_per_rate={k: float(v) for k, v in d["beta_per_rate"].items()},
                log10_beta_per_rate_p16_p50_p84=boot[(arm, beta)],
                log10_beta_joint_p16_p50_p84=boot_joint.get(beta) if arm == "precise" else None)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=("A", "B"), default=None,
                        help="one scenario only (default: both)")
    parser.add_argument("--nboot", type=int, default=NBOOT,
                        help="bootstrap replicas (default %d)" % NBOOT)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="processes for the per-rate bootstrap")
    parser.add_argument("--out", default=None, help="output folder (default: data/reduced)")
    args = parser.parse_args()
    out = output_dir(args.out or data_path("reduced"))
    for scenario in ([args.scenario] if args.scenario else ["A", "B"]):
        summary = run(scenario, args.nboot, args.workers)
        path = out / f"tail_fits_{scenario}.json"
        with open(path, "w") as f:
            json.dump(summary, f, indent=1)
        print("wrote", path)


if __name__ == "__main__":
    main()
