"""Joint fit of the curvature spectrum over the rates, Eq. (eq:PR_coeffs).

At each rate beta/H_* from 4 to 20 the spectrum of Eq. (eq:PR_fit), with n_UV = 3, is fitted
to the measured variance through the top-hat window, Eq. (eq:sigmafromP), with the weights
of Eq. (eq:PR_weights). The peak height, position and width are free. Straight lines
through their logarithms against ln beta seed the joint fit, in which each of the three is
a power law in beta/H_* and all rates are fitted at once.

Inputs: data/spectrum/pk_spectrum_sigma_fine_hiN_b*.csv.
Output: PR_fit_LV16_a3.json with
    per_rate   the fit at each rate: A (peak height), kp, b (= n_UV), c, chi2
    global_    P_peak = A0 beta^A1, k_p = k0 beta^k1, c = c0 beta^c1, with lnA0, lnk0, lnc0
    chi2_joint the misfit of the joint fit, summed over all rates
Run: python pipeline/spectrum_fit.py [--out DIR]   (default DIR: data/reduced)
"""
import argparse
import json

import numpy as np
from scipy.optimize import least_squares

from deltapt.files import DATA, output_dir
from deltapt.spectrum import C_HI, C_LO, N_UV, P_R, fit_data, joint_params

BETAS = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 17, 20]   # the range [4, 20] of the paper


def fit_rate(d):
    """Fit of (ln P_peak, ln k_p, ln c) at one rate. Started from four peak positions
    around the steepest rise of the variance and five widths, with the amplitude of
    each start set by a linear least squares. Returns the best of the 20 fits."""
    kf, s2, M, w = d["kf"], d["s2"], d["M"], d["w"]

    def res(p):
        return w * (M @ P_R(kf, np.exp(p[0]), np.exp(p[1]), np.exp(p[2])) - s2)

    lo = [np.log(1e-12), np.log(0.1), np.log(C_LO)]
    hi = [np.log(1.0), np.log(30.0), np.log(C_HI)]
    kp0 = float(np.clip(kf[int(np.argmax(np.gradient(s2, np.log(kf))))], 0.3, 20.0))
    best, chi2_best = None, np.inf
    for f in (0.5, 1.0, 2.0, 4.0):
        for lc in np.log([0.3, 1.0, 3.0, 10.0, 30.0]):
            s = np.array([0.0, np.log(kp0 * f), lc])
            Ms = M @ P_R(kf, 1.0, np.exp(s[1]), np.exp(s[2]))
            s[0] = np.clip(np.log(max(np.sum(w * w * Ms * s2) / np.sum((w * Ms) ** 2), 1e-14)),
                           lo[0] + 1e-6, hi[0] - 1e-6)
            r = least_squares(res, s, bounds=(lo, hi), method="trf", max_nfev=20000)
            chi2 = float(np.sum(r.fun ** 2))
            if chi2 < chi2_best:
                best, chi2_best = r.x, chi2
    A, kp, c = (np.exp(p) for p in best)
    return dict(A=float(A), kp=float(kp), b=N_UV, c=float(c), chi2=chi2_best)


def fit_joint(D, per):
    """Joint fit of th = (ln A0, A1, ln k0, k1, ln c0, c1) over all rates."""
    lb = np.log(np.array(BETAS, float))
    pA = np.polyfit(lb, np.log([per[b]["A"] for b in BETAS]), 1)
    pk = np.polyfit(lb, np.log([per[b]["kp"] for b in BETAS]), 1)
    pc = np.polyfit(lb, np.log([per[b]["c"] for b in BETAS]), 1)
    th0 = [pA[1], pA[0], pk[1], pk[0], pc[1], pc[0]]

    def res(th):
        return np.concatenate([
            D[b]["w"] * (D[b]["M"] @ P_R(D[b]["kf"], *joint_params(
                float(b), np.exp(th[0]), th[1], np.exp(th[2]), th[3], np.exp(th[4]), th[5]))
                - D[b]["s2"])
            for b in BETAS])

    r = least_squares(res, th0, method="trf", max_nfev=40000)
    return r.x, float(np.sum(r.fun ** 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: data/reduced)")
    args = parser.parse_args()

    D = {b: fit_data(b) for b in BETAS}
    per = {b: fit_rate(D[b]) for b in BETAS}
    th, chi2 = fit_joint(D, per)
    result = dict(
        per_rate={str(b): per[b] for b in BETAS},
        global_=dict(lnA0=th[0], A1=th[1], lnk0=th[2], k1=th[3], lnc0=th[4], c1=th[5],
                     A0=float(np.exp(th[0])), k0=float(np.exp(th[2])),
                     c0=float(np.exp(th[4]))),
        chi2_joint=chi2)
    path = output_dir(args.out or DATA / "reduced") / "PR_fit_LV16_a3.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    print(f"joint fit: P_peak = {result['global_']['A0']:.3g} beta^{th[1]:.3f}, "
          f"k_p = {result['global_']['k0']:.3g} beta^{th[3]:.3f}, "
          f"c = {result['global_']['c0']:.3g} beta^{th[5]:.3f}, chi2 = {chi2:.2f}")
    print("wrote", path)


if __name__ == "__main__":
    main()
