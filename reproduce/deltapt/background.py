"""Background cosmology of the phase transition, as the C++ solver integrates it.

averageevolution() is a line-by-line Python copy of `averageevolution` in the solver
(solver/catalogue/functions.cpp). It integrates, with an explicit Euler step dt,

    Gamma(t) = exp(beta t - (gpb beta t)^2 / 2)
    N(tau)   = 4 pi/3 sum_j dt Gamma(t_j) a_j^3 (tau - tau_j)^3      (Guth-Weinberg)
    F        = exp(-N)                                               false-vacuum fraction
    rhoR    += -rhoV0 (F - F0) - 4 H rhoR dt
    H        = sqrt(8 pi (rhoV0 F + rhoR) / 3)
    a       += H a dt
    tau     += dt / a

starting at t = tmin in vacuum domination, with H = 1, a = e^tmin, tau = 1 - e^-tmin and
a radiation seed rhoR = 1e-4 * 3/(8 pi).

RefBackground re-runs it for the global-catalogue data set (data/catalogue, beta/H = 5)
and checks the result against the a(t) and H(t) stored with the catalogue. Its conformal
time eta is the convention of the catalogue column eta_nuc, so any calculation that mixes
eta_nuc with an evaluation time must use RefBackground.eta_of_t.
"""
import numpy as np

from deltapt.files import data_path

# Parameters of the global-catalogue run
BETA = 5.0                         # beta / H_*
GPB = 0.0                          # gamma / beta
KFRAC_MIN = 0.10
KMAX = 1.8442602
RMAX = 1.0 / (KFRAC_MIN * KMAX)    # radius of the catalogue sampling ball
TMAX_ARG = 30.0
JCAP = 100                         # bubbles kept per patch by the solver
DT_DEN = 56800.0                   # dt = (100 - tmin) / DT_DEN
DT_REF_T1 = 100.0


def nucleation_rate(t, beta=BETA, gpb=GPB):
    """Nucleation rate per unit physical volume, in units of H_*^4."""
    return np.exp(beta * t - (gpb * beta * t) ** 2 / 2.0)


def averageevolution(tmin, jtmax, dt, beta=BETA, gpb=GPB):
    """Background on the solver's time grid.

    Returns a dict of arrays of length jtmax, t, a, H, eta (the solver's tau), F, rhoR,
    and the scalar rhoV0.
    """
    H = 1.0
    t = float(tmin)
    a = np.exp(H * tmin)
    tau = (1.0 - np.exp(-H * tmin)) / H
    rhoR = 1e-4 * 3.0 * H ** 2 / (8.0 * np.pi)
    rhoV0 = 3.0 * H ** 2 / (8.0 * np.pi) - rhoR
    F = 1.0

    tt = np.empty(jtmax)
    aa = np.empty(jtmax)
    HH = np.empty(jtmax)
    ee = np.empty(jtmax)
    FF = np.empty(jtmax)
    rR = np.empty(jtmax)

    # running moments of (tau - tau_j)^3, so N(tau) costs O(1) per step
    M0 = M1 = M2 = M3 = 0.0
    jlast = 0
    vacuum_gone = False
    for jt in range(jtmax):
        tt[jt], aa[jt], HH[jt], ee[jt], FF[jt], rR[jt] = t, a, H, tau, F, rhoR

        H = np.sqrt(8.0 * np.pi * (rhoV0 * F + rhoR) / 3.0)
        a += H * a * dt
        tau += dt / a                       # uses a after the update, as the solver does

        F0 = F
        if not vacuum_gone:
            while jlast <= jt:
                gj = nucleation_rate(tt[jlast], beta, gpb) * aa[jlast] ** 3
                tj = ee[jlast]
                M0 += gj
                M1 += gj * tj
                M2 += gj * tj * tj
                M3 += gj * tj * tj * tj
                jlast += 1
            N = 4.0 * np.pi / 3.0 * dt * (((M0 * tau - 3.0 * M1) * tau + 3.0 * M2) * tau - M3)
            vacuum_gone = N > 700.0
            F = np.exp(-N)
        else:
            F = 0.0

        rhoR += -rhoV0 * (F - F0) - 4.0 * H * rhoR * dt
        t += dt

    return dict(t=tt, a=aa, H=HH, eta=ee, F=FF, rhoR=rR, rhoV0=rhoV0)


class RefBackground:
    """Background of the global-catalogue run, recomputed on the solver's fine grid.

    Attributes: t, a, H, calH = aH, eta, F, rhoR, rhoV0, rho, dt, tmin, jtmax.
    jt_nuc_max is the first step at which nucleation stops (rho_V below 1e-10 rho_V0),
    lam_nuc the expected number of nucleations per step in the ball of radius RMAX.
    """

    def __init__(self, tag="A", cstar="g1692999", tmax_arg=TMAX_ARG, beta=BETA, gpb=GPB,
                 validate=True, tol=1e-7):
        self.tag, self.cstar, self.beta, self.gpb = tag, cstar, beta, gpb
        stored = np.loadtxt(data_path("catalogue", f"bkg_{tag}_{cstar}.dat"))
        self.file = dict(t=stored[:, 0], a=stored[:, 1], H=stored[:, 2], calH=stored[:, 3])

        # the solver's grid starts at the first stored time
        tmin = float(stored[0, 0])
        dtref = (DT_REF_T1 - tmin) / DT_DEN
        jtmax = int((tmax_arg - tmin) / dtref + 0.5)
        dt = ((tmin + jtmax * dtref) - tmin) / jtmax
        self.tmin, self.dt, self.jtmax = tmin, dt, jtmax

        bg = averageevolution(tmin, jtmax, dt, beta, gpb)
        self.t, self.a, self.H = bg["t"], bg["a"], bg["H"]
        self.eta, self.F, self.rhoR, self.rhoV0 = bg["eta"], bg["F"], bg["rhoR"], bg["rhoV0"]
        self.calH = self.a * self.H
        self.rho = 3.0 * self.H ** 2 / (8.0 * np.pi)

        # the stored table keeps every (jtmax // 2000)-th step
        self.stride = max(1, jtmax // 2000)
        self.sel = np.arange(0, jtmax, self.stride)
        self.resid = self._residual()
        if validate and self.resid > tol:
            raise RuntimeError(
                f"background re-run does not reproduce bkg_{tag}_{cstar}.dat "
                f"(largest relative difference {self.resid:.2e})")

        # nucleation stops once the false vacuum has gone (functions.cpp,
        # sample_global_catalogue)
        jn = 1
        while jn < jtmax - 1 and self.F[jn] > 1e-10 * self.F[0]:
            jn += 1
        self.jt_nuc_max = jn
        j = np.arange(1, jn)
        self.j_nuc = j
        self.lam_nuc = (dt * nucleation_rate(self.t[j], beta, gpb) * self.a[j] ** 3
                        * 4.0 * np.pi / 3.0 * RMAX ** 3)

    def _residual(self):
        n = min(len(self.sel), len(self.file["t"]))
        s = self.sel[:n]
        return max(np.max(np.abs(self.a[s] / self.file["a"][:n] - 1.0)),
                   np.max(np.abs(self.H[s] / self.file["H"][:n] - 1.0)))

    def eta_of_t(self, t):
        return np.interp(t, self.t, self.eta)

    def t_of_eta(self, eta):
        return np.interp(eta, self.eta, self.t)

    def Fbar_of_t(self, t):
        return np.interp(t, self.t, self.F)

    def Fbar_of_eta(self, eta):
        return np.interp(eta, self.eta, self.F)

    def at(self, t):
        """Background quantities at cosmic time t."""
        f = lambda y: np.interp(t, self.t, y)
        return dict(a=f(self.a), H=f(self.H), calH=f(self.calH), rho=f(self.rho),
                    rhoR=f(self.rhoR), Fbar=f(self.F), eta=f(self.eta))

    def exponent(self, eta, jt_max=None):
        """-ln Fbar at conformal time eta, from the solver's discrete sum. jt_max truncates
        the nucleation history (pass jt_nuc_max to match the catalogue)."""
        jj = np.arange(0, self.jtmax if jt_max is None else jt_max)
        g = self.dt * nucleation_rate(self.t[jj], self.beta, self.gpb) * self.a[jj] ** 3
        R = np.maximum(np.asarray(eta)[..., None] - self.eta[jj], 0.0)
        return 4.0 * np.pi / 3.0 * np.sum(g * R ** 3, axis=-1)

    def expected_nucleations(self, eta=None, dlo=0.0, dhi=RMAX):
        """Expected number of catalogue bubbles with eta_nuc < eta and dlo < d <= dhi."""
        m = np.ones(len(self.j_nuc), bool) if eta is None else (self.eta[self.j_nuc] < eta)
        frac = (dhi ** 3 - dlo ** 3) / RMAX ** 3
        return float(self.lam_nuc[m].sum() * frac)
