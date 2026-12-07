// functions_A.cpp -- SINGLE SOURCE for scenario B (default) and scenario A (-DSCEN_A).
//
// Generated mechanically from functions.cpp (the scenario-B production source that
// built prod/) by applying the A-vs-B delta measured on the laptop pair
// functions_scenarioB.cpp / functions_scenarioA.cpp. Every hunk is guarded, and the
// #else branch is the original functions.cpp line byte-for-byte, so a build without
// -DSCEN_A is bit-identical to binPTL by construction. This is a PORT of the delta,
// not a file swap: the catalogue-generation fix that functions.cpp carries and the
// laptop files do not is preserved.
//
// Physics of the delta (scenario A = full wall population, no l_max truncation):
//   * the collision-weighted fragment sum is subtracted from the wall source in
//     boundary, Pi, LaplPi and v (Sfrag[j] / the gamma_w_c loops / S_c / Sav);
//   * the plasma flux term k^2 (q_dyn - v)/a is dropped from both the deltarhoR and
//     the deltarho_C updates, the total momentum being evolved by the wall-gas Euler
//     equation instead.
int g_jt_stop = -1;   // -1 = full time grid (default)
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include "functions.h"


// ---- SCALE-ALIGNED EXACT/MEAN-FIELD SPLIT (g_jt_split) ---------------------
// The solver treats the first J bubbles exactly and hands the rest to an
// ensemble-averaged continuation. The handover is located by scanning Nbark
// for the step where the EXPECTED cumulative bubble count of the patch of
// radius 1/k reaches J. Nbark scales with the patch volume, so a single global
// J puts the handover at a DIFFERENT TIME on every rung: measured at
// beta/H*=5, J=480, the five-rung set hands over at t* = 0.779, 0.880, 0.982,
// 1.085, 1.190 from the largest patch to the smallest. Doubling J slides all
// five later by ~0.095 but leaves the 0.41 spread intact (0.402, 0.411, 0.421,
// 0.433 at J = 240, 480, 960, 1920), so the spread never closes with J.
//
// That spread is the reason delta^(C) never converged in J. One catalogue is
// shared by every rung and it stops at the GENERATION rung's handover, so on
// the smaller patches nothing sources the window between the catalogue's end
// and that rung's own, later handover. For the top rung the window is 0.41
// wide and ends 0.11 before the read time, i.e. it sits exactly where
// delta^(C) is measured.
//
// When g_jt_split >= 0 every rung hands over at that one timestep instead.
// Since J enters the four *_term_fun kernels and Fk2 ONLY through this scan,
// fixing the index is exactly equivalent to giving each rung its own
// J(k) = Nbark(k, t_c), and it makes the mean field start where the catalogue
// stops on every rung by construction.
int g_jt_split = -1;

// set when the explicit sum ran out of CAPACITY (jb hit J) while nucleation
// should still have been running: results are then still truncated and the
// caller must raise the capacity.
int g_jb_capacity_hit = 0;

// the handover step for this rung: the aligned index when set, else the
// count-based scan the code has always used.
static int split_index(vector<vector<double> >& Nk, int J) {
    if (g_jt_split >= 0) { return min(g_jt_split, (int)Nk.size() - 1); }
    int jt = 0;
    while (jt < (int)Nk.size() && Nk[jt][1] < (double)J) { jt++; }
    return jt;
}
// J-truncation diagnostics: how many bubbles the explicit sum actually held,
// and the timestep at which the J cap first bound (-1 = never bound).
int g_jb_end = 0;
int g_jb_capped_at = -1;

// ---- CONV_TEST PATCH (CL_conv_test, 2026-10-15) ----------------------------
// g_jcut: with the aligned split (g_jt_split >= 0), the replay inserts ONLY the
// catalogue bubbles whose entry step into THIS rung's ball is < g_jt_split.
// Without it, a bubble that entered the generation ball before the split but
// enters a smaller ball after it is replayed explicitly AND is counted again by
// that rung's mean field (which starts at the same split), i.e. double counted.
// With it the explicit set is exactly {entry_k < t_c} (complete, since entry
// into a concentric smaller ball is never earlier than into the generation
// ball) and the mean field is exactly {entry_k >= t_c}: a partition.
int g_jcut = 0;

// ---- Late-bubble sources with the history's own false-vacuum fraction -------------
// PTL_LATEHIST selects how the four sources of the bubbles j > J (App. D/E of the paper)
// are computed:
//   0  tables built once per ball with the ENSEMBLE MEAN false-vacuum fraction Ft, in the
//      wall-energy factor F gamma_w - S_c and in the collision sum S_c (default, the
//      published runs)
//   1  the same sums at run time with the mean Ft (reproduces 0, check only)
//   2  as 1, lagged one step (size of the lag, check only)
//   3  run time with the false-vacuum fraction of the history being evolved,
//      F = F_S F_W of the ball, lagged one step (recommended)
// With 0 the late sources are the same in every history and miss the part that follows
// the history's own false vacuum, which narrows the distribution of delta^(C) and lowers
// its tail at finite J. With 3, J = 1000 matches tracking every bubble.
int g_latehist = getenv("PTL_LATEHIST") ? atoi(getenv("PTL_LATEHIST")) : 0;
std::vector<double> g_GA3;                                  // Gamma(t) a(t)^3 on the grid, set by main
const std::vector<std::vector<double> >* g_Ftbg = nullptr;  // mean false-vacuum fraction, set by main

struct LateHist {
    int jt0 = -1, jt_end = -1, rec_cut = -1;
    bool init = false;
    std::vector<double> Srem, Srec;
};

static inline double late_F(int mode, const std::vector<double>& Fh, int m) {
    return (mode == 3) ? Fh[m] : (*g_Ftbg)[m][1];
}

// late sources at step jt, same expressions and summation order as the *_term_fun tables
static void late_hist_sources(LateHist& L, int jt, const double k,
                              std::vector<std::vector<double> >& taut, std::vector<std::vector<double> >& at,
                              std::vector<std::vector<double> >& Ht, std::vector<std::vector<double> >& gamma_w_vec,
                              const std::vector<double>& Fh,
                              double& lb, double& lLPi, double& lv, double& lPi) {
    lb = 0.; lLPi = 0.; lv = 0.; lPi = 0.;
    const int mode = g_latehist;
    const int jt0 = L.jt0;
    if (jt <= jt0) { return; }
    const int lag = (mode >= 2) ? 1 : 0;
    if (!L.init) {
        L.Srem.assign(jt0, 0.);
        for (int jt_n = 0; jt_n < jt0; jt_n++) {
            std::vector<double> gc = gamma_c_at_t(jt0, jt_n, taut, at, Ht, gamma_w_vec);
            double S_c = 0.;
            for (int i0 = 0; i0 < (int)gc.size(); i0++) {
                const int m = jt_n + i0 + 1;
                S_c += gc[i0] * (late_F(mode, Fh, m) - late_F(mode, Fh, m - 1));
            }
            L.Srem[jt_n] = S_c;
        }
        L.rec_cut = (int)taut.size();
        for (int jt_n = jt0; jt_n < (int)taut.size(); jt_n++) { if (gamma_w_vec[jt_n].empty()) { L.rec_cut = jt_n; break; } }
        L.Srec.assign(L.jt_end - jt0 + 2, 0.);
        L.init = true;
    }
    const int m = jt - lag;
    const double Fcur = late_F(mode, Fh, m);
    const double dFcur = (lag && m <= jt0) ? 0. : (late_F(mode, Fh, m) - late_F(mode, Fh, m - 1));
    const double dt = taut[1][0] - taut[0][0];
    const double dR = taut[jt][1] - taut[jt - 1][1];
    const double Rtt0 = radius(taut[jt][1], taut[jt0][1]);
    double energy_sum;
    for (int jt_n = 0; jt_n < jt0; jt_n++) {
        const double GA3n = g_GA3[jt_n];
        const double Rt0tn = radius(taut[jt0][1], taut[jt_n][1]);
        const double Rttn = radius(taut[jt][1], taut[jt_n][1]);
        double& S_c = L.Srem[jt_n];
#ifdef SCEN_A
        S_c -= dR * (2. * S_c / Rttn) * (1 + 3 * Rttn * at[jt][1] * Ht[jt][1] / 2);
#endif
        if (Fcur > 1e-10 && (jt - jt_n) < (int)gamma_w_vec[jt_n].size()) {
            S_c += gamma_w_vec[jt_n][jt - jt_n] * dFcur;
        }
#ifdef SCEN_A
        energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Fcur * gamma_w_vec[jt_n][jt - jt_n] : 0.) - S_c;
#else
        energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Fcur * gamma_w_vec[jt_n][jt - jt_n] : 0.);
#endif
        if (Rtt0 <= 2. / k) {
            lb += 3 * PI * pow(k, 3.0) / (4 * pow(at[jt][1], 2.0)) * Rtt0 * (2. / k - Rtt0) * dt * (Rttn + Rt0tn) * (2. / k + Rttn + Rt0tn) * GA3n * energy_sum;
        }
        if (Rtt0 <= 2 / k) {
            lLPi += 3 * PI * pow(k, 3.0) / (4 * pow(at[jt][1], 1.0)) * GA3n * (1. / Rttn) * (1./6.) * Rtt0 * Rtt0 * dt * pow(Rttn + Rt0tn, 2.0) * (6. * pow(k, -2.0) + 6. * Rt0tn / k - Rtt0 * (Rttn + Rt0tn)) * energy_sum;
        }
        else {
            lLPi += 4. * PI / (at[jt][1] * Rttn) * pow(Rt0tn + 1. / k, 3.0) * dt * GA3n * energy_sum;
        }
        if (Rtt0 <= 2 / k) {
            lv -= PI * k / (24 * at[jt][1]) * pow(Rtt0, 3.0) * ( (3. * Rttn + Rt0tn) * (6. + k * Rt0tn * (6. + k * Rt0tn)) - (Rttn + 3. * Rt0tn) * k * k * Rttn * Rttn ) * dt * GA3n * energy_sum;
        }
        else {
            lv -= 4. * PI / (3. * at[jt][1]) * (pow(Rttn, 3.0) - pow(Rt0tn + 1. / k, 3.0)) * dt * GA3n * energy_sum;
        }
        if (Rtt0 <= 2 / k) {
            lPi += PI * k / (960 * at[jt][1]) * pow(Rtt0, 4.0) * (24. * (1. + k * Rt0tn) * (5. * Rttn + 4. * Rt0tn + Rt0tn * Rt0tn / Rttn) - k * k * (Rttn + Rt0tn) * (5. * Rttn * Rttn + 15. * Rttn * Rt0tn - 25. * Rt0tn * Rt0tn + 3. * pow(Rt0tn, 3.0) / Rttn) - 2. * k * k * pow(Rt0tn, 3.0) * (5. * Rttn - 3. * Rt0tn) / Rttn) * dt * GA3n * energy_sum;
        }
        else {
            const double dstar = Rt0tn + 1. / k;
            lPi += 2. * PI / (15. * at[jt][1] * Rttn) * (2. * pow(Rttn, 5.0) - pow(dstar, 3.0) * (5. * Rttn * Rttn - 3. * dstar * dstar - 3. / (k * k))) * dt * GA3n * energy_sum;
        }
    }
    const int jn_hi = std::min(jt - 1, L.rec_cut - 1);
    for (int jt_n = jt0; jt_n <= jn_hi; jt_n++) {
        const double GA3n = g_GA3[jt_n];
        const double Rttn = radius(taut[jt][1], taut[jt_n][1]);
        double& S_c = L.Srec[jt_n - jt0];
#ifdef SCEN_A
        S_c -= dR * (2. * S_c / Rttn) * (1 + 3 * Rttn * at[jt][1] * Ht[jt][1] / 2);
#endif
        if (Fcur > 1e-10 && (jt - jt_n) < (int)gamma_w_vec[jt_n].size()) {
            S_c += gamma_w_vec[jt_n][jt - jt_n] * dFcur;
        }
#ifdef SCEN_A
        energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Fcur * gamma_w_vec[jt_n][jt - jt_n] : 0.) - S_c;
#else
        energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Fcur * gamma_w_vec[jt_n][jt - jt_n] : 0.);
#endif
        lv -= 4. * PI / (3. * at[jt][1]) * pow(Rttn, 3.0) * dt * GA3n * energy_sum;
        lPi += 4. * PI / (15. * at[jt][1]) * pow(Rttn, 4.0) * dt * GA3n * energy_sum;
    }
}

// number of explicitly treated bubbles at the end of the last evolution run on
// this thread (diagnostic, per-rung mean printed by the driver)
thread_local int g_tl_jb_end = 0;

// evolution of the Universe on average, returns {kmax,tkmax}
vector<double> averageevolution(function<double(double)> Gamma, const double tmin, const int jtmax, const double dt, vector<vector<double> > &Ft, vector<vector<double> > &taut, vector<vector<double> > &ttau, vector<vector<double> > &at, vector<vector<double> > &Ht, vector<vector<double> > &rhoRt, vector<vector<double> > &rhoVt) {
    
    // initial state in vacuum dominance:
    double H = 1.0;
    double t = tmin, a = exp(H*tmin), tau = (1.0 - exp(-H*tmin))/H;
    double rhoR = 0.0001*3.0*pow(H,2.0)/(8.0*PI);
    double rhoV0 = 3.0*pow(H,2.0)/(8.0*PI) - rhoR; // G -> 1
    double F = 1.0, F0 = 1.0;
    vector<double> tmp(2);
    double Nt, kmax = 0.0, tkmax;
    double M0 = 0., M1 = 0., M2 = 0., M3 = 0.; int jlast = 0; bool Fdead = false;
    
    for (int jt = 0; jt < jtmax; jt++) {
        tmp[0] = t;
        tmp[1] = F;
        Ft.push_back(tmp);
        tmp[1] = H;
        Ht.push_back(tmp);
        tmp[1] = a;
        at.push_back(tmp);
        tmp[1] = tau;
        taut.push_back(tmp);

        ttau.emplace_back(tmp.rbegin(), tmp.rend());
        
        tmp[1] = rhoR;
        rhoRt.push_back(tmp);
        tmp[1] = rhoV0*F;
        rhoVt.push_back(tmp);
        
        // compute the Hubble rate, scale factor and conformal time
        H = sqrt(8.0*PI*(rhoV0*F + rhoR)/3.0);
        a += H*a*dt;
        tau += dt/a;
        
        if (a*H > kmax) {
            kmax = a*H;
            tkmax = t;
        }
        
        // update the false vacuum fraction: (tau - tau_j)^3 expanded in moments, O(1) per step
        F0 = F;
        if (!Fdead) {
            while (jlast < (int)taut.size()) {
                double gj = Gamma(taut[jlast][0]) * pow(at[jlast][1], 3.0);
                double tj = taut[jlast][1];
                M0 += gj; M1 += gj * tj; M2 += gj * tj * tj; M3 += gj * tj * tj * tj;
                jlast++;
            }
            Nt = 4.0 * PI / 3.0 * dt * (((M0 * tau - 3.0 * M1) * tau + 3.0 * M2) * tau - M3);
            if (Nt > 700.) { Fdead = true; }
            F = exp(-Nt);
        }
        else { F = 0.; }
        
        // update the radiation energy density
        rhoR += -rhoV0*(F-F0) - 4.0*H*rhoR*dt;
        
        t += dt;
    }
    
    tmp[0] = kmax;
    tmp[1] = tkmax;
    
    return tmp;
}

// computation in the Newtonian gauge, with the correction to the bubble radius only
void rhoevolutionNG_new(vector<vector<double> >& F, vector<vector<double> >& deltaC, vector<vector<double> >& deltaN, vector<vector<double> >& phiN, vector<vector<double> >& psiN, vector<vector<double> >& vN, vector<vector<double> >& Boundary, vector<vector<double> >& R, vector<vector<double> >& Pi, vector<vector<double> >& Lapl_Pi, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& rhoVt, vector<vector<double> >& FW, vector<vector<double> >& N, vector<vector<double> >& vbkgt, vector<vector<double> >& Pibkgt, vector<vector<vector<double> > >& pd, double k, int J, int jdmax, rgen& mt, vector<vector<double> >& gamma_w_vec, vector<vector<double> >& boundaryJ, vector<vector<double> >& LaplPiJ, vector<vector<double> >& vJ, vector<vector<double> >& PiJ, std::vector<std::vector<double>>* histout, std::vector<std::vector<double>>* histin) {

    const double dt = at[1][0] - at[0][0];
    double rhoV0 = rhoVt[0][1];
    const double rhoVcut = 1e-10 * rhoV0; // once the false vacuum is numerically gone, nucleation and collision bookkeeping switch off

    double t = Ht[0][0];
    vector<double> tmp(2);
    vector<double> tmpFnotj(2); //[F, dF]
    tmp[0] = t;
    tmp[1] = 1.0;
    F.push_back(tmp);

    tmp[1] = 0.0;
    deltaN.push_back(tmp);
    phiN.push_back(tmp);
    psiN.push_back(tmp);
    vN.push_back(tmp);
    R.push_back(tmp);
    Boundary.push_back(tmp);

    Pi.push_back(tmp);
    Lapl_Pi.push_back(tmp);


    deltaC.push_back(tmp);


    double deltarhoV = 0.0, deltarhoR = 0.0, deltarho = 0.0, deltaP = 0.0, Phi = 0.0, Psi = 0.0, Pi_s = 0.0, LaplPi = 0.0;
    double v_temp, Pi_temp, LaplPi_temp;
    double deltarho_C = 0; // delta in comoving gauge, computed with new method
    double Pi_s_full = 0., LaplPi_full = 0., rho_w = 0., siggam_v, A_in, R_nw;
    double q_dyn = 0., flux_f = 0.; // dynamical total momentum and plasma flux
    double tau, H, a, FS, rhoV, rhoVb, rhoRb, rho, P, deltarhoV0, dPsi, boundary, boundary_temp, Fnotj0, v;
    // PTL_LATEHIST: state of the run-time late sources and this history's false-vacuum fraction
    LateHist LH;
    LH.jt0 = split_index(N, J + 1);   // the tables are built with J + 1, see build_prep
    LH.jt_end = (g_jt_stop > 0) ? std::min(g_jt_stop, (int)at.size() - 1) : (int)at.size() - 1;
    std::vector<double> Fh(g_latehist ? at.size() : 0, 1.0);
    double dR, R_n, dA;
    int Nbubbles; // in case we nucleate >1 bubble at a single timestep
    vector<double> tauj, dj, rj;
    vector<int> jtn; // iterators for nucleation times
    vector<double> Sfrag(J, 0.); // collision-weighted fragment sum per bubble
    // CONV_TEST PATCH: flat rows, and ONE shared history for every bubble not yet
    // inserted. For any j >= jb, F^{neq j} = prod_{i<jb}(1-Vfrac_i) * FW is the
    // same number for all such j (i never equals j), so the original code was
    // storing J-jb identical copies and recomputing the same product J-jb times.
    // A bubble receives its own copy of the shared history at insertion, which is
    // exactly what the original held for it at that moment. For inserted bubbles
    // F^{neq j} is formed from prefix/suffix products: O(jb) per step instead of
    // O(J*jb). Identical up to floating-point association.
    typedef std::array<double, 2> Row;
    vector<vector<Row> > dFnotj(J); // [F^{neq j}, dF^{neq j}] per inserted bubble
    vector<Row> dFshared;           // the common history of all not-yet-inserted bubbles
    vector<double> wv, pre, suf;    // per-step 1-Vfrac, prefix and suffix products
    int jt_freeze = (int)at.size();  // first step at which no rows are stored any more (jb > 0)
    for (int j0 = 1; j0 < (int)at.size(); j0++) { if (rhoVt[j0][1] <= rhoVcut) { jt_freeze = j0; break; } }
    auto take_shared = [&](int jnew) { // bubble jnew is being inserted now
        dFnotj[jnew].reserve(std::max(dFshared.size(), (size_t)jt_freeze) + 2);
        dFnotj[jnew].assign(dFshared.begin(), dFshared.end());
    };

    // initialize this guy manually, bc the loop starts at jt = 1 (not jt = 0)
    tmpFnotj[0] = 1;
    tmpFnotj[1] = 0.;
    dFshared.reserve(at.size());
    dFshared.push_back(Row{1., 0.});


    //ofstream outfile, outfileBub;
    //outfile.open("boundary_full_5.000_gammaperbeta_0.000_13.dat");
   // outfileBub.open("bubbles_5.000_gammaperbeta_0.000_13.dat");

    int jb = 0;
    size_t hist_ptr = 0;
    // precompute per-history-bubble sphere-entry timestep for THIS k (histin replay path).
    // history stores {eta_nuc, d}: the physical nucleation conformal time (L-independent) and distance.
    // the sphere-entry time is DERIVED per L: eta_entry = eta_nuc + max(0, d - 1/k).
    std::vector<int> jt_entry_hist, hist_order;
    if (histin != nullptr) {
        const int Nh = (int)histin->size();
        const int jt_never = (int)at.size(); // sentinel: bubble never enters the sphere within the grid
        const double tau_end = taut[at.size() - 1][1];
        jt_entry_hist.assign(Nh, jt_never);
        for (int i = 0; i < Nh; i++) {
            double eta_entry = (*histin)[i][0] + max(0., (*histin)[i][1] - 1. / k);
            if (eta_entry <= tau_end) { jt_entry_hist[i] = finditerG(eta_entry, taut); }
        }
        hist_order.resize(Nh);
        for (int i = 0; i < Nh; i++) { hist_order[i] = i; }
        std::stable_sort(hist_order.begin(), hist_order.end(), [&](int a2, int b2) { return jt_entry_hist[a2] < jt_entry_hist[b2]; });
    }
    for (int jt = 1; jt < at.size(); jt++) { // changed starting point from 0 to 1, because vector size mismatch and 2 values for the 0th element otherwise
        t = taut[jt][0];
        // EARLY STOP (patch_es2.py). Past this scale's own read time the
        // result is never used: skip the body and pad with NaN. Row counts are
        // preserved so the (L,t) output stays RECTANGULAR; NaN rather than a
        // carried-forward value so a stray read past t_L is loud, not plausible.
        if (g_jt_stop > 0 && jt > g_jt_stop) {
            tmp[0] = t; tmp[1] = std::numeric_limits<double>::quiet_NaN();
            F.push_back(tmp);        deltaN.push_back(tmp);  phiN.push_back(tmp);
            psiN.push_back(tmp);     vN.push_back(tmp);      R.push_back(tmp);
            Boundary.push_back(tmp); Pi.push_back(tmp);      Lapl_Pi.push_back(tmp);
            deltaC.push_back(tmp);
            continue;
        }
        tau = taut[jt][1];
        H = Ht[jt][1];
        a = at[jt][1];

        double lh_b = 0., lh_LPi = 0., lh_v = 0., lh_Pi = 0.; // PTL_LATEHIST
        if (g_latehist) { late_hist_sources(LH, jt, k, taut, at, Ht, gamma_w_vec, Fh, lh_b, lh_LPi, lh_v, lh_Pi); }
        boundary = g_latehist ? lh_b : boundaryJ[jt][1]; // add the contribution from j>j_c bubbles

        Pi_s = -Pibkgt[jt][1]; // add the constant term in the anisotropic stress scalar potential
        Pi_s += g_latehist ? lh_Pi : PiJ[jt][1]; // add the contribution from j>j_c bubbles <- switched off, bc sth is wrong
        LaplPi = g_latehist ? lh_LPi : LaplPiJ[jt][1]; // add the contribution from j>j_c bubbles

        // (rho + P)v
        v = -vbkgt[jt][1]; // add the constant term in the scalar velocity potential
        v += g_latehist ? lh_v : vJ[jt][1]; // add the contribution from j>j_c bubbles <- switched off, bc sth is wrong

        //cout << t << "   " << jb << endl;

        // background quantities
        rhoVb = rhoVt[jt][1];
        rhoRb = rhoRt[jt][1];
        rho = rhoRb + rhoVb;
        P = rhoRb / 3.0 - rhoVb;

        // compute \dot F_k^{\neq j}(t) * dt
        if (jb == 0) {
            dFshared.push_back(Row{1., 0.}); // no inserted bubbles yet: only the shared history exists
        }
        else if (rhoVt[jt][1] <= rhoVcut) { // false vacuum gone: F frozen, dF = 0, no rows stored
        }
        else {
            // CONV_TEST PATCH: prefix/suffix products of w_i = 1 - Vfrac_i (same
            // factors, same rj/dj values as the original double loop)
            wv.resize(jb); pre.resize(jb + 1); suf.resize(jb + 1);
            for (int i = 0; i < jb; i++) { wv[i] = 1. - Vfrac(rj[i], dj[i], k); }
            pre[0] = 1.;
            for (int i = 0; i < jb; i++) { pre[i + 1] = pre[i] * wv[i]; }
            suf[jb] = 1.;
            for (int i = jb - 1; i >= 0; i--) { suf[i] = suf[i + 1] * wv[i]; }
            for (int j = 0; j < jb; j++) {
                Fnotj0 = dFnotj[j].back()[0];
                double Fj = pre[j] * suf[j + 1];
                Fj *= FW[jt][1]; // include the influence of late bubbles
                dFnotj[j].push_back(Row{Fj, Fj - Fnotj0});
            }
            {   // every not-yet-inserted bubble: product over ALL i < jb (bit-identical order)
                Fnotj0 = dFshared.back()[0];
                double Fs = pre[jb];
                Fs *= FW[jt][1];
                dFshared.push_back(Row{Fs, Fs - Fnotj0});
            }
        }

        // evolve the collision-weighted fragment sums
        for (int j = 0; j < jb; j++) {
            dR = taut[jt][1] - taut[jt - 1][1];
            R_n = taut[jt][1] - taut[jtn[j]][1];
            Sfrag[j] -= dR * (Sfrag[j] / R_n) * (2. + 3. * R_n * at[jt][1] * Ht[jt][1]);
            if (rhoVt[jt][1] > rhoVcut) { Sfrag[j] += dFnotj[j][jt][1] * gamma_w_vec[jtn[j]][jt - jtn[j]]; }
        }

        //cout << "boundary start\n";

        // compute the boundary term - we can do it now cause bubble nucleating at jt wouldn't influence it anyway
        for (int j = 0; j < jb; j++) {
            dA = dArea(rj[j], dj[j], k);
            //cout << "dA = " <<  dA << endl;
            if (dA != 0.) {
                // compute the average sigma*gamma[j]
#ifdef SCEN_A
                boundary_temp = ((jt - jtn[j]) < (int)gamma_w_vec[jtn[j]].size() && jt < (int)dFnotj[j].size() ? dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]] : 0.) - Sfrag[j];
#else
                boundary_temp = ((jt - jtn[j]) < (int)gamma_w_vec[jtn[j]].size() && jt < (int)dFnotj[j].size() ? dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]] : 0.);
#endif
                // and multiply it properly to get the boundary term
                boundary_temp *= dA * pow(a, -2.0);
                //cout << "boundary = " << boundary_temp << endl;
            }
            else {
                boundary_temp = 0;
            }
            boundary += boundary_temp;
        }

        //cout << "boundary end\n";

        //outfile << t << "   " << boundary;

        //cout << "Anisotropic stress start\n";

        // compute Pi and Lapl_Pi
        for (int j = 0; j < jb; j++) {
            R_n = rj[j] + max(0., dj[j] - 1. / k); // actual radius of the bubble
            if (dj[j] <= 1.0 / k - R_n) { // bubble fully inside the patch
                // compute the average sigma*gamma[j]
#ifdef SCEN_A
                Pi_temp = ((jt - jtn[j]) < (int)gamma_w_vec[jtn[j]].size() && jt < (int)dFnotj[j].size() ? dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]] : 0.) - Sfrag[j];
#else
                Pi_temp = ((jt - jtn[j]) < (int)gamma_w_vec[jtn[j]].size() && jt < (int)dFnotj[j].size() ? dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]] : 0.);
#endif
                // and multiply it properly to get the anisotropic stress
                Pi_temp *= pow(R_n, 4.0) * pow(k, 3.0) * pow(a, -1.0) / 5.;
                LaplPi_temp = 0.;
            }
            else if (dj[j] < R_n - 1.0 / k) { // bubble fully enclosing the patch
#ifdef SCEN_A
                Pi_temp = ((jt - jtn[j]) < (int)gamma_w_vec[jtn[j]].size() && jt < (int)dFnotj[j].size() ? dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]] : 0.) - Sfrag[j];
#else
                Pi_temp = ((jt - jtn[j]) < (int)gamma_w_vec[jtn[j]].size() && jt < (int)dFnotj[j].size() ? dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]] : 0.);
#endif
                LaplPi_temp = Pi_temp;
                Pi_temp *= (5. * pow(R_n, 2.0) - 3. * pow(k, -2.0) - 5 * pow(dj[j], 2.0)) / (10. * R_n * a);
                LaplPi_temp *= -3.0 * pow(a * R_n, -1.0);
            }
            else if (dj[j] >= abs(1.0 / k - R_n) && dj[j] <= R_n + 1.0 / k) { // bubble crossing the surface of the patch
#ifdef SCEN_A
                Pi_temp = ((jt - jtn[j]) < (int)gamma_w_vec[jtn[j]].size() && jt < (int)dFnotj[j].size() ? dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]] : 0.) - Sfrag[j];
#else
                Pi_temp = ((jt - jtn[j]) < (int)gamma_w_vec[jtn[j]].size() && jt < (int)dFnotj[j].size() ? dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]] : 0.);
#endif
                LaplPi_temp = Pi_temp;
                Pi_temp *= (pow(dj[j], 3.0) + 5. * pow(1./k - R_n, 3.0) + 3. * pow(dj[j], 2.0) * (1./k + R_n) - dj[j] * (9. * pow(k, -2.0) - 12. * R_n / k - pow(R_n, 2.0))) * pow(1. / k + R_n - dj[j], 3.0) * pow(k, 3.0) / (160. * a * dj[j] * R_n);
                LaplPi_temp *= 3. * pow(k, 3.0) * (4. * pow(1./k - dj[j], 2.0) * pow(k, -2.0) - pow(pow(k, -2.0) + pow(R_n, 2.0) - pow(dj[j], 2.0), 2.0)) / (16. * a * R_n * dj[j]);
            }
            else { // bubble fully outside the patch, should always be false
                Pi_temp = 0.;
                LaplPi_temp = 0.;
                ; // outside the patch: no contribution
            }
            //cout << "Pi_temp = " << Pi_temp << ", LaplPi_temp = " << LaplPi_temp << endl;
            Pi_s += Pi_temp;
            LaplPi += LaplPi_temp;
        }

        //cout << "Anisotropic stress end\n";

        // compute v
        rho_w = 0.;
        for (int j = 0; j < jb; j++) {
#ifdef SCEN_A
            v_temp = ((jt - jtn[j]) < (int)gamma_w_vec[jtn[j]].size() && jt < (int)dFnotj[j].size() ? dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]] : 0.) - Sfrag[j];
#else
            v_temp = ((jt - jtn[j]) < (int)gamma_w_vec[jtn[j]].size() && jt < (int)dFnotj[j].size() ? dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]] : 0.);
#endif
            siggam_v = v_temp; // collision-averaged sigma*gamma of bubble j (code units, ~ a*sigma*gamma)
            v_temp *= -Vfrac(rj[j], dj[j], k) * pow(a, -1.0); // corrected power of a
            v += v_temp;

            // wall energy density inside the patch: sigma*gamma * (wall area inside) / (a^2 * V_k)
            R_nw = rj[j] + max(0., dj[j] - 1. / k);
            if (R_nw > 0.) {
                if (dj[j] + R_nw <= 1. / k) { A_in = 4. * PI * R_nw * R_nw; }
                else if (dj[j] >= 1. / k + R_nw || R_nw >= dj[j] + 1. / k) { A_in = 0.; }
                else { A_in = PI * R_nw * (pow(1. / k, 2.0) - pow(dj[j] - R_nw, 2.0)) / dj[j]; }
            }
            else { A_in = 0.; }
            rho_w += siggam_v * A_in / (a * a) / (4. * PI / (3. * k * k * k));
        }

        // --- bubble insertion: from a fixed history (histin) or by random sampling ---
        // add_bubble: used ONLY by the random-sampling paths (histout / normal). It inserts a
        // freshly nucleated/entering bubble at the current timestep jt and, if recording, stores
        // the L-INDEPENDENT physical nucleation time eta_nuc = taut[jt] - max(0, d - 1/k).
        auto add_bubble = [&](double dval) {
            take_shared(jb); // CONV_TEST PATCH: this bubble's own F^{neq j} history starts as the shared one
            tauj.push_back(taut[jt][1]);
            dj.push_back(dval);
            rj.push_back(0.0);
            if (dj[jb] <= 1. / k) { // inside
                jtn.push_back(jt);
            }
            else { // outside
                jtn.push_back(finditerG(tauj[jb] - dj[jb] + 1. / k, taut));
                if (jtn[jb] == jt) { jtn[jb] -= 1; }
                vector<double> gc0 = gamma_c_at_t(jt, jtn[jb], taut, at, Ht, gamma_w_vec);
                Sfrag[jb] = 0.;
                for (int jc = 0; jc < (int)gc0.size(); jc++) { Sfrag[jb] += dFnotj[jb][jc + jtn[jb] + 1][1] * gc0[jc]; }
            }
            if (histout != nullptr) {
                double eta_nuc = taut[jt][1] - max(0., dval - 1. / k); // physical nucleation conformal time (L-independent)
                histout->push_back(std::vector<double>{ eta_nuc, dval });
            }
            jb++;
        };
        if (jb >= J && g_jb_capped_at < 0) { // diagnostic only, PTL_NW=1
            g_jb_capped_at = jt;
            // with the aligned split, J is a CAPACITY and the time cap is what
            // should stop nucleation. Hitting J before the split time means the
            // capacity was too small and the run is still truncated.
            if (g_jt_split >= 0 && jt < g_jt_split && rhoVt[jt][1] > rhoVcut) { g_jb_capacity_hit = 1; }
        }
        if (histin != nullptr) {
            // replay the fixed history: for each stored bubble (eta_nuc, d), sphere-entry into radius
            // 1/k happens at eta_entry = eta_nuc + max(0, d - 1/k); insert it at the derived timestep.
            // jtn is the PHYSICAL nucleation index (NEVER recomputed from the new L); rj carries the
            // sub-timestep offset so R_n = rj + max(0,d-1/k) = radius(taut[jt], eta_nuc) at insertion.
            // CONV_TEST PATCH: with g_jcut and an aligned split, stop at the first
            // catalogue bubble whose entry into THIS ball is at or after the split
            // (hist_order is sorted by entry step, so all later ones fail too).
            while (hist_ptr < hist_order.size() && jt_entry_hist[hist_order[hist_ptr]] <= jt && jb < J
                   && !(g_jcut && g_jt_split >= 0 && jt_entry_hist[hist_order[hist_ptr]] >= g_jt_split)) {
                const int hi = hist_order[hist_ptr];
                take_shared(jb); // CONV_TEST PATCH
                const double eta_nuc = (*histin)[hi][0];
                const double dval = (*histin)[hi][1];
                const double off = max(0., dval - 1. / k); // outside-offset for THIS sphere
                const int jtn_val = finditerG(eta_nuc, taut); // physical nucleation index (L-independent)
                tauj.push_back(eta_nuc);
                dj.push_back(dval);
                rj.push_back((taut[jt][1] - eta_nuc) - off); // R_n = rj + off = taut[jt] - eta_nuc (sub-timestep exact)
                jtn.push_back(jtn_val);
                Sfrag[jb] = 0.;
                const int gsz = (int)gamma_w_vec[jtn_val].size();
                const int dfsz = (int)dFnotj[jb].size(); // dFnotj (the F^{neq j} history) freezes at the end of the transition
                if (gsz > 0 && jt > jtn_val) { // collision fragments only exist over the tabulated wall window
                    int jtcap = (jt - jtn_val > gsz - 1) ? (jtn_val + gsz - 1) : jt;
                    if (jtcap > dfsz - 1) { jtcap = dfsz - 1; } // clamp to where dFnotj exists (late entries lie past the frozen tail)
                    if (jtcap > jtn_val) {
                        vector<double> gc0 = gamma_c_at_t(jtcap, jtn_val, taut, at, Ht, gamma_w_vec);
                        for (int jc = 0; jc < (int)gc0.size(); jc++) {
                            const int idx = jc + jtn_val + 1;
                            if (idx < dfsz) { Sfrag[jb] += dFnotj[jb][idx][1] * gc0[jc]; }
                        }
                    }
                }
                jb++;
                hist_ptr++;
            }
        }
        else if (rhoVt[jt][1] > rhoVcut && jb < J && (g_jt_split < 0 || jt < g_jt_split) && dt * (N[jt][2] + N[jt - 1][2]) / 2.0 < 0.1) {
            if (dt * (N[jt][2] + N[jt - 1][2]) / 2.0 > randomreal(0.0, 1.0, mt)) {
                add_bubble(findrootG(randomreal(0.0, pd[jt][jdmax - 1][1], mt), 0.0000001, pd[jt]));
            }
        }
        else if (rhoVt[jt][1] > rhoVcut && jb < J && (g_jt_split < 0 || jt < g_jt_split)) {
            poisson_distribution<int> poisson(dt * (N[jt][2] + N[jt - 1][2]) / 2.0);
            Nbubbles = poisson(mt);
            for (int j = 0; j < Nbubbles; j++) {
                if (jb < J) { add_bubble(findrootG(randomreal(0.0, pd[jt][jdmax - 1][1], mt), 0.0000001, pd[jt])); }
            }
        }

        // scenario B: anisotropic stress of the uncollided walls kept active
        Pi_s_full = Pi_s;
        LaplPi_full = LaplPi;

        // compute the false vacuum fraction
        FS = 1.0;
        for (int j = 0; j < jb; j++) {
            // rj[j] += sqrt(abs(1.0 + 2. * Psi + 2. * Phi)) * dt / a; // this is the part which simply breaks down when Phi or Psi gets too large. There is nothing we can do about that, it just can happen, although it shouldn't modify the tails of delta_C distribution
            // rj[j] += (1.0 + Phi + Psi) * dt / a;
            rj[j] += dt / a;
            FS *= 1.0 - Vfrac(rj[j], dj[j], k);
        }
        rhoV = rhoV0 * FS * FW[jt][1];
        if (g_latehist) { Fh[jt] = FS * FW[jt][1]; } // PTL_LATEHIST

        deltarhoV0 = deltarhoV; // in previous timestep
        deltarhoV = rhoV - rhoVb;

        // scenario B: total momentum dynamical; plasma = q_dyn - v carries a fluid flux
        dPsi = dt * (-H * Phi - 4 * PI * a * q_dyn);

#ifndef SCEN_A
        flux_f = k * k * (q_dyn - v) / a; // -Lapl(q_plasma)/a with Lapl -> -k^2
#endif

#ifdef SCEN_A
        deltarhoR += -(deltarhoV - deltarhoV0) + 3.0 * (rho + P) * dPsi + (boundary - 3 * H * (deltarho + deltaP)) * dt;
#else
        deltarhoR += -(deltarhoV - deltarhoV0) + 3.0 * (rho + P) * dPsi + (boundary + flux_f - 3 * H * (deltarho + deltaP)) * dt;
#endif

        q_dyn += dt * (-4.0 * H * q_dyn - ((rho + P) * Phi + deltaP + (2. / 3.) * LaplPi) / a);

        Psi += dPsi;

        Phi = Psi - 8 * PI * a * a * Pi_s;

        // delta_C in a smart way incorporating the anisotropic stress
#ifdef SCEN_A
        deltarho_C += (boundary + 2. * H * LaplPi - 3. * H * deltarho_C) * dt;
#else
        deltarho_C += (boundary + flux_f + 2. * H * LaplPi - 3. * H * deltarho_C) * dt;
#endif

        if (abs(Phi + Psi) >= 1) {
            //cout << "t = " << t << ", Phi = " << Phi << ", Psi = " << Psi << ", DeltaC = " << deltarho_C << endl;
        }

        deltarho = deltarhoR + deltarhoV;
        deltaP = deltarhoR / 3.0 - deltarhoV;


        tmp[0] = t;
        tmp[1] = rhoV / rhoV0;
        F.push_back(tmp);

        //outfile << "   " << rhoV / rhoV0 << endl;

        tmp[1] = deltarho / rho;
        deltaN.push_back(tmp);

        tmp[1] = Phi;
        phiN.push_back(tmp);

        tmp[1] = Psi;
        psiN.push_back(tmp);

        tmp[1] = q_dyn;
        vN.push_back(tmp);

        tmp[1] = Psi - a * H * q_dyn / (rho + P); // comoving curvature with the dynamical momentum
        R.push_back(tmp);

        tmp[1] = boundary;
        Boundary.push_back(tmp);


        tmp[1] = Pi_s_full;
        Pi.push_back(tmp);

        tmp[1] = LaplPi_full;
        Lapl_Pi.push_back(tmp);


        tmp[1] = deltarho_C / rho;
        deltaC.push_back(tmp);

    }
    g_jb_end = jb;
    g_tl_jb_end = jb; // CONV_TEST PATCH: thread-local copy, safe with many workers
    //outfile.close();
    //outfileBub.close();
}

#if 0 // dead evolution variants disabled after the gamma-table flattening

// computation in the Newtonian gauge, no metric corrections included
void rhoevolutionNG_new0(vector<vector<double> >& F, vector<vector<double> >& deltaC, vector<vector<double> >& deltaN, vector<vector<double> >& phiN, vector<vector<double> >& psiN, vector<vector<double> >& vN, vector<vector<double> >& Boundary, vector<vector<double> >& R, vector<vector<double> >& Pi, vector<vector<double> >& Lapl_Pi, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& rhoVt, vector<vector<double> >& FW, vector<vector<double> >& N, vector<vector<double> >& vbkgt, vector<vector<double> >& Pibkgt, vector<vector<vector<double> > >& pd, double k, int J, int jdmax, rgen& mt, vector<vector<double> >& gamma_w_vec, vector<vector<double> >& boundaryJ, vector<vector<double> >& LaplPiJ, vector<vector<double> >& vJ, vector<vector<double> >& PiJ) {

    const double dt = at[1][0] - at[0][0];
    double rhoV0 = rhoVt[0][1];

    double t = Ht[0][0];
    vector<double> tmp(2);
    vector<double> tmpFnotj(2); //[F, dF]
    tmp[0] = t;
    tmp[1] = 1.0;
    F.push_back(tmp);

    tmp[1] = 0.0;
    deltaN.push_back(tmp);
    phiN.push_back(tmp);
    psiN.push_back(tmp);
    vN.push_back(tmp);
    R.push_back(tmp);
    Boundary.push_back(tmp);

    Pi.push_back(tmp);
    Lapl_Pi.push_back(tmp);


    deltaC.push_back(tmp);


    double deltarhoV = 0.0, deltarhoR = 0.0, deltarho = 0.0, deltaP = 0.0, Phi = 0.0, Psi = 0.0, Pi_s = 0.0, LaplPi = 0.0;
    double v_temp, Pi_temp, LaplPi_temp;
    double deltarho_C = 0; // delta in comoving gauge, computed with new method
    double tau, H, a, FS, rhoV, rhoVb, rhoRb, rho, P, deltarhoV0, dPsi, boundary, boundary_temp, Fnotj0, v;
    double dR, R_n, dA;
    int Nbubbles; // in case we nucleate >1 bubble at a single timestep
    vector<double> tauj, dj, rj;
    vector<int> jtn; // iterators for nucleation times
    vector<vector<double> > gamma_w_c(J); // we store Lorentz factor for all possible collision times, for all J bubbles we simulate - gamma[jb][jc][gamma(t, tc(jc), tn(jtn(jb))]
    // we iterate jc s.t jc = 0 corresponds to t = tn(jtn) + dt (first possible collision time for bubble nucleated at tn)
    vector<vector<vector<double> > > dFnotj(J); // change of volume fraction of all the bubbles other than jth, \dot F_k^{\neq j}(t) * dt - dFnotj[jb][F^{\neq j}, dF^{\neq j}]

    // initialize this guy manually, bc the loop starts at jt = 1 (not jt = 0)
    tmpFnotj[0] = 1;
    tmpFnotj[1] = 0.;
    for (int j = 0; j < J; j++) {
        dFnotj[j].reserve(at.size());
        dFnotj[j].emplace_back(tmpFnotj);
    }


    //ofstream outfile, outfileBub;
    //outfile.open("boundary_full_5.000_gammaperbeta_0.000_13.dat");
   // outfileBub.open("bubbles_5.000_gammaperbeta_0.000_13.dat");

    int jb = 0;
    for (int jt = 1; jt < at.size(); jt++) { // changed starting point from 0 to 1, because vector size mismatch and 2 values for the 0th element otherwise
        t = taut[jt][0];
        tau = taut[jt][1];
        H = Ht[jt][1];
        a = at[jt][1];

        boundary = boundaryJ[jt][1]; // add the contribution from j>j_c bubbles

        Pi_s = -Pibkgt[jt][1]; // add the constant term in the anisotropic stress scalar potential
        Pi_s += PiJ[jt][1]; // add the contribution from j>j_c bubbles <- switched off, bc sth is wrong
        LaplPi = LaplPiJ[jt][1]; // add the contribution from j>j_c bubbles

        // (rho + P)v
        v = -vbkgt[jt][1]; // add the constant term in the scalar velocity potential
        v += vJ[jt][1]; // add the contribution from j>j_c bubbles <- switched off, bc sth is wrong

        //cout << t << "   " << jb << endl;

        // background quantities
        rhoVb = rhoVt[jt][1];
        rhoRb = rhoRt[jt][1];
        rho = rhoRb + rhoVb;
        P = rhoRb / 3.0 - rhoVb;

        // compute \dot F_k^{\neq j}(t) * dt
        if (jb == 0) {
            tmpFnotj[0] = 1;
            tmpFnotj[1] = 0.;
            for (int j = 0; j < J; j++) {
                dFnotj[j].emplace_back(tmpFnotj);
            }
        }
        else {
            for (int j = 0; j < J; j++) {
                Fnotj0 = dFnotj[j].back()[0];
                tmpFnotj[0] = 1;
                for (int i = 0; i < jb; i++) { // compute F^{\neq j} sourced by bubbles in the simulation
                    if (i != j) {
                        tmpFnotj[0] *= 1. - Vfrac(rj[i], dj[i], k);
                    }
                }
                tmpFnotj[0] *= FW[jt][1]; // include the influence of late bubbles
                tmpFnotj[1] = tmpFnotj[0] - Fnotj0; //dF
                dFnotj[j].emplace_back(tmpFnotj);
            }
        }

        // compute the gamma factor for all the bubbles nucleated before jt
        for (int j = 0; j < jb; j++) {
            dR = taut[jt][1] - taut[jt - 1][1]; // we change dt to dR, solving for gamma(t(R))
            R_n = taut[jt][1] - taut[jtn[j]][1]; // radius of bubble nucleated at t_n at the 0th order in perturbations
            for (int jc = 0; jc < gamma_w_c[j].size(); jc++) { // evolve the Lorentz factor for the walls that has collided before jt
                gamma_w_c[j][jc] -= dR * (gamma_w_c[j][jc] / R_n) * (2. + 3. * R_n * at[jt][1] * Ht[jt][1]);
            }
            gamma_w_c[j].emplace_back(gamma_w_vec[jtn[j]][jt - jtn[j]]); // walls colliding precisely at jt
        }

        //cout << "boundary start\n";

        // compute the boundary term - we can do it now cause bubble nucleating at jt wouldn't influence it anyway
        for (int j = 0; j < jb; j++) {
            dA = dArea(rj[j], dj[j], k);
            //cout << "dA = " <<  dA << endl;
            if (dA != 0.) {
                // compute the average sigma*gamma[j]
                boundary_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                //cout << "boundary = " << boundary_temp << endl;
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    boundary_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) boundary_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                }
                // and multiply it properly to get the boundary term
                boundary_temp *= dA * pow(a, -2.0);
                //cout << "boundary = " << boundary_temp << endl;
            }
            else {
                boundary_temp = 0;
            }
            boundary += boundary_temp;
        }

        //cout << "boundary end\n";

        //outfile << t << "   " << boundary;

        //cout << "Anisotropic stress start\n";

        // compute Pi and Lapl_Pi
        for (int j = 0; j < jb; j++) {
            R_n = rj[j] + max(0., dj[j] - 1. / k); // actual radius of the bubble
            if (dj[j] <= 1.0 / k - R_n) { // bubble fully inside the patch
                // compute the average sigma*gamma[j]
                Pi_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                }
                // and multiply it properly to get the anisotropic stress
                Pi_temp *= pow(R_n, 4.0) * pow(k, 3.0) * pow(a, -1.0) / 5.;
                LaplPi_temp = 0.;
            }
            else if (dj[j] < R_n - 1.0 / k) { // bubble fully enclosing the patch
                Pi_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                LaplPi_temp = Pi_temp;
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                    LaplPi_temp = Pi_temp;
                }
                Pi_temp *= (5. * pow(R_n, 2.0) - 3. * pow(k, -2.0) - 5 * pow(dj[j], 2.0)) / (10. * R_n * a);
                LaplPi_temp *= -3.0 * pow(a * R_n, -1.0);
            }
            else if (dj[j] >= abs(1.0 / k - R_n) && dj[j] <= R_n + 1.0 / k) { // bubble crossing the surface of the patch
                Pi_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                LaplPi_temp = Pi_temp;
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                    LaplPi_temp = Pi_temp;
                }
                Pi_temp *= (pow(dj[j], 3.0) + 5. * pow(1. / k - R_n, 3.0) + 3. * pow(dj[j], 2.0) * (1. / k + R_n) - dj[j] * (9. * pow(k, -2.0) - 12. * R_n / k - pow(R_n, 2.0))) * pow(1. / k + R_n - dj[j], 3.0) * pow(k, 3.0) / (160. * a * dj[j] * R_n);
                LaplPi_temp *= 3. * pow(k, 3.0) * (4. * pow(1. / k - dj[j], 2.0) * pow(k, -2.0) - pow(pow(k, -2.0) + pow(R_n, 2.0) - pow(dj[j], 2.0), 2.0)) / (16. * a * R_n * dj[j]);
            }
            else { // bubble fully outside the patch, should always be false
                Pi_temp = 0.;
                LaplPi_temp = 0.;
                cout << "rj[j] = " << rj[j] << ", R_n = " << R_n << ", dj[j] = " << dj[j] << ", k^-1 = " << 1. / k << endl;
            }
            //cout << "Pi_temp = " << Pi_temp << ", LaplPi_temp = " << LaplPi_temp << endl;
            Pi_s += Pi_temp;
            LaplPi += LaplPi_temp;
        }

        //cout << "Anisotropic stress end\n";

        // compute v 
        for (int j = 0; j < jb; j++) {
            v_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
            //cout << "boundary = " << boundary_temp << endl;
            for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                v_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                // (scenario B: fragment removed) v_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
            }
            v_temp *= -Vfrac(rj[j], dj[j], k) / a;
            v += v_temp;
        }

        // try to generate a bubble
        if (jb < J && dt * (N[jt][2] + N[jt - 1][2]) / 2.0 < 0.1) { // simple method should be accurate when probability of nucleating more than 1 bubble at the single timestep is sufficiently low
            // if (jb < J && dt * N[jt][2] < 0.1) { // simple method should be accurate when probability of nucleating more than 1 bubble at the single timestep is sufficiently low
            if (dt * (N[jt][2] + N[jt - 1][2]) / 2.0 > randomreal(0.0, 1.0, mt)) {
                // if (dt * N[jt][2] > randomreal(0.0, 1.0, mt)) {
                    //cout << "Nucleating bubble\n";
                tauj.push_back(taut[jt][1]);
                dj.push_back(findrootG(randomreal(0.0, pd[jt][jdmax - 1][1], mt), 0.0000001, pd[jt]));
                rj.push_back(0.0); // bubble radius for bubbles inside, for bubbles outside radius = rj + dj - 1/k
                if (dj[jb] <= 1. / k) { // bubble nucleated inside
                    jtn.push_back(jt);
                }
                else { // bubble nucleated outside - in the approximation where perturbations does not influence its nucleation and growth before entering the patch
                    jtn.push_back(finditerG(tauj[jb] - dj[jb] + 1. / k, taut));
                    if (jtn[jb] == jt) { // if finditerG() screws things up
                        jtn[jb] -= 1;
                    }
                    gamma_w_c[jb].reserve(at.size() - jtn[jb] - 1); // reserve space for gamma_w_c, -1 because we forbid collision at nucleation time
                    gamma_w_c[jb] = gamma_c_at_t(jt, jtn[jb], taut, at, Ht, gamma_w_vec);
                }
                //outfileBub << jt << "   " << dj[jb] << endl;

                jb++;
            }
        }

        else if (jb < J) { // if dN is too large, we may nucleate more than 1 bubble
            poisson_distribution<int> poisson(dt * (N[jt][2] + N[jt - 1][2]) / 2.0);
            // poisson_distribution<int> poisson(dt* N[jt][2]);
            Nbubbles = poisson(mt);
            for (int j = 0; j < Nbubbles; j++) {
                if (jb < J) { // have to keep it like that for now
                    //cout << "Nucleating bubble\n";
                    tauj.push_back(taut[jt][1]);
                    dj.push_back(findrootG(randomreal(0.0, pd[jt][jdmax - 1][1], mt), 0.0000001, pd[jt]));
                    rj.push_back(0.0); // bubble radius for bubbles inside, for bubbles outside radius = rj + dj - 1/k
                    if (dj[jb] <= 1. / k) { // bubble nucleated inside
                        jtn.push_back(jt);
                    }
                    else { // bubble nucleated outside - in the approximation where perturbations does not influence its nucleation and growth before entering the patch
                        jtn.push_back(finditerG(tauj[jb] - dj[jb] + 1. / k, taut));
                        if (jtn[jb] == jt) { // if finditerG() screws things up
                            jtn[jb] -= 1;
                        }
                        gamma_w_c[jb].reserve(at.size() - jtn[jb] - 1); // reserve space for gamma_w_c, -1 because we forbid collision at nucleation time
                        gamma_w_c[jb] = gamma_c_at_t(jt, jtn[jb], taut, at, Ht, gamma_w_vec);
                    }
                    //outfileBub << jt << "   " << dj[jb] << endl;

                    jb++;
                }
            }
        }

        // compute the false vacuum fraction
        FS = 1.0;
        for (int j = 0; j < jb; j++) {
            rj[j] += dt / a; // this is the part which simply breaks down when Phi or Psi gets too large. There is nothing we can do about that, it just can happen, although it shouldn't modify the tails of delta_C distribution
            // rj[j] += (1.0 + Phi + Psi) * dt / a;
            FS *= 1.0 - Vfrac(rj[j], dj[j], k);
        }
        rhoV = rhoV0 * FS * FW[jt][1];

        deltarhoV0 = deltarhoV; // in previous timestep
        deltarhoV = rhoV - rhoVb;

        // full system in NG
        dPsi = dt * (-H * Phi - 4 * PI * a * v);

        deltarhoR += -(deltarhoV - deltarhoV0) + 3.0 * (rho + P) * dPsi + (boundary - 3 * H * (deltarho + deltaP)) * dt;
        Psi += dPsi;

        Phi = Psi - 8 * PI * a * a * Pi_s;

        // delta_C in a smart way incorporating the anisotropic stress
        deltarho_C += (boundary + 2. * H * LaplPi - 3. * H * deltarho_C) * dt;

        if (abs(Phi + Psi) >= 1) {
            //cout << "t = " << t << ", Phi = " << Phi << ", Psi = " << Psi << ", DeltaC = " << deltarho_C << endl;
        }

        deltarho = deltarhoR + deltarhoV;
        deltaP = deltarhoR / 3.0 - deltarhoV;


        tmp[0] = t;
        tmp[1] = rhoV / rhoV0;
        F.push_back(tmp);

        //outfile << "   " << rhoV / rhoV0 << endl;

        tmp[1] = deltarho / rho;
        deltaN.push_back(tmp);

        tmp[1] = Phi;
        phiN.push_back(tmp);

        tmp[1] = Psi;
        psiN.push_back(tmp);

        tmp[1] = v;
        vN.push_back(tmp);

        tmp[1] = Psi - a * H * v / (rho + P);
        R.push_back(tmp);

        tmp[1] = boundary;
        Boundary.push_back(tmp);


        tmp[1] = Pi_s;
        Pi.push_back(tmp);

        tmp[1] = LaplPi;
        Lapl_Pi.push_back(tmp);


        tmp[1] = deltarho_C / rho;
        deltaC.push_back(tmp);

    }
    //outfile.close();
    //outfileBub.close();
}

// corrections to the expected number of bubbles - equal values of perturbations inside and outside
void rhoevolutionNG_new1(function<double(double)> Gamma, vector<vector<double> >& F, vector<vector<double> >& deltaC, vector<vector<double> >& deltaN, vector<vector<double> >& phiN, vector<vector<double> >& psiN, vector<vector<double> >& vN, vector<vector<double> >& Boundary, vector<vector<double> >& R, vector<vector<double> >& Pi, vector<vector<double> >& Lapl_Pi, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& rhoVt, vector<vector<double> >& FW, vector<vector<double> >& N, vector<vector<double> >& vbkgt, vector<vector<double> >& Pibkgt, vector<vector<vector<double> > >& pd, double k, int J, int jdmax, rgen& mt, vector<vector<double> >& gamma_w_vec, vector<vector<double> >& boundaryJ, vector<vector<double> >& LaplPiJ, vector<vector<double> >& vJ, vector<vector<double> >& PiJ, vector<vector<double> >& dNdttab) {

    const double dt = at[1][0] - at[0][0];
    double rhoV0 = rhoVt[0][1];

    double t = Ht[0][0];
    vector<double> tmp(2);
    vector<double> tmpbig(3);
    vector<double> tmpFnotj(2); //[F, dF]
    tmp[0] = t;
    tmp[1] = 1.0;
    F.push_back(tmp);

    tmp[1] = 0.0;
    deltaN.push_back(tmp);
    phiN.push_back(tmp);
    psiN.push_back(tmp);
    vN.push_back(tmp);
    R.push_back(tmp);
    Boundary.push_back(tmp);

    Pi.push_back(tmp);
    Lapl_Pi.push_back(tmp);

    dNdttab.push_back(tmp);


    deltaC.push_back(tmp);

    
    double deltarhoV = 0.0, deltarhoR = 0.0, deltarho = 0.0, deltaP = 0.0, Phi = 0.0, Psi = 0.0, Pi_s = 0.0, LaplPi = 0.0;
    double v_temp, Pi_temp, LaplPi_temp;
    double deltarho_C = 0; // delta in comoving gauge, computed with new method
    double rad_at_t; //  used to find the time at which bubble nucleates outside the patch
    double tau, H, a, FS, rhoV, rhoVb, rhoRb, rho, P, deltarhoV0, dPsi, boundary, boundary_temp, Fnotj0, v;
    double dR, R_n, dA;
    int Nbubbles; // in case we nucleate >1 bubble at a single timestep
    double dNdt, R_out; // variables defined for the purpose of computing dN/dt with perturbations
    double jtn_0; // defined for the purpose of computing nucleation time including perturbations
    vector<double> tauj, dj, rj;
    vector<int> jtn; // iterators for nucleation times
    vector<vector<double> > gamma_w_c(J); // we store Lorentz factor for all possible collision times, for all J bubbles we simulate - gamma[jb][jc][gamma(t, tc(jc), tn(jtn(jb))]
    // we iterate jc s.t jc = 0 corresponds to t = tn(jtn) + dt (first possible collision time for bubble nucleated at tn)
    vector<vector<vector<double> > > dFnotj(J); // change of volume fraction of all the bubbles other than jth, \dot F_k^{\neq j}(t) * dt

    // initialize this guy manually, bc the loop starts at jt = 1 (not jt = 0)
    tmpFnotj[0] = 1;
    tmpFnotj[1] = 0.;
    for (int j = 0; j < J; j++) {
        dFnotj[j].reserve(at.size());
        dFnotj[j].emplace_back(tmpFnotj);
    }


    //ofstream outfile, outfileBub;
    //outfile.open("boundary_full_5.000_gammaperbeta_0.000_13.dat");
   // outfileBub.open("bubbles_5.000_gammaperbeta_0.000_13.dat");

    int jb = 0;
    for (int jt = 1; jt < at.size(); jt++) { // changed starting point from 0 to 1, because vector size mismatch and 2 values for the 0th element otherwise
        t = taut[jt][0];
        tau = taut[jt][1];
        H = Ht[jt][1];
        a = at[jt][1];

        boundary = boundaryJ[jt][1]; // add the contribution from j>j_c bubbles

        Pi_s = -Pibkgt[jt][1]; // add the constant term in the anisotropic stress scalar potential
        Pi_s += PiJ[jt][1]; // add the contribution from j>j_c bubbles
        LaplPi = LaplPiJ[jt][1]; // add the contribution from j>j_c bubbles

        // (rho + P)v
        v = -vbkgt[jt][1]; // add the constant term in the scalar velocity potential
        v += vJ[jt][1]; // add the contribution from j>j_c bubbles

        //cout << t << "   " << jb << endl;

        // background quantities
        rhoVb = rhoVt[jt][1];
        rhoRb = rhoRt[jt][1];
        rho = rhoRb + rhoVb;
        P = rhoRb / 3.0 - rhoVb;

        // compute \dot F_k^{\neq j}(t) * dt - worth checking if it's OK
        if (jb == 0) {
            tmpFnotj[0] = 1;
            tmpFnotj[1] = 0.;
            for (int j = 0; j < J; j++) {
                dFnotj[j].emplace_back(tmpFnotj);
            }
        }
        else {
            for (int j = 0; j < J; j++) {
                Fnotj0 = dFnotj[j].back()[0];
                tmpFnotj[0] = 1;
                for (int i = 0; i < jb; i++) { // compute F^{\neq j} sourced by bubbles in the simulation
                    if (i != j) {
                        tmpFnotj[0] *= 1. - Vfrac(rj[i], dj[i], k);
                    }
                }
                tmpFnotj[0] *= FW[jt][1]; // include the influence of late bubbles
                tmpFnotj[1] = tmpFnotj[0] - Fnotj0; //dF
                dFnotj[j].emplace_back(tmpFnotj);
            }
        }

        //cout << "gamma computation\n";

        // compute the gamma factor for all the bubbles nucleated before jt
        for (int j = 0; j < jb; j++) {
            dR = taut[jt][1] - taut[jt - 1][1]; // we change dt to dR, solving for gamma(t(R))
            R_n = rj[j] + max(0., dj[j] - 1. / k); // actual radius of the bubble
            for (int jc = 0; jc < gamma_w_c[j].size(); jc++) { // evolve the Lorentz factor for the walls that has collided before jt
                gamma_w_c[j][jc] -= dR * (gamma_w_c[j][jc] / R_n) * (2. + 3. * R_n * at[jt][1] * Ht[jt][1]);
            }
            gamma_w_c[j].emplace_back(gamma_w_vec[jtn[j]][jt - jtn[j]]); // walls colliding precisely at jt
        }
        //cout << "gamma computation end\n";

        //cout << "boundary start\n";

        // compute the boundary term - we can do it now cause bubble nucleating at jt wouldn't influence it anyway
        for (int j = 0; j < jb; j++) {
            dA = dArea(rj[j], dj[j], k);
            //cout << "dA = " <<  dA << endl;
            if (dA != 0.) {
                boundary_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                //cout << "boundary = " << boundary_temp << endl;
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    boundary_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) boundary_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                }
                boundary_temp *= dA * pow(a, -2.0);
                //cout << "boundary = " << boundary_temp << endl;
            }
            else {
                boundary_temp = 0;
            }
            boundary += boundary_temp;
        }

        //cout << "boundary end\n";

        //outfile << t << "   " << boundary;

        //cout << "anisotropic stress\n";

        // compute Pi and Lapl_Pi
        for (int j = 0; j < jb; j++) {
            R_n = rj[j] + max(0., dj[j] - 1. / k); // actual radius of the bubble
            if (dj[j] <= 1.0 / k - R_n) { // bubble fully inside the patch
                // compute the average sigma*gamma[j]
                Pi_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                }
                // and multiply it properly to get the anisotropic stress
                Pi_temp *= pow(R_n, 4.0) * pow(k, 3.0) * pow(a, -1.0) / 5.;
                LaplPi_temp = 0.;
            }
            else if (dj[j] < R_n - 1.0 / k) { // bubble fully enclosing the patch
                Pi_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                LaplPi_temp = Pi_temp;
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                    LaplPi_temp = Pi_temp;
                }
                Pi_temp *= (5. * pow(R_n, 2.0) - 3. * pow(k, -2.0) - 5 * pow(dj[j], 2.0)) / (10. * R_n * a);
                LaplPi_temp *= -3.0 * pow(a * R_n, -1.0);
            }
            else if (dj[j] >= abs(1.0 / k - R_n) && dj[j] <= R_n + 1.0 / k) { // bubble crossing the surface of the patch
                Pi_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                LaplPi_temp = Pi_temp;
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                    LaplPi_temp = Pi_temp;
                }
                Pi_temp *= (pow(dj[j], 3.0) + 5. * pow(1. / k - R_n, 3.0) + 3. * pow(dj[j], 2.0) * (1. / k + R_n) - dj[j] * (9. * pow(k, -2.0) - 12. * R_n / k - pow(R_n, 2.0))) * pow(1. / k + R_n - dj[j], 3.0) * pow(k, 3.0) / (160. * a * dj[j] * R_n);
                LaplPi_temp *= 3. * pow(k, 3.0) * (4. * pow(1. / k - dj[j], 2.0) * pow(k, -2.0) - pow(pow(k, -2.0) + pow(R_n, 2.0) - pow(dj[j], 2.0), 2.0)) / (16. * a * R_n * dj[j]);
            }
            else { // bubble fully outside the patch, should always be false
                Pi_temp = 0.;
                LaplPi_temp = 0.;
                cout << "Cos sie odjebalo\n";
            }
            //cout << "Pi_temp = " << Pi_temp << ", LaplPi_temp = " << LaplPi_temp << endl;
            Pi_s += Pi_temp;
            LaplPi += LaplPi_temp;
        }

        //cout << "anisotropic stress end\n";

        // compute v 
        for (int j = 0; j < jb; j++) {
            v_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
            //cout << "boundary = " << boundary_temp << endl;
            for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                v_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                // (scenario B: fragment removed) v_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
            }
            v_temp *= -Vfrac(rj[j], dj[j], k) / a;
            v += v_temp;
        }

        //cout << "compute dNdt\n";
        
        // compute dN/dt corrected by perturbations in the patch - assume that perturbations OUTSIDE can be also approximated by the values inside 
        dNdt = 4. * PI / 3. * Gamma(t) * pow(a, 3.0) * (1. + Phi - 3. * Psi) * pow(k, -3.0);
        R_out = 0;
        for (int j = jt - 1; j >= 0; j--) {
            R_out += (dt / at[j][1]) * sqrt(abs(1. + 2. * phiN[j][1] + 2. * psiN[j][1]));
            dNdt += 4 * PI * dt * Gamma(taut[j][0]) * pow(at[j][1], 3.0) * (1. + phiN[j][1] - 3. * psiN[j][1]) * pow(1. / k + R_out, 2.0) * (1. + Phi + Psi) / a;
        }

        //cout << "compute dNdt end\n";

        //cout << setprecision(8) << t << "   " << dNdt << "   " << dNdt2 << "   " << (dNdt - dNdt2) / dNdt2 << "   " << Phi << endl;

        //cout << "bubble nucleate\n";

        // try to generate a bubble
        if (jb < J && dt * dNdt < 0.1) { // simple method should be accurate when probability of nucleating more than 1 bubble at the single timestep is sufficiently low
           if (dt * dNdt > randomreal(0.0, 1.0, mt)) {
                    //cout << "Nucleating bubble\n";
                tauj.push_back(taut[jt][1]);
                dj.push_back(findrootG(randomreal(0.0, pd[jt][jdmax - 1][1], mt), 0.0000001, pd[jt]));
                rj.push_back(0.0); // bubble radius for bubbles inside, for bubbles outside radius = rj + dj - 1/k
                if (dj[jb] <= 1. / k) { // bubble nucleated inside
                    jtn.push_back(jt);
                }
                else { // bubble nucleated outside - in the approximation where perturbations does not influence its nucleation and growth before entering the patch
                    jtn.push_back(finditerG(tauj[jb] - dj[jb] + 1. / k, taut));
                    if (jtn[jb] == jt) { // if finditerG() screws things up
                        jtn[jb] -= 1;
                    }
                    gamma_w_c[jb].reserve(at.size() - jtn[jb] - 1); // reserve space for gamma_w_c, -1 because we forbid collision at nucleation time
                    gamma_w_c[jb] = gamma_c_at_t(jt, jtn[jb], taut, at, Ht, gamma_w_vec);
                }
                //outfileBub << jt << "   " << dj[jb] << endl;

                jb++;
            }
        }

        else if (jb < J) { // if dN is too large, we may nucleate more than 1 bubble
            poisson_distribution<int> poisson(dt * dNdt);
            Nbubbles = poisson(mt);
            for (int j = 0; j < Nbubbles; j++) {
                if (jb < J) { // have to keep it like that for now
                    //cout << "Nucleating bubble\n";
                    tauj.push_back(taut[jt][1]);
                    dj.push_back(findrootG(randomreal(0.0, pd[jt][jdmax - 1][1], mt), 0.0000001, pd[jt]));
                    rj.push_back(0.0); // bubble radius for bubbles inside, for bubbles outside radius = rj + dj - 1/k
                    if (dj[jb] <= 1. / k) { // bubble nucleated inside
                        jtn.push_back(jt);
                    }
                    else { // bubble nucleated outside - in the approximation where perturbations does not influence its nucleation and growth before entering the patch
                        jtn.push_back(finditerG(tauj[jb] - dj[jb] + 1. / k, taut));
                        if (jtn[jb] == jt) { // if finditerG() screws things up
                            jtn[jb] -= 1;
                        }
                        gamma_w_c[jb].reserve(at.size() - jtn[jb] - 1); // reserve space for gamma_w_c, -1 because we forbid collision at nucleation time
                        gamma_w_c[jb] = gamma_c_at_t(jt, jtn[jb], taut, at, Ht, gamma_w_vec);
                    }
                    //outfileBub << jt << "   " << dj[jb] << endl;

                    jb++;
                }
            }
        }

        //cout << "bubble nucleate end\n";

        //cout << "evolution start\n";

        // compute the false vacuum fraction
        FS = 1.0;
        for (int j = 0; j < jb; j++) {
            rj[j] += sqrt(abs(1.0 + 2. * Psi + 2. * Phi)) * dt / a;
            // rj[j] += (1.0 + Phi + Psi) * dt / a;
            FS *= 1.0 - Vfrac(rj[j], dj[j], k);
        }
        rhoV = rhoV0 * FS * FW[jt][1];

        deltarhoV0 = deltarhoV; // in previous timestep
        deltarhoV = rhoV - rhoVb;

        // full system in NG
        dPsi = dt * (-H * Phi - 4 * PI * a * v);

        deltarhoR += -(deltarhoV - deltarhoV0) + 3.0 * (rho + P) * dPsi + (boundary - 3 * H * (deltarho + deltaP)) * dt;
        Psi += dPsi;

        Phi = Psi - 8 * PI * a * a * Pi_s;

        // delta_C in a smart way incorporating the anisotropic stress
        deltarho_C += (boundary + 2. * H * LaplPi - 3. * H * deltarho_C) * dt;

        if (abs(Phi + Psi) >= 1) {
            cout << "t = " << t << ", Phi = " << Phi << ", Psi = " << Psi << ", DeltaC = " << deltarho_C << endl;
        }

        deltarho = deltarhoR + deltarhoV;
        deltaP = deltarhoR / 3.0 - deltarhoV;

        //cout << "evolution end\n";

        tmp[0] = t;
        tmp[1] = rhoV / rhoV0;
        F.push_back(tmp);

        //outfile << "   " << rhoV / rhoV0 << endl;

        tmp[1] = deltarho / rho;
        deltaN.push_back(tmp);

        tmp[1] = Phi;
        phiN.push_back(tmp);

        tmp[1] = Psi;
        psiN.push_back(tmp);

        tmp[1] = v;
        vN.push_back(tmp);

        tmp[1] = Psi - a * H * v / (rho + P);
        R.push_back(tmp);

        tmp[1] = boundary;
        Boundary.push_back(tmp);


        tmp[1] = Pi_s;
        Pi.push_back(tmp);

        tmp[1] = LaplPi;
        Lapl_Pi.push_back(tmp);


        tmp[1] = deltarho_C / rho;
        deltaC.push_back(tmp);

        tmp[1] = (dNdt - N[jt][2]) / N[jt][2];
        dNdttab.push_back(tmp);

    }
    //outfile.close();
    //outfileBub.close();
}

// corrections to the expected number of bubbles & pd
void rhoevolutionNG_new2(function<double(double)> Gamma, vector<vector<double> >& F, vector<vector<double> >& deltaC, vector<vector<double> >& deltaN, vector<vector<double> >& phiN, vector<vector<double> >& psiN, vector<vector<double> >& vN, vector<vector<double> >& Boundary, vector<vector<double> >& R, vector<vector<double> >& Pi, vector<vector<double> >& Lapl_Pi,  vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& rhoVt, vector<vector<double> >& FW, vector<vector<double> >& N, vector<vector<double> >& vbkgt, vector<vector<double> >& Pibkgt, vector<vector<vector<double> > >& pd, double k, int J, int jdmax, rgen& mt, vector<vector<double> >& gamma_w_vec, vector<vector<double> >& boundaryJ, vector<vector<double> >& LaplPiJ, vector<vector<double> >& vJ, vector<vector<double> >& PiJ, vector<vector<double> >& dNdttab, vector<vector<vector<double> > >& deltapd) {

    const double dt = at[1][0] - at[0][0];
    double rhoV0 = rhoVt[0][1];

    double t = Ht[0][0];
    vector<double> tmp(2);
    vector<double> tmpbig(3);
    vector<vector<double> > tmppd(jdmax, vector<double>(3)); // temp vector for pd dist
    vector<double> tmpFnotj(2); //[F, dF]
    tmp[0] = t;
    tmp[1] = 1.0;
    F.push_back(tmp);

    tmp[1] = 0.0;
    deltaN.push_back(tmp);
    phiN.push_back(tmp);
    psiN.push_back(tmp);
    vN.push_back(tmp);
    R.push_back(tmp);
    Boundary.push_back(tmp);

    Pi.push_back(tmp);
    Lapl_Pi.push_back(tmp);

    dNdttab.push_back(tmp);


    deltaC.push_back(tmp);

    // setup and initialize pd
    double tau_n_0; // bubble nucleation time neglecting perturbations
    double tau_n, t_n, a_n, phi_n;
    double rad_at_t; //  used to find the time at which bubble nucleates outside the patch
    int jtn_0;
    double dmax = 1.0 / k + radius(taut[taut.size() - 1][1], taut[0][1]);
    int Nd_inside_patch = (int)(1. / (k * dmax) * (jdmax - 1)) + 1; // # of steps in d between 0 and 1/k, in order to hit it exactly
    double dd = (1.0 / k) / Nd_inside_patch;
    double d, p, ptot = 0.0;
    for (int jd = 0; jd < jdmax; jd++) {
        d = dd * jd;
        p = 0.;
        if (1.0 / k > d) {
            p = 4.0 * PI * Gamma(taut[0][0]) * pow(at[0][1], 3.0) * pow(d, 2.0) / N[0][2];
        }
        ptot += p;
        tmppd[jd][0] = d;
        tmppd[jd][1] = dd * ptot;
        tmppd[jd][2] = p;
    }
    deltapd.push_back(tmppd);

    double deltarhoV = 0.0, deltarhoR = 0.0, deltarho = 0.0, deltaP = 0.0, Phi = 0.0, Psi = 0.0, PhiB = 0.0, Pi_s = 0.0, LaplPi = 0.0;
    double v_temp, Pi_temp, LaplPi_temp;
    double deltarho_C = 0; // delta in comoving gauge, computed with new method
    double cs, deltaPnad, PhiY = 0.0, dPhidtY = 0.0, deltaY = 0.0, vY, ddPhidtY;
    double tau, H, a, FS, rhoV, rhoVb, rhoRb, rho, P, deltarhoV0, dPsi, boundary, boundary_temp, Fnotj0, v;
    double dR, R_n, dA;
    double dNdt, R_out; // variables defined for the purpose of computing dN/dt with perturbations
    int Nbubbles; // in case we nucleate >1 bubble at a single timestep
    vector<double> tauj, dj, rj;
    vector<int> jtn; // iterators for nucleation times
    vector<vector<double> > gamma_w_c(J); // we store Lorentz factor for all possible collision times, for all J bubbles we simulate - gamma[jb][jc][gamma(t, tc(jc), tn(jtn(jb))]
    // we iterate jc s.t jc = 0 corresponds to t = tn(jtn) + dt (first possible collision time for bubble nucleated at tn)
    vector<vector<vector<double> > > dFnotj(J); // change of volume fraction of all the bubbles other than jth, \dot F_k^{\neq j}(t) * dt

    // initialize this guy manually, bc the loop starts at jt = 1 (not jt = 0)
    tmpFnotj[0] = 1;
    tmpFnotj[1] = 0.;
    for (int j = 0; j < J; j++) {
        dFnotj[j].reserve(at.size());
        dFnotj[j].emplace_back(tmpFnotj);
    }


    //ofstream outfile, outfileBub;
    //outfile.open("boundary_full_5.000_gammaperbeta_0.000_13.dat");
   // outfileBub.open("bubbles_5.000_gammaperbeta_0.000_13.dat");

    int jb = 0;
    for (int jt = 1; jt < at.size(); jt++) { // changed starting point from 0 to 1, because vector size mismatch and 2 values for the 0th element otherwise
        t = taut[jt][0];
        tau = taut[jt][1];
        H = Ht[jt][1];
        a = at[jt][1];

        boundary = boundaryJ[jt][1]; // add the contribution from j>j_c bubbles

        Pi_s = -Pibkgt[jt][1]; // add the constant term in the anisotropic stress scalar potential
        Pi_s += PiJ[jt][1]; // add the contribution from j>j_c bubbles
        LaplPi = LaplPiJ[jt][1]; // add the contribution from j>j_c bubbles

        // (rho + P)v
        v = -vbkgt[jt][1]; // add the constant term in the scalar velocity potential
        v += vJ[jt][1]; // add the contribution from j>j_c bubbles

        //cout << t << "   " << jb << endl;

        // background quantities
        rhoVb = rhoVt[jt][1];
        rhoRb = rhoRt[jt][1];
        rho = rhoRb + rhoVb;
        P = rhoRb / 3.0 - rhoVb;

        // compute \dot F_k^{\neq j}(t) * dt - worth checking if it's OK
        if (jb == 0) {
            tmpFnotj[0] = 1;
            tmpFnotj[1] = 0.;
            for (int j = 0; j < J; j++) {
                dFnotj[j].emplace_back(tmpFnotj);
            }
        }
        else {
            for (int j = 0; j < J; j++) {
                Fnotj0 = dFnotj[j].back()[0];
                tmpFnotj[0] = 1;
                for (int i = 0; i < jb; i++) { // compute F^{\neq j} sourced by bubbles in the simulation
                    if (i != j) {
                        tmpFnotj[0] *= 1. - Vfrac(rj[i], dj[i], k);
                    }
                }
                tmpFnotj[0] *= FW[jt][1]; // include the influence of late bubbles
                tmpFnotj[1] = tmpFnotj[0] - Fnotj0; //dF
                dFnotj[j].emplace_back(tmpFnotj);
            }
        }

        // compute the gamma factor for all the bubbles nucleated before jt
        for (int j = 0; j < jb; j++) {
            dR = taut[jt][1] - taut[jt - 1][1]; // we change dt to dR, solving for gamma(t(R))
            R_n = taut[jt][1] - taut[jtn[j]][1]; // radius of bubble nucleated at t_n
            for (int jc = 0; jc < gamma_w_c[j].size(); jc++) { // evolve the Lorentz factor for the walls that has collided before jt
                gamma_w_c[j][jc] -= dR * (gamma_w_c[j][jc] / R_n) * (2. + 3. * R_n * at[jt][1] * Ht[jt][1]);
            }
            gamma_w_c[j].emplace_back(gamma_w_vec[jtn[j]][jt - jtn[j]]); // walls colliding precisely at jt
        }

        //cout << "boundary start\n";

        // compute the boundary term - we can do it now cause bubble nucleating at jt wouldn't influence it anyway
        for (int j = 0; j < jb; j++) {
            dA = dArea(rj[j], dj[j], k);
            //cout << "dA = " <<  dA << endl;
            if (dA != 0.) {
                boundary_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                //cout << "boundary = " << boundary_temp << endl;
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    boundary_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) boundary_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                }
                boundary_temp *= dA * pow(a, -2.0);
                //cout << "boundary = " << boundary_temp << endl;
            }
            else {
                boundary_temp = 0;
            }
            boundary += boundary_temp;
        }

        //cout << "boundary end\n";

        //outfile << t << "   " << boundary;

        //cout << "anisotropic stress\n";

        // compute Pi and Lapl_Pi
        for (int j = 0; j < jb; j++) {
            R_n = rj[j] + max(0., dj[j] - 1. / k); // actual radius of the bubble
            if (dj[j] <= 1.0 / k - R_n) { // bubble fully inside the patch
                // compute the average sigma*gamma[j]
                Pi_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                }
                // and multiply it properly to get the anisotropic stress
                Pi_temp *= pow(R_n, 4.0) * pow(k, 3.0) * pow(a, -1.0) / 5.;
                LaplPi_temp = 0.;
            }
            else if (dj[j] < R_n - 1.0 / k) { // bubble fully enclosing the patch
                Pi_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                LaplPi_temp = Pi_temp;
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                    LaplPi_temp = Pi_temp;
                }
                Pi_temp *= (5. * pow(R_n, 2.0) - 3. * pow(k, -2.0) - 5 * pow(dj[j], 2.0)) / (10. * R_n * a);
                LaplPi_temp *= -3.0 * pow(a * R_n, -1.0);
            }
            else if (dj[j] >= abs(1.0 / k - R_n) && dj[j] <= R_n + 1.0 / k) { // bubble crossing the surface of the patch
                Pi_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                LaplPi_temp = Pi_temp;
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                    LaplPi_temp = Pi_temp;
                }
                Pi_temp *= (pow(dj[j], 3.0) + 5. * pow(1. / k - R_n, 3.0) + 3. * pow(dj[j], 2.0) * (1. / k + R_n) - dj[j] * (9. * pow(k, -2.0) - 12. * R_n / k - pow(R_n, 2.0))) * pow(1. / k + R_n - dj[j], 3.0) * pow(k, 3.0) / (160. * a * dj[j] * R_n);
                LaplPi_temp *= 3. * pow(k, 3.0) * (4. * pow(1. / k - dj[j], 2.0) * pow(k, -2.0) - pow(pow(k, -2.0) + pow(R_n, 2.0) - pow(dj[j], 2.0), 2.0)) / (16. * a * R_n * dj[j]);
            }
            else { // bubble fully outside the patch, should always be false
                Pi_temp = 0.;
                LaplPi_temp = 0.;
                cout << "rj[j] = " << rj[j] << ", R_n = " << R_n << ", dj[j] = " << dj[j] << ", k^-1 = " << 1. / k << endl;
            }
            //cout << "Pi_temp = " << Pi_temp << ", LaplPi_temp = " << LaplPi_temp << endl;
            Pi_s += Pi_temp;
            LaplPi += LaplPi_temp;
        }

        //cout << "anisotropic stress end\n";
        
        // compute v 
        for (int j = 0; j < jb; j++) {
            v_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
            //cout << "boundary = " << boundary_temp << endl;
            for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                v_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                // (scenario B: fragment removed) v_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
            }
            v_temp *= -Vfrac(rj[j], dj[j], k) / a;
            v += v_temp;
        }

        // compute dN/dt corrected by perturbations in the patch - assume that perturbations OUTSIDE can be also approximated by the values inside 
       
        dNdt = 4. * PI / 3. * Gamma(t) * pow(a, 3.0) * (1. + Phi - 3. * Psi) * pow(k, -3.0);
        R_out = 0;
        for (int j = jt - 1; j >= 0; j--) {
            R_out += (dt / at[j][1]) * sqrt(abs(1. + 2. * phiN[j][1] + 2. * psiN[j][1]));
            dNdt += 4 * PI * dt * Gamma(taut[j][0]) * pow(at[j][1], 3.0) * (1. + phiN[j][1] - 3. * psiN[j][1]) * pow(1. / k + R_out, 2.0) * (1. + Phi + Psi) / a;
        }

        //cout << setprecision(8) << t << "   " << dNdt << "   " << dNdt2 << "   " << (dNdt - dNdt2) / dNdt2 << "   " << Phi << endl;

        // compute pd including perturbations - perturbations outside patch taken as equal to those inside
        ptot = 0.0;
        for (int jd = 0; jd < jdmax; jd++) {
            d = dd * jd;
            p = 0.;
            if (1.0 / k >= d) {
                p = 4.0 * PI * Gamma(t) * pow(a, 3.0) * pow(d, 2.0) * (1. - 2. * Phi) / dNdt;
            }
            // distribution for bubbles entering our volume at jt from outside
            else if ((1.0 / k) + radius_pert(taut[jt][1], taut[0][1], jt, 0, phiN, at) > d) {
                rad_at_t = d - 1.0 / k;
                for (int i = jt - 1; rad_at_t > 0; i--) {
                    rad_at_t -= sqrt(abs((1.0 + 2. * phiN[i][1] + 2. * psiN[i][1]))) * dt / at[i][1];
                    jtn_0 = i;
                    if (i == 0) {
                        break;
                    }
                }
                tau_n = taut[jtn_0][1];
                t_n = findrootG(tau_n, taut[1][0] - taut[0][0], taut); // cosmic nucleation time
                a_n = at[jtn_0][1];
                phi_n = phiN[jtn_0][1];
                p = 4.0 * PI * Gamma(t_n) * (pow(a_n, 4.0) / at[jt][1]) * pow(d, 2.0) * (1. - 2. * phi_n) * (1. + 2. * Phi) / dNdt; // be careful with integrating \delta(R(t;t_n))
            }
            ptot += p;
            tmppd[jd][0] = d;
            tmppd[jd][1] = dd * ptot;
            tmppd[jd][2] = p;
        }
        deltapd.push_back(tmppd);

        // try to generate a bubble
        if (jb < J && dt * dNdt < 0.1) { // simple method should be accurate when probability of nucleating more than 1 bubble at the single timestep is sufficiently low
            if (dt * dNdt > randomreal(0.0, 1.0, mt)) {
                //cout << "Nucleating bubble\n";
                tauj.push_back(taut[jt][1]);
                dj.push_back(findrootG(randomreal(0.0, tmppd[jdmax - 1][1], mt), 0.001, tmppd));
                rj.push_back(0.0); // bubble radius for bubbles inside, for bubbles outside radius = rj + dj - 1/k
                if (dj[jb] <= 1. / k) { // bubble nucleated inside
                    jtn.push_back(jt);
                }
                else { // bubble nucleated outside - in the approximation where perturbations does influence its nucleation and growth before entering the patch
                    rad_at_t = dj[jb] - 1.0 / k;
                    for (int i = jt - 1; rad_at_t > 0; i--) {
                        rad_at_t -= sqrt(abs(1.0 + 2. * phiN[i][1] + 2. * psiN[i][1])) * dt / at[i][1];
                        jtn_0 = i;
                        if (i == 0) {
                            break;
                        }
                    }
                    jtn.push_back(jtn_0);
                    gamma_w_c[jb].reserve(at.size() - jtn[jb] - 1); // reserve space for gamma_w_c, -1 because we forbid collision at nucleation time
                    gamma_w_c[jb] = gamma_c_at_t(jt, jtn[jb], taut, at, Ht, gamma_w_vec);
                }
                //outfileBub << jt << "   " << dj[jb] << endl;

                jb++;
            }
        }

        else if (jb < J) { // if dN is too large, we may nucleate more than 1 bubble
            poisson_distribution<int> poisson(dt * dNdt);
            Nbubbles = poisson(mt);
            for (int j = 0; j < Nbubbles; j++) {
                if (jb < J) { // have to keep it like that for now
                    //cout << "Nucleating bubble\n";
                    tauj.push_back(taut[jt][1]);
                    dj.push_back(findrootG(randomreal(0.0, tmppd[jdmax - 1][1], mt), 0.001, tmppd));
                    rj.push_back(0.0); // bubble radius for bubbles inside, for bubbles outside radius = rj + dj - 1/k
                    if (dj[jb] <= 1. / k) { // bubble nucleated inside
                        jtn.push_back(jt);
                    }
                    else { // bubble nucleated outside - in the approximation where perturbations does influence its nucleation and growth before entering the patch
                        rad_at_t = dj[jb] - 1.0 / k;
                        for (int i = jt - 1; rad_at_t > 0; i--) {
                            rad_at_t -= sqrt(abs(1.0 + 2. * phiN[i][1] + 2. * psiN[i][1])) * dt / at[i][1];
                            jtn_0 = i;
                            if (i == 0) {
                                break;
                            }
                        }
                        jtn.push_back(jtn_0);
                        gamma_w_c[jb].reserve(at.size() - jtn[jb] - 1); // reserve space for gamma_w_c, -1 because we forbid collision at nucleation time
                        gamma_w_c[jb] = gamma_c_at_t(jt, jtn[jb], taut, at, Ht, gamma_w_vec);
                    }
                    //outfileBub << jt << "   " << dj[jb] << endl;

                    jb++;
                }
            }
        }

        // compute the false vacuum fraction
        FS = 1.0;
        for (int j = 0; j < jb; j++) {
            rj[j] += sqrt(abs(1.0 + 2. * Psi + 2. * Phi)) * dt / a;
            // rj[j] += (1.0 + Phi + Psi) * dt / a;
            FS *= 1.0 - Vfrac(rj[j], dj[j], k);
        }
        rhoV = rhoV0 * FS * FW[jt][1];

        deltarhoV0 = deltarhoV; // in previous timestep
        deltarhoV = rhoV - rhoVb;

        // full system in NG
        dPsi = dt * (-H * Phi - 4 * PI * a * v);

        deltarhoR += -(deltarhoV - deltarhoV0) + 3.0 * (rho + P) * dPsi + (boundary - 3 * H * (deltarho + deltaP)) * dt;
        Psi += dPsi;

        Phi = Psi - 8 * PI * a * a * Pi_s;

        // delta_C in a smart way incorporating the anisotropic stress
        deltarho_C += (boundary + 2. * H * LaplPi - 3. * H * deltarho_C) * dt;

        if (abs(Phi + Psi) >= 1) {
            cout << "t = " << t << ", Phi = " << Phi << ", Psi = " << Psi << ", DeltaC = " << deltarho_C << endl;
        }

        deltarho = deltarhoR + deltarhoV;
        deltaP = deltarhoR / 3.0 - deltarhoV;

        tmp[0] = t;
        tmp[1] = rhoV / rhoV0;
        F.push_back(tmp);

        //outfile << "   " << rhoV / rhoV0 << endl;

        tmp[1] = deltarho / rho;
        deltaN.push_back(tmp);

        tmp[1] = Phi;
        phiN.push_back(tmp);

        tmp[1] = Psi;
        psiN.push_back(tmp);

        tmp[1] = v;
        vN.push_back(tmp);

        tmp[1] = Psi - a * H * v / (rho + P);
        R.push_back(tmp);

        tmp[1] = boundary;
        Boundary.push_back(tmp);

        tmp[1] = Pi_s;
        Pi.push_back(tmp);

        tmp[1] = LaplPi;
        Lapl_Pi.push_back(tmp);


        tmp[1] = deltarho_C / rho;
        deltaC.push_back(tmp);

        tmp[1] = (dNdt - N[jt][2]) / N[jt][2];
        dNdttab.push_back(tmp);

    }
    //outfile.close();
    //outfileBub.close();
}

// corrections to the expected number of bubbles & pd & gamma - full setup
void rhoevolutionNG_new4(function<double(double)> Gamma, vector<vector<double> >& F, vector<vector<double> >& deltaC, vector<vector<double> >& deltaN, vector<vector<double> >& phiN, vector<vector<double> >& psiN, vector<vector<double> >& vN, vector<vector<double> >& Boundary, vector<vector<double> >& R, vector<vector<double> >& Pi, vector<vector<double> >& Lapl_Pi, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& rhoVt, vector<vector<double> >& FW, vector<vector<double> >& N, vector<vector<double> >& vbkgt, vector<vector<double> >& Pibkgt, vector<vector<vector<double> > >& pd, double k, int J, int jdmax, rgen& mt, vector<vector<double> >& gamma_w_vec, vector<vector<double> >& boundaryJ, vector<vector<double> >& LaplPiJ, vector<vector<double> >& vJ, vector<vector<double> >& PiJ, vector<vector<double> >& dNdttab, vector<vector<vector<double> > >& deltapd) {

    const double dt = at[1][0] - at[0][0];
    double rhoV0 = rhoVt[0][1];

    double t = Ht[0][0];
    vector<double> tmp(2);
    vector<double> tmpbig(3);
    vector<vector<double> > tmppd(jdmax, vector<double>(3)); // temp vector for pd dist
    vector<double> tmpFnotj(2); //[F, dF]
    tmp[0] = t;
    tmp[1] = 1.0;
    F.push_back(tmp);

    tmp[1] = 0.0;
    deltaN.push_back(tmp);
    phiN.push_back(tmp);
    psiN.push_back(tmp);
    vN.push_back(tmp);
    R.push_back(tmp);
    Boundary.push_back(tmp);

    Pi.push_back(tmp);
    Lapl_Pi.push_back(tmp);

    dNdttab.push_back(tmp);


    deltaC.push_back(tmp);

    // setup and initialize pd
    double tau_n_0; // bubble nucleation time neglecting perturbations
    double tau_n, t_n, a_n, phi_n;
    double rad_at_t; //  used to find the time at which bubble nucleates outside the patch
    double gamma_uncol; // used to generate gamma_w_c for bubbles nucleated outside the patch
    int jtn_0;
    double dmax = 1.0 / k + radius(taut[taut.size() - 1][1], taut[0][1]);
    int Nd_inside_patch = (int)(1. / (k * dmax) * (jdmax - 1)) + 1; // # of steps in d between 0 and 1/k, in order to hit it exactly
    double dd = (1.0 / k) / Nd_inside_patch;
    double d, p, ptot = 0.0;
    for (int jd = 0; jd < jdmax; jd++) {
        d = dd * jd;
        p = 0.;
        if (1.0 / k > d) {
            p = 4.0 * PI * Gamma(taut[0][0]) * pow(at[0][1], 3.0) * pow(d, 2.0) / N[0][2];
        }
        ptot += p;
        tmppd[jd][0] = d;
        tmppd[jd][1] = dd * ptot;
        tmppd[jd][2] = p;
    }
    deltapd.push_back(tmppd);

    double deltarhoV = 0.0, deltarhoR = 0.0, deltarho = 0.0, deltaP = 0.0, Phi = 0.0, Psi = 0.0, PhiB = 0.0, Pi_s = 0.0, LaplPi = 0.0;
    double v_temp, Pi_temp, LaplPi_temp;
    double deltarho_C = 0; // delta in comoving gauge, computed with new method
    double cs, deltaPnad, PhiY = 0.0, dPhidtY = 0.0, deltaY = 0.0, vY, ddPhidtY;
    double tau, H, a, FS, rhoV, rhoVb, rhoRb, rho, P, deltarhoV0, dPsi, boundary, boundary_temp, Fnotj0, v;
    double dR, R_n, dA;
    double dNdt, R_out; // variables defined for the purpose of computing dN/dt with perturbations
    int Nbubbles; // in case we nucleate >1 bubble at a single timestep
    vector<double> tauj, dj, rj;
    vector<int> jtn; // iterators for nucleation times
    vector<vector<double> > gamma_w_c(J); // we store Lorentz factor for all possible collision times, for all J bubbles we simulate - gamma[jb][jc][gamma(t, tc(jc), tn(jtn(jb))]
    // we iterate jc s.t jc = 0 corresponds to t = tn(jtn) + dt (first possible collision time for bubble nucleated at tn)
    vector<vector<vector<double> > > dFnotj(J); // change of volume fraction of all the bubbles other than jth, \dot F_k^{\neq j}(t) * dt

    // initialize this guy manually, bc the loop starts at jt = 1 (not jt = 0)
    tmpFnotj[0] = 1;
    tmpFnotj[1] = 0.;
    for (int j = 0; j < J; j++) {
        dFnotj[j].reserve(at.size());
        dFnotj[j].emplace_back(tmpFnotj);
    }


    //ofstream outfile, outfileBub;
    //outfile.open("boundary_full_5.000_gammaperbeta_0.000_13.dat");
   // outfileBub.open("bubbles_5.000_gammaperbeta_0.000_13.dat");

    int jb = 0;
    for (int jt = 1; jt < at.size(); jt++) { // changed starting point from 0 to 1, because vector size mismatch and 2 values for the 0th element otherwise
        t = taut[jt][0];
        tau = taut[jt][1];
        H = Ht[jt][1];
        a = at[jt][1];

        boundary = boundaryJ[jt][1]; // add the contribution from j>j_c bubbles

        Pi_s = -Pibkgt[jt][1]; // add the constant term in the anisotropic stress scalar potential
        Pi_s += PiJ[jt][1]; // add the contribution from j>j_c bubbles
        LaplPi = LaplPiJ[jt][1]; // add the contribution from j>j_c bubbles

        // (rho + P)v
        v = -vbkgt[jt][1]; // add the constant term in the scalar velocity potential
        v += vJ[jt][1]; // add the contribution from j>j_c bubbles

        //cout << t << "   " << jb << endl;

        // background quantities
        rhoVb = rhoVt[jt][1];
        rhoRb = rhoRt[jt][1];
        rho = rhoRb + rhoVb;
        P = rhoRb / 3.0 - rhoVb;

        // compute \dot F_k^{\neq j}(t) * dt - worth checking if it's OK
        if (jb == 0) {
            tmpFnotj[0] = 1;
            tmpFnotj[1] = 0.;
            for (int j = 0; j < J; j++) {
                dFnotj[j].emplace_back(tmpFnotj);
            }
        }
        else {
            for (int j = 0; j < J; j++) {
                Fnotj0 = dFnotj[j].back()[0];
                tmpFnotj[0] = 1;
                for (int i = 0; i < jb; i++) { // compute F^{\neq j} sourced by bubbles in the simulation
                    if (i != j) {
                        tmpFnotj[0] *= 1. - Vfrac(rj[i], dj[i], k);
                    }
                }
                tmpFnotj[0] *= FW[jt][1]; // include the influence of late bubbles
                tmpFnotj[1] = tmpFnotj[0] - Fnotj0; //dF
                dFnotj[j].emplace_back(tmpFnotj);
            }
        }

        // compute the gamma factor for all the bubbles nucleated before jt
        for (int j = 0; j < jb; j++) {
            //cout << "gamma computation, j = " << j << endl;
            
            if (gamma_w_c[j].size() == 0) { // for a bubble nucleated in a previous timestep
                gamma_w_c[j].emplace_back(rhoV0 * rj[j] * a / 2.);
            }
            else {
                if (dj[j] > 1. / k) {
                    rad_at_t = rj[j] + dj[j] - 1. / k; // radius of j'th bubble at time t, if nucleated outside
                }
                else {
                    rad_at_t = rj[j]; // radius of j'th bubble at time t, if nucleated inside
                }
                gamma_uncol = gamma_w_c[j].back(); // the last element is equal to the gamma of uncollided bubble at previous timestep
                gamma_uncol += (dt / a) * (a * rhoV0 * (1 + phiN[jt - 1][1]) - 2. * (1 + phiN[jt - 1][1] + psiN[jt - 1][1]) * gamma_uncol / rad_at_t - 3. * (a * H - (psiN[jt - 1][1] - psiN[jt - 2][1]) / (dt / a)) * gamma_uncol); // psiN taken from earlier timestep because life is hard
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) { // evolve the Lorentz factor for the walls that has collided before jt
                    gamma_w_c[j][jc] -= (dt / a) * (2. * (1 + phiN[jt - 1][1] + psiN[jt - 1][1]) * gamma_w_c[j][jc] / rad_at_t + 3. * (a * H - (psiN[jt - 1][1] - psiN[jt - 2][1]) / (dt / a)) * gamma_w_c[j][jc]);
                }
                gamma_w_c[j].emplace_back(gamma_uncol); // walls colliding precisely at jt
            }
            
            //cout << "gamma for j = " << j << " computed\n";
        }

        //cout << "boundary start\n";

        // compute the boundary term - we can do it now cause bubble nucleating at jt wouldn't influence it anyway
        for (int j = 0; j < jb; j++) {
            dA = dArea(rj[j], dj[j], k);
            //cout << "dA = " <<  dA << endl;
            if (dA != 0.) {
                boundary_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                //cout << "boundary = " << boundary_temp << endl;
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    boundary_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) boundary_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                }
                boundary_temp *= dA * pow(a, -2.0);
                //cout << "boundary = " << boundary_temp << endl;
            }
            else {
                boundary_temp = 0;
            }
            boundary += boundary_temp;
        }

        //cout << "boundary end\n";

        //outfile << t << "   " << boundary;

        // compute Pi and Lapl_Pi
        for (int j = 0; j < jb; j++) {
            R_n = rj[j] + max(0., dj[j] - 1. / k); // actual radius of the bubble
            if (dj[j] <= 1.0 / k - R_n) { // bubble fully inside the patch
                // compute the average sigma*gamma[j]
                Pi_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                }
                // and multiply it properly to get the anisotropic stress
                Pi_temp *= pow(R_n, 4.0) * pow(k, 3.0) * pow(a, -1.0) / 5.;
                LaplPi_temp = 0.;
            }
            else if (dj[j] < R_n - 1.0 / k) { // bubble fully enclosing the patch
                Pi_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                LaplPi_temp = Pi_temp;
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                    LaplPi_temp = Pi_temp;
                }
                Pi_temp *= (5. * pow(R_n, 2.0) - 3. * pow(k, -2.0) - 5 * pow(dj[j], 2.0)) / (10. * R_n * a);
                LaplPi_temp *= -3.0 * pow(a * R_n, -1.0);
            }
            else if (dj[j] >= abs(1.0 / k - R_n) && dj[j] <= R_n + 1.0 / k) { // bubble crossing the surface of the patch
                Pi_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
                LaplPi_temp = Pi_temp;
                for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                    Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                    // (scenario B: fragment removed) Pi_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
                    LaplPi_temp = Pi_temp;
                }
                Pi_temp *= (pow(dj[j], 3.0) + 5. * pow(1. / k - R_n, 3.0) + 3. * pow(dj[j], 2.0) * (1. / k + R_n) - dj[j] * (9. * pow(k, -2.0) - 12. * R_n / k - pow(R_n, 2.0))) * pow(1. / k + R_n - dj[j], 3.0) * pow(k, 3.0) / (160. * a * dj[j] * R_n);
                LaplPi_temp *= 3. * pow(k, 3.0) * (4. * pow(1. / k - dj[j], 2.0) * pow(k, -2.0) - pow(pow(k, -2.0) + pow(R_n, 2.0) - pow(dj[j], 2.0), 2.0)) / (16. * a * R_n * dj[j]);
            }
            else { // bubble fully outside the patch, should always be false
                Pi_temp = 0.;
                LaplPi_temp = 0.;
                cout << "rj[j] = " << rj[j] << ", R_n = " << R_n << ", dj[j] = " << dj[j] << ", k^-1 = " << 1. / k << endl;
            }
            //cout << "Pi_temp = " << Pi_temp << ", LaplPi_temp = " << LaplPi_temp << endl;
            Pi_s += Pi_temp;
            LaplPi += LaplPi_temp;
        }

        //cout << "anisotropic stress end\n";

        // compute v 
        for (int j = 0; j < jb; j++) {
            v_temp = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]]; // uncollided part
            //cout << "boundary = " << boundary_temp << endl;
            for (int jc = 0; jc < gamma_w_c[j].size(); jc++) {
#ifdef SCEN_A
                v_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#else
                // (scenario B: fragment removed) v_temp -= dFnotj[j][jc + jtn[j] + 1][1] * gamma_w_c[j][jc];
#endif
            }
            v_temp *= -Vfrac(rj[j], dj[j], k) / a;
            v += v_temp;
        }

        // compute dN/dt corrected by perturbations in the patch - assume that perturbations OUTSIDE can be also approximated by the values inside 
        dNdt = 4. * PI / 3. * Gamma(t) * pow(a, 3.0) * (1. + Phi - 3. * Psi) * pow(k, -3.0);
        R_out = 0;
        for (int j = jt - 1; j >= 0; j--) {
            R_out += (dt / at[j][1]) * sqrt(abs(1. + 2. * phiN[j][1] + 2. * psiN[j][1]));
            dNdt += 4 * PI * dt * Gamma(taut[j][0]) * pow(at[j][1], 3.0) * (1. + phiN[j][1] - 3. * psiN[j][1]) * pow(1. / k + R_out, 2.0) * (1. + Phi + Psi) / a;
        }

        //cout << setprecision(8) << t << "   " << dNdt << "   " << dNdt2 << "   " << (dNdt - dNdt2) / dNdt2 << "   " << Phi << endl;

        // compute pd including perturbations - perturbations outside patch taken as equal to those inside
        ptot = 0.0;
        for (int jd = 0; jd < jdmax; jd++) {
            d = dd * jd;
            p = 0.;
            if (1.0 / k >= d) {
                p = 4.0 * PI * Gamma(t) * pow(a, 3.0) * pow(d, 2.0) * (1. - 2. * Phi) / dNdt;
            }
            // distribution for bubbles entering our volume at jt from outside
            else if ((1.0 / k) + radius_pert(taut[jt][1], taut[0][1], jt, 0, phiN, at) > d) {
                rad_at_t = d - 1.0 / k;
                for (int i = jt - 1; rad_at_t > 0; i--) {
                    rad_at_t -= sqrt(abs((1.0 + 2. * phiN[i][1] + 2. * psiN[i][1]))) * dt / at[i][1];
                    jtn_0 = i;
                    if (i == 0) {
                        break;
                    }
                }
                tau_n = taut[jtn_0][1];
                t_n = findrootG(tau_n, taut[1][0] - taut[0][0], taut); // cosmic nucleation time
                a_n = at[jtn_0][1];
                phi_n = phiN[jtn_0][1];
                p = 4.0 * PI * Gamma(t_n) * (pow(a_n, 4.0) / at[jt][1]) * pow(d, 2.0) * (1. - 2. * phi_n) * (1. + 2. * Phi) / dNdt; // be careful with integrating \delta(R(t;t_n))
            }
            ptot += p;
            tmppd[jd][0] = d;
            tmppd[jd][1] = dd * ptot;
            tmppd[jd][2] = p;
        }
        deltapd.push_back(tmppd);


        // try to generate a bubble
        if (jb < J&& dt* dNdt < 0.1) { // simple method should be accurate when probability of nucleating more than 1 bubble at the single timestep is sufficiently low
            if (dt * dNdt > randomreal(0.0, 1.0, mt)) {
                //cout << "nucleating bubble\n";
                tauj.push_back(taut[jt][1]);
                dj.push_back(findrootG(randomreal(0.0, tmppd[jdmax - 1][1], mt), 0.001, tmppd));
                rj.push_back(0.0); // bubble radius for bubbles inside, for bubbles outside radius = rj + dj - 1/k
                if (dj[jb] <= 1. / k) { // bubble nucleated inside
                    //cout << "inside\n";
                    jtn.push_back(jt);
                    gamma_w_c[jb].reserve(at.size() - jtn[jb] - 1); // reserve space for gamma_w_c, -1 because we forbid collision at nucleation time
                }
                else { // bubble nucleated outside - in the approximation where perturbations does influence its nucleation and growth before entering the patch
                    //cout << "outside\n";
                    rad_at_t = dj[jb] - 1.0 / k;
                    for (int i = jt - 1; rad_at_t > 0; i--) {
                        rad_at_t -= sqrt(abs((1.0 + 2. * phiN[i][1] + 2. * psiN[i][1]))) * dt / at[i][1];
                        jtn_0 = i;
                        if (i == 0) {
                            break;
                        }
                    }
                    //cout << jt << "   " << jtn_0 << endl;;
                    jtn.push_back(jtn_0);
                    rad_at_t = sqrt(abs((1.0 + 2. * phiN[jtn_0][1] + 2. * psiN[jtn_0][1]))) * dt / at[jtn_0 + 1][1]; // bubble radius right after nucleation
                    // compute the evolution of the gamma factor before the bubble enters the patch
                    gamma_w_c[jb].reserve(at.size() - jtn[jb] - 1); // reserve space for gamma_w_c, -1 because we forbid collision at nucleation time
                    gamma_uncol = rhoV0 * rad_at_t * at[jtn_0 + 1][1] / 2.; // gamma factor right after nucleation
                    gamma_w_c[jb].emplace_back(gamma_uncol);
                    for (int it = jtn_0 + 2; it <= jt; it++) {
                        //cout << it << endl;
                        rad_at_t += sqrt(abs(1.0 + 2. * phiN[it - 1][1] + 2. * psiN[it - 1][1])) * dt / at[it][1]; // radius growth at it; phiN taken from previous timestep because cannot proceed otherwise
                        //cout << "a\n";
                        for (int itc = jtn_0 + 1; itc < it; itc++) { // loop over already collided times (before it)
                            gamma_w_c[jb][itc - jtn_0 - 1] -= (dt / at[it][1]) * (2. * (1 + phiN[it - 1][1] + psiN[it - 1][1]) * gamma_w_c[jb][itc - jtn_0 - 1] / rad_at_t + 3. * (at[it][1] * Ht[it][1] - (psiN[it - 1][1] - psiN[it - 2][1]) / (dt / at[it][1])) * gamma_w_c[jb][itc - jtn_0 - 1]);
                        }
                        //cout << "b\n";
                        gamma_uncol += (dt / at[it][1]) * (at[it][1] * rhoV0 * (1 + phiN[it - 1][1]) - 2. * (1 + phiN[it - 1][1] + psiN[it - 1][1]) * gamma_uncol / rad_at_t - 3. * (at[it][1] * Ht[it][1] - (psiN[it - 1][1] - psiN[it - 2][1]) / (dt / at[it][1])) * gamma_uncol);
                        gamma_w_c[jb].emplace_back(gamma_uncol);
                    }
                }
                //outfileBub << jt << "   " << dj[jb] << endl;

                jb++;
            }
        }

        else if (jb < J) { // if dN is too large, we may nucleate more than 1 bubble
            poisson_distribution<int> poisson(dt * dNdt);
            Nbubbles = poisson(mt);
            for (int j = 0; j < Nbubbles; j++) {
                if (jb < J) { // have to keep it like that for now
                    //cout << "nucleating bubble\n";
                    tauj.push_back(taut[jt][1]);
                    dj.push_back(findrootG(randomreal(0.0, tmppd[jdmax - 1][1], mt), 0.001, tmppd));
                    rj.push_back(0.0); // bubble radius for bubbles inside, for bubbles outside radius = rj + dj - 1/k
                    if (dj[jb] <= 1. / k) { // bubble nucleated inside
                        //cout << "inside\n";
                        jtn.push_back(jt);
                        gamma_w_c[jb].reserve(at.size() - jtn[jb] - 1); // reserve space for gamma_w_c, -1 because we forbid collision at nucleation time
                    }
                    else { // bubble nucleated outside - in the approximation where perturbations does influence its nucleation and growth before entering the patch
                        //cout << "outside\n";
                        rad_at_t = dj[jb] - 1.0 / k;
                        for (int i = jt - 1; rad_at_t > 0; i--) {
                            rad_at_t -= sqrt(abs((1.0 + 2. * phiN[i][1] + 2. * psiN[i][1]))) * dt / at[i][1];
                            jtn_0 = i;
                            if (i == 0) {
                                break;
                            }
                        }
                        //cout << jt << "   " << jtn_0 << endl;;
                        jtn.push_back(jtn_0);
                        rad_at_t = sqrt(abs((1.0 + 2. * phiN[jtn_0][1] + 2. * psiN[jtn_0][1]))) * dt / at[jtn_0 + 1][1]; // bubble radius right after nucleation
                        // compute the evolution of the gamma factor before the bubble enters the patch
                        gamma_w_c[jb].reserve(at.size() - jtn[jb] - 1); // reserve space for gamma_w_c, -1 because we forbid collision at nucleation time
                        gamma_uncol = rhoV0 * rad_at_t * at[jtn_0 + 1][1] / 2.; // gamma factor right after nucleation
                        gamma_w_c[jb].emplace_back(gamma_uncol);
                        for (int it = jtn_0 + 2; it <= jt; it++) {
                            //cout << it << endl;
                            rad_at_t += sqrt(abs(1.0 + 2. * phiN[it - 1][1] + 2. * psiN[it - 1][1])) * dt / at[it][1]; // radius growth at it; phiN taken from previous timestep because cannot proceed otherwise
                            //cout << "a\n";
                            for (int itc = jtn_0 + 1; itc < it; itc++) { // loop over already collided times (before it)
                                gamma_w_c[jb][itc - jtn_0 - 1] -= (dt / at[it][1]) * (2. * (1 + phiN[it - 1][1] + psiN[it - 1][1]) * gamma_w_c[jb][itc - jtn_0 - 1] / rad_at_t + 3. * (at[it][1] * Ht[it][1] - (psiN[it - 1][1] - psiN[it - 2][1]) / (dt / at[it][1])) * gamma_w_c[jb][itc - jtn_0 - 1]);
                            }
                            //cout << "b\n";
                            gamma_uncol += (dt / at[it][1]) * (at[it][1] * rhoV0 * (1 + phiN[it - 1][1]) - 2. * (1 + phiN[it - 1][1] + psiN[it - 1][1]) * gamma_uncol / rad_at_t - 3. * (at[it][1] * Ht[it][1] - (psiN[it - 1][1] - psiN[it - 2][1]) / (dt / at[it][1])) * gamma_uncol);
                            gamma_w_c[jb].emplace_back(gamma_uncol);
                        }
                    }
                    //outfileBub << jt << "   " << dj[jb] << endl;

                    jb++;
                }
            }
        }

        // compute the false vacuum fraction
        FS = 1.0;
        for (int j = 0; j < jb; j++) {
            rj[j] += sqrt(abs(1.0 + 2. * Psi + 2. * Phi)) * dt / a;
            // rj[j] += (1.0 + Phi + Psi) * dt / a;
            FS *= 1.0 - Vfrac(rj[j], dj[j], k);
        }
        rhoV = rhoV0 * FS * FW[jt][1];

        deltarhoV0 = deltarhoV; // in previous timestep
        deltarhoV = rhoV - rhoVb;

        // full system in NG
        dPsi = dt * (-H * Phi - 4 * PI * a * v);

        deltarhoR += -(deltarhoV - deltarhoV0) + 3.0 * (rho + P) * dPsi + (boundary - 3 * H * (deltarho + deltaP)) * dt;
        Psi += dPsi;

        Phi = Psi - 8 * PI * a * a * Pi_s;

        // delta_C in a smart way incorporating the anisotropic stress
        deltarho_C += (boundary + 2. * H * LaplPi - 3. * H * deltarho_C) * dt;

        deltarho = deltarhoR + deltarhoV;
        deltaP = deltarhoR / 3.0 - deltarhoV;

        tmp[0] = t;
        tmp[1] = rhoV / rhoV0;
        F.push_back(tmp);

        //outfile << "   " << rhoV / rhoV0 << endl;

        tmp[1] = deltarho / rho;
        deltaN.push_back(tmp);

        tmp[1] = Phi;
        phiN.push_back(tmp);

        tmp[1] = Psi;
        psiN.push_back(tmp);

        tmp[1] = v;
        vN.push_back(tmp);

        tmp[1] = Psi - a * H * v / (rho + P);
        R.push_back(tmp);

        tmp[1] = boundary;
        Boundary.push_back(tmp);

        tmp[1] = Pi_s;
        Pi.push_back(tmp);

        tmp[1] = LaplPi;
        Lapl_Pi.push_back(tmp);


        tmp[1] = deltarho_C / rho;
        deltaC.push_back(tmp);

        tmp[1] = (dNdt - N[jt][2]) / N[jt][2];
        dNdttab.push_back(tmp);

    }
    //outfile.close();
    //outfileBub.close();
}


// time of horizon reentry of scale k
#endif
double findtk(double k, double tkmax, vector<vector<double> > &at, vector<vector<double> > &Ht) {
    vector<vector<double> > aH;
    vector<double> tmp(2);
    for (int jt = 0; jt < at.size(); jt++) {
        if (at[jt][0] > tkmax) {
            if (at[jt][1]*Ht[jt][1] < k) {
                return at[jt][0];
            }
        }
    }
    return at[at.size()-2][0];
}

// expected number of bubbles in sphere of radius 1/k
vector<vector<double> > Nbark(function<double(double)> Gamma, const double k, vector<vector<double> > &Ft, vector<vector<double> > &taut, vector<vector<double> > &at) {
    const double dt = at[1][0] - at[0][0];
    
    double t, tau, Np, N = 0.0, dNdt = 0.0;
    double Q0 = 0., Q1 = 0., Q2 = 0., Q3 = 0., e00 = 0., e01 = 0., e02 = 0., e03 = 0.;
    int jN = 0; bool Nfrozen = false;
    vector<double> tmp(3);
    vector<vector<double> > Nt;
    for (int jt = 0; jt < at.size(); jt++) {
        t = at[jt][0];
        tau = taut[jt][1];
        
        Np = N;
        if (!Nfrozen) {
            while (jN <= jt && jN < (int)taut.size()) {
                double gj = Gamma(taut[jN][0]) * pow(at[jN][1], 3.0);
                double uj = 1.0 / k - taut[jN][1];
                double m1 = gj * uj, m2 = m1 * uj, m3 = m2 * uj;
                Q0 += gj; Q1 += m1; Q2 += m2; Q3 += m3;
                if (jN == 0) { e00 = gj; e01 = m1; e02 = m2; e03 = m3; }
                jN++;
            }
            double gN = Gamma(taut[jt][0]) * pow(at[jt][1], 3.0);
            double uN = 1.0 / k - taut[jt][1];
            double n1 = gN * uN, n2 = n1 * uN, n3 = n2 * uN;
            double P0 = Q0 - 0.5 * (e00 + gN), P1 = Q1 - 0.5 * (e01 + n1);
            double P2 = Q2 - 0.5 * (e02 + n2), P3 = Q3 - 0.5 * (e03 + n3);
            N = 4.0 * PI / 3.0 * dt * (((P0 * tau + 3.0 * P1) * tau + 3.0 * P2) * tau + P3);
            double R0 = Q0 - gN, R1 = Q1 - n1, R2 = Q2 - n2;
            dNdt = 4.0 * PI / 3.0 * Gamma(t) * pow(at[jt][1] / k, 3.0)
                 + 4.0 * PI * dt * ((R0 * tau + 2.0 * R1) * tau + R2) / at[jt][1];
            if (!std::isfinite(N) || N > 1e7) { N = 1e7; Nfrozen = true; } // clamp: a huge/overflowed count means percolation is complete, mean-field F->0
            if (!std::isfinite(dNdt)) { dNdt = 0.; }
        }
        else { dNdt = 0.; } // frozen: only reached through N >= J checks
        
        tmp[0] = t;
        tmp[1] = N;
        tmp[2] = dNdt;
        Nt.push_back(tmp);
    }
    
    return Nt;
}


// computes the characteristic bubble radius
double Rstar(function<double(double)> Gamma, vector<vector<double> > &Ft, vector<vector<double> > &at, double tp) {
    const double dt = at[1][0] - at[0][0];
    
    int jt = 0;
    double Rstar = 0.0;
    while (at[jt][0] < tp) {
        Rstar += dt*Ft[jt][1]*Gamma(at[jt][0])*pow(at[jt][1],3.0);
        jt++;
    }
    Rstar += (tp - at[jt-1][0])*Ft[jt][1]*Gamma(at[jt][0])*pow(at[jt][1],3.0);
    Rstar = pow(Rstar/pow(at[jt-1][1] + (tp - at[jt-1][0])*(at[jt][1]-at[jt-1][1]),3.0), -1.0/3.0);
    return Rstar;
}


// finds the time range where the computation should be performed
vector<double> findtrange(function<double(double)> Gamma, double Nbarmin, double Fmin) {
    vector<double> trange(2);
    vector<vector<double> > Ft, taut, at, Ht, rhoRt, rhoVt, ttau;
    vector<double> tmp(2);
    
    int jtmax = 6000;
    double dt = 0.001;
    tmp = averageevolution(Gamma, -3.0, jtmax, dt, Ft, taut, ttau, at, Ht, rhoRt, rhoVt);
        
    double kmax = tmp[0];
        
    vector<vector<double> > Nk = Nbark(Gamma, kmax, Ft, taut, at);
        
    vector<vector<double> > Nt(jtmax, vector<double> (2,0.0));
    for (int jt = 0; jt < jtmax; jt++) {
        Nt[jt][0] = Nk[jt][0];
        Nt[jt][1] = Nk[jt][1];
    }
    
    vector<vector<double> > Tt(jtmax, vector<double> (2,0.0));
    for (int jt = 0; jt < jtmax; jt++) {
        Tt[jt][0] = Ft[jt][0];
        Tt[jt][1] = 1-Ft[jt][1];
    }
    
    trange[0] = findrootG(Nbarmin, dt, Nt);
    trange[1] = findrootG(1.0-Fmin, dt, Tt);
    
    return trange;
}

// the false vacuum fraction neglecting the first J bubbles - 2d integral - modified precision of integration over pd
vector<vector<double>> Fk2(vector<vector<double>>& Nk, vector<vector<vector<double>>>& pd, const double k, int J, vector<vector<double>>& taut)
{
    // PATCHED: CL_DDPREC overrides the d-integration stride (default 1, the
    // original hard-coded value). See patch_ddprec.py. Must divide jdmax.
    static int dd_prec_cached = -1;
    if (dd_prec_cached < 0) {
        const char* e_dp = getenv("CL_DDPREC");
        dd_prec_cached = e_dp ? atoi(e_dp) : 1;
        if (dd_prec_cached < 1) dd_prec_cached = 1;
        if (!pd.empty() && !pd[0].empty()) {
            int jdm = (int)pd[0].size();
            if (jdm % dd_prec_cached != 0) {
                cerr << "FATAL: CL_DDPREC=" << dd_prec_cached << " does not divide jdmax="
                     << jdm << "; the d-integration would be biased." << endl;
                exit(2);
            }
        }
        if (dd_prec_cached != 1)
            cerr << "CL_DDPREC=" << dd_prec_cached << " (Fk2 d-stride; default 1)" << endl;
    }
    const int dd_prec = dd_prec_cached;
    const double dt = taut[1][0] - taut[0][0];
    const double dd = dd_prec * (pd[0][1][0] - pd[0][0][0]);

    double t, tau, tauj, Nt, t_jc;
    vector<double> tmp(2);
    vector<vector<double> > F;
    bool jc_reached = 0;
    bool Fk_saturated = 0; // once exp(-Nt) underflows, F stays 0: skip the expensive double sum
    for (int jt = 0; jt < taut.size(); jt++) {
        tau = taut[jt][1];
        t = taut[jt][0];

        // integrate the region where Nbark > J
        Nt = 0.0;
        if (Fk_saturated) {
            Nt = 1000.0; // F = exp(-Nt) = 0 to double precision, and Nt is monotonic
        }
        else if (jc_reached == 0) {
            if (g_jt_split >= 0 ? (jt >= g_jt_split) : (Nk[jt][1] >= J)) {
                jc_reached = 1;
                t_jc = jt;
            }
        }
        else {
            for (int j = t_jc; j < jt; j++) {
                if (pd[j].empty()) { continue; }
                if (Nt > 47.) { break; } // F = exp(-Nt) is already zero to double precision
                tauj = taut[j][1];
                for (int jd = 0; jd < pd[0].size(); jd += dd_prec) {
                    Nt += dt * dd * Nk[j][2] * pd[j][jd][2] * Vfrac(radius(tau, tauj), pd[j][jd][0], k);
                }
            }
            if (!std::isfinite(Nt) || Nt > 46.0 || (jt < (int)pd.size() && pd[jt].empty())) { Nt = 1000.0; Fk_saturated = 1; } // F=exp(-Nt)=0 at percolation; guard against inf*0=nan from overflowed dN/dt
        }

        tmp[0] = t;
        tmp[1] = exp(-Nt);
        F.push_back(tmp);
    }
    return F;
}

// the evolution of wall gamma factor (times sigma) before collision obtained by solving (2.5) from 2305.04924
// we approximate the \sqrt(1-1/gamma^2) term by 1, since it's only relevant for R~R_H, when gamma >> 1
// we additionally assume P_{fric} << \Delta V and we set \Delta V to 1 for the purpose of computing gamma*sigma
vector<vector<double>> gamma_w_fun(vector<vector<double>>& taut, vector<vector<double>>& at, vector<vector<double>>& Ht, const double rhoV0, const int jtn_cut)
{
    // flat table: gamma_w_vec[jt_n][jt - jt_n] = sigma*gamma of an uncollided wall
    vector<vector<double>> gamma_w_vec;
    double gamma, dR, R_n;
    int jt_row_end = ((int)taut.size() < jtn_cut + 51) ? (int)taut.size() : (jtn_cut + 51);
    for (int jt_n = 0; jt_n < (int)taut.size() - 2; jt_n++) {
        if (jt_n > jtn_cut) { gamma_w_vec.push_back(vector<double>()); continue; }
        vector<double> row;
        row.reserve(jt_row_end - jt_n);
        row.push_back(0.); // R(t_n;t_n) = 0
        gamma = rhoV0 * radius(taut[jt_n + 1][1], taut[jt_n][1]) * at[jt_n + 1][1] / 2.;
        row.push_back(gamma);
        for (int jt = jt_n + 2; jt < jt_row_end; jt++) {
            dR = taut[jt][1] - taut[jt - 1][1];
            R_n = radius(taut[jt][1], taut[jt_n][1]);
            gamma += dR * (at[jt][1] * rhoV0 - (2 * gamma / R_n) * (1 + 3 * R_n * at[jt][1] * Ht[jt][1] / 2));
            row.push_back(gamma);
        }
        gamma_w_vec.push_back(std::move(row));
    }
    // last two nucleation times, kept for index alignment
    vector<double> row1;
    row1.push_back(0.);
    row1.push_back(rhoV0 * radius(taut[taut.size() - 1][1], taut[taut.size() - 2][1]) * at[taut.size() - 1][1] / 2.);
    gamma_w_vec.push_back(std::move(row1));
    gamma_w_vec.push_back(vector<double>(1, 0.));
    return gamma_w_vec;
}

// gamma(jtmax, jtn, jtc), where jtc represents the collision time and jtmax gives the t at which gamma is measured
vector<double> gamma_c_at_t(const int jtmax, const int jtn, vector<vector<double>>& taut, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& gamma_w_vec)
{
    vector<double> gamma_c;
    double gamma, gamma0, dR, R_n;

    // gamma_c.push_back(0.); // no collision happens at t_c = t_n

    // the uncollided-wall table gamma_w_vec[jtn] is only stored over a finite window (and is
    // empty past the transition). Clamp jtmax to that window so we never index outside it, e.g.
    // when j_c is only reached after nucleation has ended (very small L / large J).
    const int gwsz = (int)gamma_w_vec[jtn].size();
    if (gwsz <= 1) { return gamma_c; } // no uncollided wall stored for this nucleation time: no fragments
    int jtcap = jtmax;
    if (jtcap - jtn > gwsz - 1) { jtcap = jtn + gwsz - 1; }

    // all collision fragments share the same per-step decay factor, so
    // gamma_c(jtc) = gamma_free(jtc) * Prod_{jt = jtc+1}^{jtmax} f(jt): one backward sweep
    gamma_c.assign(jtcap > jtn ? jtcap - jtn : 0, 0.);
    double P = 1.0;
    for (int jtc = jtcap; jtc >= jtn + 1; jtc--) {
        gamma_c[jtc - jtn - 1] = gamma_w_vec[jtn][jtc - jtn] * P;
        dR = taut[jtc][1] - taut[jtc - 1][1];
        R_n = radius(taut[jtc][1], taut[jtn][1]);
        P *= (1. - dR * (2. / R_n) * (1 + 3 * R_n * at[jtc][1] * Ht[jtc][1] / 2));
    }

    return gamma_c;
}

// compute the evolution of the boundary term sourced by j>J bubbles
vector<vector<double>> boundary_term_fun(function<double(double)> Gamma, const double k, int J, vector<vector<double>>& Nk, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& taut, vector<vector<double>>& Ft, vector<vector<double>>& gamma_w_vec)
{
    vector<vector<double>> boundary_vec(taut.size());
    vector<double> tmp(2);
    double Rtt0, Rttn, Rt0tn; // R(t; t_*), R(t; t_n), R(t_*; t_n)
    double gamma0, dR;
    double dt = taut[1][0] - taut[0][0];
    double energy_sum;
    vector<vector<double> > dF;

    tmp[0] = Ft[0][0];
    tmp[1] = 0;
    dF.push_back(tmp);

    for (int jtF = 1; jtF < Ft.size(); jtF++) {
        tmp[0] = Ft[jtF][0];
        tmp[1] = Ft[jtF][1] - Ft[jtF - 1][1];
        dF.push_back(tmp);
    }

    // boundary term = 0 before J = j_c is reached
    tmp[1] = 0;
    int jt = 0;
    const int jt_split = split_index(Nk, J);
    while (jt < jt_split) {
        tmp[0] = Nk[jt][0];
        boundary_vec[jt] = tmp;
        jt++;
    }
    int jt0 = jt; // point to the start of approximation

    // initialize the rest of boundary_vec with 0's
    while (jt < taut.size()) {
        tmp[0] = Nk[jt][0];
        boundary_vec[jt] = tmp;
        jt++;
    }

    // it is better to perform large loop over the nucleation time since it's easier to control the evolution of Lorentz factor
    // when the nucleation time remains fixed
    vector<double> gamma_w_c;
    double S_c = 0.;
    for (int jt_n = 0; jt_n < jt0; jt_n++) {
        gamma_w_c = gamma_c_at_t(jt0, jt_n, taut, at, Ht, gamma_w_vec); // gamma(t_*, t_n, t_n < t_c <= t_*)[jtc] (jtc = 0 for t_c = t_n + dt or jt_n + 1)
        S_c = 0.;
        for (int i0 = 0; i0 < (int)gamma_w_c.size(); i0++) { S_c += gamma_w_c[i0] * dF[jt_n + i0 + 1][1]; }
        const double GA3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);
        Rt0tn = radius(taut[jt0][1], taut[jt_n][1]);

        //jt = jt0 gives 0 bc R(t, t_*) = 0
        for (jt = jt0 + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
            Rtt0 = radius(taut[jt][1], taut[jt0][1]);
#ifdef SCEN_A
            S_c -= dR * (2. * S_c / Rttn) * (1 + 3 * Rttn * at[jt][1] * Ht[jt][1] / 2);
#endif
            if (Ft[jt][1] > 1e-10 && (jt - jt_n) < (int)gamma_w_vec[jt_n].size()) {
                S_c += gamma_w_vec[jt_n][jt - jt_n] * dF[jt][1];
            }
#ifdef SCEN_A
            energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n] : 0.) - S_c;
#else
            energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n] : 0.);
#endif

            if (Rtt0 <= 2. / k) { // Theta function
                boundary_vec[jt][1] += 3 * PI * pow(k, 3.0) / (4 * pow(at[jt][1], 2.0)) * Rtt0 * (2. / k - Rtt0) * dt * (Rttn + Rt0tn) * (2. / k + Rttn + Rt0tn) * GA3n * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
            }
            else {
                ; // outside the kernel support: no contribution
            }
        }
    }



    return boundary_vec;
}

// compute the evolution of the laplacian of the anisotropic stress sourced by j>J bubbles
vector<vector<double>> LaplPi_term_fun(function<double(double)> Gamma, const double k, int J, vector<vector<double>>& Nk, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& taut, vector<vector<double>>& Ft, vector<vector<double>>& gamma_w_vec)
{
    vector<vector<double>> LaplPi_vec(taut.size());
    vector<double> tmp(2);
    double Rtt0, Rttn, Rt0tn; // R(t; t_*), R(t; t_n), R(t_*; t_n)
    double gamma0, dR;
    double dt = taut[1][0] - taut[0][0];
    double energy_sum;
    vector<vector<double> > dF;

    tmp[0] = Ft[0][0];
    tmp[1] = 0;
    dF.push_back(tmp);

    for (int jtF = 1; jtF < Ft.size(); jtF++) {
        tmp[0] = Ft[jtF][0];
        tmp[1] = Ft[jtF][1] - Ft[jtF - 1][1];
        dF.push_back(tmp);
    }

    // LaplPi term = 0 before J = j_c is reached
    tmp[1] = 0;
    int jt = 0;
    const int jt_split = split_index(Nk, J);
    while (jt < jt_split) {
        tmp[0] = Nk[jt][0];
        LaplPi_vec[jt] = tmp;
        jt++;
    }
    int jt0 = jt; // point to the start of approximation

    // initialize the rest of LaplPi_vec with 0's
    while (jt < taut.size()) {
        tmp[0] = Nk[jt][0];
        LaplPi_vec[jt] = tmp;
        jt++;
    }

    // it is better to perform large loop over the nucleation time since it's easier to control the evolution of Lorentz factor
    // when the nucleation time remains fixed
    vector<double> gamma_w_c;
    double S_c = 0.;
    for (int jt_n = 0; jt_n < jt0; jt_n++) {
        gamma_w_c = gamma_c_at_t(jt0, jt_n, taut, at, Ht, gamma_w_vec); // gamma(t_*, t_n, t_n < t_c <= t_*)[jtc] (jtc = 0 for t_c = t_n + dt or jt_n + 1)
        S_c = 0.;
        for (int i0 = 0; i0 < (int)gamma_w_c.size(); i0++) { S_c += gamma_w_c[i0] * dF[jt_n + i0 + 1][1]; }
        const double GA3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);
        Rt0tn = radius(taut[jt0][1], taut[jt_n][1]);

        //jt = jt0 gives 0 bc R(t, t_*) = 0
        for (jt = jt0 + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
            Rtt0 = radius(taut[jt][1], taut[jt0][1]);
#ifdef SCEN_A
            S_c -= dR * (2. * S_c / Rttn) * (1 + 3 * Rttn * at[jt][1] * Ht[jt][1] / 2);
#endif
            if (Ft[jt][1] > 1e-10 && (jt - jt_n) < (int)gamma_w_vec[jt_n].size()) {
                S_c += gamma_w_vec[jt_n][jt - jt_n] * dF[jt][1];
            }
#ifdef SCEN_A
            energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n] : 0.) - S_c;
#else
            energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n] : 0.);
#endif

            if (Rtt0 <= 2 / k) { // walls still crossing the patch surface
                LaplPi_vec[jt][1] += 3 * PI * pow(k, 3.0) / (4 * pow(at[jt][1], 1.0)) * GA3n * (1. / Rttn) * (1./6.) * Rtt0 * Rtt0 * dt * pow(Rttn + Rt0tn, 2.0) * (6. * pow(k, -2.0) + 6. * Rt0tn / k - Rtt0 * (Rttn + Rt0tn)) * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
            }
            else { // walls swept past the patch: enclosing-population contribution (continuous at Rtt0 = 2/k)
                LaplPi_vec[jt][1] += 4. * PI / (at[jt][1] * Rttn) * pow(Rt0tn + 1. / k, 3.0) * dt * GA3n * energy_sum;
            }
        }
    }



    return LaplPi_vec;
}

// compute the evolution of the scalar velocity potential term sourced by j>J bubbles
vector<vector<double>> v_term_fun(function<double(double)> Gamma, const double k, int J, vector<vector<double>>& Nk, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& taut, vector<vector<double>>& Ft, vector<vector<double>>& gamma_w_vec)
{
    vector<vector<double>> v_vec(taut.size());
    vector<double> tmp(2);
    double Rtt0, Rttn, Rt0tn; // R(t; t_*), R(t; t_n), R(t_*; t_n)
    double gamma0, dR;
    double dt = taut[1][0] - taut[0][0];
    double energy_sum;
    vector<vector<double> > dF;

    tmp[0] = Ft[0][0];
    tmp[1] = 0;
    dF.push_back(tmp);

    for (int jtF = 1; jtF < Ft.size(); jtF++) {
        tmp[0] = Ft[jtF][0];
        tmp[1] = Ft[jtF][1] - Ft[jtF - 1][1];
        dF.push_back(tmp);
    }

    // v = 0 before J = j_c is reached
    tmp[1] = 0;
    int jt = 0;
    const int jt_split = split_index(Nk, J);
    while (jt < jt_split) {
        tmp[0] = Nk[jt][0];
        v_vec[jt] = tmp;
        jt++;
    }
    int jt0 = jt; // point to the start of approximation

    // initialize the rest of boundary_vec with 0's
    while (jt < taut.size()) {
        tmp[0] = Nk[jt][0];
        v_vec[jt] = tmp;
        jt++;
    }

    // it is better to perform large loop over the nucleation time since it's easier to control the evolution of Lorentz factor
    // when the nucleation time remains fixed
    vector<double> gamma_w_c;
    double S_c = 0.;
    for (int jt_n = 0; jt_n < jt0; jt_n++) { //loop over nucleation times before bubble j_c nucleates
        gamma_w_c = gamma_c_at_t(jt0, jt_n, taut, at, Ht, gamma_w_vec); // gamma(t_*, t_n, t_n < t_c <= t_*)[jtc] (jtc = 0 for t_c = t_n + dt or jt_n + 1)
        S_c = 0.;
        for (int i0 = 0; i0 < (int)gamma_w_c.size(); i0++) { S_c += gamma_w_c[i0] * dF[jt_n + i0 + 1][1]; }
        const double GA3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);
        Rt0tn = radius(taut[jt0][1], taut[jt_n][1]);

        //jt = jt0 gives 0 bc R(t, t_*) = 0
        for (jt = jt0 + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
            Rtt0 = radius(taut[jt][1], taut[jt0][1]);
#ifdef SCEN_A
            S_c -= dR * (2. * S_c / Rttn) * (1 + 3 * Rttn * at[jt][1] * Ht[jt][1] / 2);
#endif
            if (Ft[jt][1] > 1e-10 && (jt - jt_n) < (int)gamma_w_vec[jt_n].size()) {
                S_c += gamma_w_vec[jt_n][jt - jt_n] * dF[jt][1];
            }
#ifdef SCEN_A
            energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n] : 0.) - S_c;
#else
            energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n] : 0.);
#endif

            if (Rtt0 <= 2 / k) { // walls still crossing the patch surface
                v_vec[jt][1] -= PI * k / (24 * at[jt][1]) * pow(Rtt0, 3.0) * ( (3. * Rttn + Rt0tn) * (6. + k * Rt0tn * (6. + k * Rt0tn)) - (Rttn + 3. * Rt0tn) * k * k * Rttn * Rttn ) * dt * GA3n * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
            }
            else { // walls swept past the patch: enclosed volume fraction is 1 (continuous at Rtt0 = 2/k)
                v_vec[jt][1] -= 4. * PI / (3. * at[jt][1]) * (pow(Rttn, 3.0) - pow(Rt0tn + 1. / k, 3.0)) * dt * GA3n * energy_sum;
            }
        }
    }

    for (int jt_n = jt0; jt_n < taut.size(); jt_n++) { // loop over times after bubble j_c is nucleated
        if (gamma_w_vec[jt_n].empty()) { break; } // no nucleation once the false vacuum is gone
        S_c = 0.;
        const double GA3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);

        for (jt = jt_n + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
#ifdef SCEN_A
            S_c -= dR * (2. * S_c / Rttn) * (1 + 3 * Rttn * at[jt][1] * Ht[jt][1] / 2);
#endif
            if (Ft[jt][1] > 1e-10 && (jt - jt_n) < (int)gamma_w_vec[jt_n].size()) {
                S_c += gamma_w_vec[jt_n][jt - jt_n] * dF[jt][1];
            }
#ifdef SCEN_A
            energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n] : 0.) - S_c;
#else
            energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n] : 0.);
#endif

            v_vec[jt][1] -= 4. * PI / (3. * at[jt][1]) * pow(Rttn, 3.0) * dt * GA3n * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
        }
    }

    return v_vec;
}

// compute the evolution of the anisotropic stress scalar potential sourced by j>J bubbles
vector<vector<double>> Pi_term_fun(function<double(double)> Gamma, const double k, int J, vector<vector<double>>& Nk, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& taut, vector<vector<double>>& Ft, vector<vector<double>>& gamma_w_vec)
{
    vector<vector<double>> Pi_vec(taut.size());
    vector<double> tmp(2);
    double Rtt0, Rttn, Rt0tn; // R(t; t_*), R(t; t_n), R(t_*; t_n)
    double gamma0, dR;
    double dt = taut[1][0] - taut[0][0];
    double energy_sum;
    vector<vector<double> > dF;

    tmp[0] = Ft[0][0];
    tmp[1] = 0;
    dF.push_back(tmp);

    for (int jtF = 1; jtF < Ft.size(); jtF++) {
        tmp[0] = Ft[jtF][0];
        tmp[1] = Ft[jtF][1] - Ft[jtF - 1][1];
        dF.push_back(tmp);
    }

    // v = 0 before J = j_c is reached
    tmp[1] = 0;
    int jt = 0;
    const int jt_split = split_index(Nk, J);
    while (jt < jt_split) {
        tmp[0] = Nk[jt][0];
        Pi_vec[jt] = tmp;
        jt++;
    }
    int jt0 = jt; // point to the start of approximation

    // initialize the rest of boundary_vec with 0's
    while (jt < taut.size()) {
        tmp[0] = Nk[jt][0];
        Pi_vec[jt] = tmp;
        jt++;
    }


    // it is better to perform large loop over the nucleation time since it's easier to control the evolution of Lorentz factor
    // when the nucleation time remains fixed
    vector<double> gamma_w_c;
    double S_c = 0.;
    for (int jt_n = 0; jt_n < jt0; jt_n++) { //loop over nucleation times before bubble j_c nucleates
        gamma_w_c = gamma_c_at_t(jt0, jt_n, taut, at, Ht, gamma_w_vec); // gamma(t_*, t_n, t_n < t_c <= t_*)[jtc] (jtc = 0 for t_c = t_n + dt or jt_n + 1)
        S_c = 0.;
        for (int i0 = 0; i0 < (int)gamma_w_c.size(); i0++) { S_c += gamma_w_c[i0] * dF[jt_n + i0 + 1][1]; }
        const double GA3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);
        Rt0tn = radius(taut[jt0][1], taut[jt_n][1]);

        //jt = jt0 gives 0 bc R(t, t_*) = 0
        for (jt = jt0 + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
            Rtt0 = radius(taut[jt][1], taut[jt0][1]);
#ifdef SCEN_A
            S_c -= dR * (2. * S_c / Rttn) * (1 + 3 * Rttn * at[jt][1] * Ht[jt][1] / 2);
#endif
            if (Ft[jt][1] > 1e-10 && (jt - jt_n) < (int)gamma_w_vec[jt_n].size()) {
                S_c += gamma_w_vec[jt_n][jt - jt_n] * dF[jt][1];
            }
#ifdef SCEN_A
            energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n] : 0.) - S_c;
#else
            energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n] : 0.);
#endif

            if (Rtt0 <= 2 / k) { // walls still crossing the patch surface
                Pi_vec[jt][1] += PI * k / (960 * at[jt][1]) * pow(Rtt0, 4.0) * (24. * (1. + k * Rt0tn) * (5. * Rttn + 4. * Rt0tn + Rt0tn * Rt0tn / Rttn) - k * k * (Rttn + Rt0tn) * (5. * Rttn * Rttn + 15. * Rttn * Rt0tn - 25. * Rt0tn * Rt0tn + 3. * pow(Rt0tn, 3.0) / Rttn) - 2. * k * k * pow(Rt0tn, 3.0) * (5. * Rttn - 3. * Rt0tn) / Rttn) * dt * GA3n * energy_sum; // power of a is due to integration over the cosmic (not conformal) time; the last bracket term makes this the exact position integral of the crossing kernel
            }
            else { // walls swept past the patch: enclosing population still sources Pi via the nonlocal projection (continuous at Rtt0 = 2/k)
                const double dstar = Rt0tn + 1. / k;
                Pi_vec[jt][1] += 2. * PI / (15. * at[jt][1] * Rttn) * (2. * pow(Rttn, 5.0) - pow(dstar, 3.0) * (5. * Rttn * Rttn - 3. * dstar * dstar - 3. / (k * k))) * dt * GA3n * energy_sum;
            }
        }
    }

    for (int jt_n = jt0; jt_n < taut.size(); jt_n++) { // loop over times after bubble j_c is nucleated
        if (gamma_w_vec[jt_n].empty()) { break; } // no nucleation once the false vacuum is gone
        S_c = 0.;
        const double GA3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);

        for (jt = jt_n + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
#ifdef SCEN_A
            S_c -= dR * (2. * S_c / Rttn) * (1 + 3 * Rttn * at[jt][1] * Ht[jt][1] / 2);
#endif
            if (Ft[jt][1] > 1e-10 && (jt - jt_n) < (int)gamma_w_vec[jt_n].size()) {
                S_c += gamma_w_vec[jt_n][jt - jt_n] * dF[jt][1];
            }
#ifdef SCEN_A
            energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n] : 0.) - S_c;
#else
            energy_sum = ((jt - jt_n) < (int)gamma_w_vec[jt_n].size() ? Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n] : 0.);
#endif

            Pi_vec[jt][1] += 4. * PI / (15. * at[jt][1]) * pow(Rttn, 4.0) * dt * GA3n * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
        }
    }

    return Pi_vec;
}

// CDF of nucleation distances
vector<vector<vector<double> > > ddist(function<double(double)> Gamma, const double k, int jdmax, vector<vector<double> > &Ft, vector<vector<double> > &taut, vector<vector<double> > &at, vector<vector<double> > &ttau) {

    const double dt = at[1][0] - at[0][0];
    vector<vector<double> > Nk = Nbark(Gamma, k, Ft, taut, at);

    double dmax = 1.0 / k + radius(taut[taut.size() - 1][1], taut[0][1]);
    // double dd = dmax / (1.0 * (jdmax - 1));
    int Nd_inside_patch = (int)(1. / (k * dmax) * (jdmax-1)) + 1; // # of steps in d between 0 and 1/k, in order to hit it exactly
    double dd = (1.0 / k) / Nd_inside_patch;
    cout << "Nd_inside_patch = " << Nd_inside_patch << endl;

    double tau_n, t_n, a_n, d, p, ptot;
    vector<vector<double> > tmp(jdmax, vector<double>(3));
    vector<vector<vector<double> > > Cd(taut.size()); // rows filled only while nucleation is possible
    for (int jt = 0; jt < taut.size(); jt++) {

        if (jt > 0 && Ft[jt][1] < 1e-12) { // nucleation impossible: row stays empty
            continue;
        }

        ptot = 0.0;
        for (int jd = 0; jd < jdmax; jd++) {
            d = dd * jd;

            p = 0.;
            // distribution for bubbles nucleating at jt
            if (1.0 / k  >= d) {
                p = 4.0 * PI * Gamma(taut[jt][0]) * pow(at[jt][1], 3.0) * pow(d, 2.0) / Nk[jt][2];
            }
            // distribution for bubbles entering our volume at jt from outside
            else if ((1.0 / k) + radius(taut[jt][1], taut[0][1]) > d) {
                tau_n = taut[jt][1] + 1. / k - d; // (conformal) nucleation time of a bubble nucleating at distance d and reaching V(k) at jt
                t_n = findrootG(tau_n,taut[1][0] - taut[0][0], taut); // cosmic nucleation time
                a_n = interpolate(t_n, at); 
                p = 4.0 * PI * Gamma(t_n) * (pow(a_n, 4.0) / at[jt][1]) * pow(d, 2.0) / Nk[jt][2]; // be careful with integrating \delta(R(t;t_n))
            }
            ptot += p;
            tmp[jd][0] = d;
            tmp[jd][1] = dd * ptot;
            tmp[jd][2] = p;
        }
        Cd[jt] = tmp;
    }
    return Cd;
}

// volume of intersection of two bubbles separated by distance d
double Vint(double d, double R, double r) {
    if (R+r > d && abs(R-r) < d) {
        return PI*pow(R+r-d,2.0)*(d*d + 2.0*d*r - 3.0*r*r + 2.0*d*R + 6.0*r*R - 3.0*R*R)/(12.0*d);
    }
    if (R+r > d && R-r >= d) {
        return 4.0*PI/3.0*pow(r,3.0);
    }
    if (R+r > d && r-R >= d) {
        return 4.0*PI/3.0*pow(R,3.0);
    }
    return 0.0;
}

double Vfrac(double rj, double dj, double k) {
    double Vk = 4.0*PI/3.0*pow(k,-3.0);
    return Vint(dj, max(0.0,dj-1.0/k)+rj, 1.0/k)/Vk;
}

double dArea(double rj, double dj, double k)
{
    double R = rj + max(0., dj - 1. / k);
    if (dj >= abs(R - 1. / k)) {
        return (3. / 4.) * (pow(k, 3.0) / dj) * (dj * dj - R * R - pow(k, -2.0));
    }
    else
        return 0;
}


// surface area of a bubble within a patch
double Sint2(double d, double R, double k) {
    if (R + 1./k > d && abs(R - 1./k) < d) {
        return PI*R*(pow(k,-2.0)-pow(R-d,2.0))/d;
    }
    if (R-1./k >= d) { // whole patch is inside the bubble
        return 0.0;
    }
    if (1./k-R >= d) { // bubble fully inside
        return 4.0 * PI * pow(R, 2.0);
    }
    return 0.0;
}

// compute the radius of bubble including the effect of perturbations
double radius_pert(double tau, double taun, int jt, int jtn, vector<vector<double> > &phi, vector<vector<double> >& at) {
    double R = -1.0;
    double dt = at[1][0] - at[0][0];
    if (tau >= taun)
        R = tau - taun;
    for (int i = jtn; i < jt; i++) {
        R += 2. * phi[i][1] * dt/at[jt][1];
    }
    return R;
}

// compute (rho + p)v averaged over infinite volume of the Universe
void avgv(function<double(double)> Gamma, vector<vector<double>>& Ft, vector<vector<double>>& taut, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& rhoRt, vector<vector<double> >& gamma_w_vec, vector<vector<double>>& avgvt)
{
    const double dt = at[1][0] - at[0][0];

    vector<double> tmp(2);
    vector<vector<double> > puncol; // probability of having uncollided wall fragment
    
    tmp[0] = at[0][0];
    tmp[1] = 0.0;
    avgvt.push_back(tmp);

    tmp[1] = 1.0;
    puncol.push_back(tmp);
    for (int i = 1; i < Ft.size(); i++) {
        tmp[0] = Ft[i][0];
        // tmp[1] = -Ft[i][1] * log(Ft[i][1]) / (1 - Ft[i][1]); // assuming Poisson distribution
        tmp[1] = (Ft[i][1] + Ft[i-1][1])/2.;
        puncol.push_back(tmp);
        //cout << tmp[0] << "   " << tmp[1] << "   " << Ft[i][1] << endl;
    }
    double v;
    double siggam, R_n, dR;
    vector<double> Sav(at.size(), 0.);
    int nrows = 0;
    while (nrows < (int)gamma_w_vec.size() && !gamma_w_vec[nrows].empty()) { nrows++; }
    vector<double> GA3tab(nrows);
    for (int it0 = 0; it0 < nrows; it0++) { GA3tab[it0] = Gamma(at[it0][0]) * pow(at[it0][1], 3.0); }
    for (int jt = 1; jt < at.size(); jt++) {
        v = 0.;

        // loop over nucleation times
        for (int it = 0; it < (jt < nrows ? jt : nrows); it++) {
            dR = taut[jt][1] - taut[jt - 1][1];
            R_n = taut[jt][1] - taut[it][1];
            Sav[it] -= dR * (2. * Sav[it] / R_n) * (1 + 3 * R_n * at[jt][1] * Ht[jt][1] / 2);
            if (puncol[jt][1] > 1e-10 && (jt - it) < (int)gamma_w_vec[it].size()) {
                Sav[it] += gamma_w_vec[it][jt - it] * (puncol[jt][1] - puncol[jt - 1][1]);
            }
            siggam = ((jt - it) < (int)gamma_w_vec[it].size() ? gamma_w_vec[it][jt - it] * puncol[jt][1] : 0.);
#ifdef SCEN_A
            siggam -= Sav[it];
#endif

            v += dt * GA3tab[it] * siggam * pow(taut[jt][1] - taut[it][1], 3.0);
        }

        v *= -4. * PI / (3. * at[jt][1]);

        tmp[0] = at[jt][0];
        tmp[1] = v;
        avgvt.push_back(tmp);
    }
}

// compute Pi averaged over infinite volume of the Universe
void avgPi(function<double(double)> Gamma, vector<vector<double>>& Ft, vector<vector<double>>& taut, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& rhoRt, vector<vector<double> >& gamma_w_vec, vector<vector<double>>& avgPit)
{
    const double dt = at[1][0] - at[0][0];

    vector<double> tmp(2);
    vector<vector<double> > puncol; // probability of having uncollided wall fragment

    tmp[0] = at[0][0];
    tmp[1] = 0.0;
    avgPit.push_back(tmp);

    tmp[1] = 1.0;
    puncol.push_back(tmp);
    for (int i = 1; i < Ft.size(); i++) {
        tmp[0] = Ft[i][0];
        tmp[1] = -Ft[i][1] * log(Ft[i][1]) / (1 - Ft[i][1]); // assuming Poisson distribution
        tmp[1] = (Ft[i][1] + Ft[i - 1][1]) / 2.;
        puncol.push_back(tmp);
        //cout << tmp[0] << "   " << tmp[1] << "   " << Ft[i][1] << endl;
    }
    double Pi;
    double siggam, R_n, dR;
    vector<double> Sav(at.size(), 0.);
    int nrows = 0;
    while (nrows < (int)gamma_w_vec.size() && !gamma_w_vec[nrows].empty()) { nrows++; }
    vector<double> GA3tab(nrows);
    for (int it0 = 0; it0 < nrows; it0++) { GA3tab[it0] = Gamma(at[it0][0]) * pow(at[it0][1], 3.0); }
    for (int jt = 1; jt < at.size(); jt++) {
        Pi = 0.;

        // loop over nucleation times
        for (int it = 0; it < (jt < nrows ? jt : nrows); it++) {
            dR = taut[jt][1] - taut[jt - 1][1];
            R_n = taut[jt][1] - taut[it][1];
            Sav[it] -= dR * (2. * Sav[it] / R_n) * (1 + 3 * R_n * at[jt][1] * Ht[jt][1] / 2);
            if (puncol[jt][1] > 1e-10 && (jt - it) < (int)gamma_w_vec[it].size()) {
                Sav[it] += gamma_w_vec[it][jt - it] * (puncol[jt][1] - puncol[jt - 1][1]);
            }
            siggam = ((jt - it) < (int)gamma_w_vec[it].size() ? gamma_w_vec[it][jt - it] * puncol[jt][1] : 0.);
#ifdef SCEN_A
            siggam -= Sav[it];
#endif

            Pi += dt * GA3tab[it] * siggam * pow(taut[jt][1] - taut[it][1], 4.0);
        }

        Pi *= 4. * PI / (15. * at[jt][1]);

        tmp[0] = at[jt][0];
        tmp[1] = Pi;
        avgPit.push_back(tmp);
    }
}