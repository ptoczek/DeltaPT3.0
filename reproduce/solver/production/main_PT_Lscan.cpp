// main_PT_Lscan.cpp -- P. Toczek's DeltaPT3.0 driver architecture, extended to the
// L-scan that delta^(C)(t_L, L_max) requires.
//
// PROVENANCE. The control flow is deltaPT_01_07/main_cluster_run.cpp (P. Toczek):
// all k-dependent setup hoisted OUT of the realisation loop, many realisations per
// process, results accumulated in memory, files written once at the end. That file
// runs a SINGLE k and bins straight to histograms, so as written it cannot produce
// L_max at all. This adds the three things the observable needs, and nothing else:
//
//   1. a 26-rung geometric L-grid instead of one k;
//   2. ONE bubble catalogue per realisation, extracted once and re-evolved at every
//      rung (histout/histin), so L_max is an argmax over scales of the SAME history;
//   3. catalogue generation at the LARGEST rung, not at k0 -- without this the
//      catalogue is only uniform inside the generation patch and every peak beyond
//      it is spurious.
//
// WHY IT IS CHUNKED. (2) and "hoist the setup" pull opposite ways: catalogue reuse
// wants realisation-outer, amortisation wants scale-outer. Chunking satisfies both.
// Per chunk of NB realisations:
//     pass 1: build setup at k_gen ONCE, extract NB catalogues
//     pass 2: for each rung, build setup ONCE, re-evolve all NB catalogues
// Setup is then paid once per (chunk, rung) instead of once per (realisation, rung),
// which is the whole speed argument. NB trades memory for amortisation: NB=1
// degenerates to the old per-realisation cost, large NB approaches the floor set by
// the evolution kernel alone.
//
// HONEST EXPECTATION. This does NOT reach DeltaPT3.0's 0.158 s/realisation, and no
// implementation can: that figure is one rung on a patch of radius 1/k0, whereas
// this is 26 rungs on a patch ~19x larger in volume. Amortisation removes the
// repeated setup, not the extra physics.
//
// usage: binPTL <beta> <gammaperbeta> <js0> <Nsim> [tmax] [J]
// env:   PTL_NB, PTL_NK, PTL_QQ, PTL_II0, PTL_JK0, PTL_JDMAX, PTL_NW, PTL_NOGENK

#include <chrono>
#include <sstream>
#include "functions.h"
extern int g_latehist;
extern std::vector<double> g_GA3;
extern const std::vector<std::vector<double> >* g_Ftbg;
#include <thread>
#include <atomic>
#include <mutex>
#include <cstdlib>
#include <cstdio>
#include <cmath>

static int env_int(const char* n, int d) { const char* e = getenv(n); return (e && *e) ? atoi(e) : d; }
static double env_dbl(const char* n, double d) { const char* e = getenv(n); return (e && *e) ? atof(e) : d; }

// Everything rhoevolutionNG_new needs that depends ONLY on k. Built once per
// (chunk, rung) and reused across every realisation in the chunk.
struct Prep {
    vector<vector<double> > Nk, FkW, bt, lpt, vt, pit;
    vector<vector<vector<double> > > pdk;
    bool built = false;
};

int main(int argc, char* argv[]) {

    if (argc < 5) {
        cout << "usage: binPTL <beta> <gammaperbeta> <js0> <Nsim> [tmax] [J]" << endl;
        return 1;
    }

    const double beta       = atof(argv[1]);
    const double gammapbeta = atof(argv[2]);
    const long   js0        = atol(argv[3]);
    const int    Nsim       = atoi(argv[4]);
    const double tmax_arg   = (argc > 5) ? atof(argv[5]) : 10.0;
    int          J          = (argc > 6) ? atoi(argv[6]) : 100;   // may be reset by PTL_DENSITY
    const int    jdmax      = env_int("PTL_JDMAX", 20000);
    const int    NB         = env_int("PTL_NB", 64);     // realisations per chunk

    cout << setprecision(6);

    function<double(double)> Gamma = [beta, gammapbeta](double t) {
        return exp(beta * t - pow(gammapbeta * beta * t, 2.0) / 2.0);
    };

    // ---- background, exactly as main_cluster_run.cpp:38 ----------------------
    vector<double> trange = findtrange(Gamma, 0.0000001, 0.00001);
    const double dtref = (100.0 - trange[0]) / 56800.0;
    const int    jtmax = (int)((tmax_arg - trange[0]) / dtref + 0.5);
    const double tmin  = trange[0];
    const double tmax  = tmin + jtmax * dtref;
    const double dt    = (tmax - tmin) / (1.0 * jtmax);

    vector<vector<double> > Ft, taut, at, Ht, rhoRt, rhoVt, ttau;
    vector<double> tmp(2);
    tmp = averageevolution(Gamma, tmin, jtmax, dt, Ft, taut, ttau, at, Ht, rhoRt, rhoVt);
    // PTL_LATEHIST (functions*.cpp): Gamma a^3 on the grid, as GA3n in the *_term_fun
    // kernels, and the mean false-vacuum fraction, for the run-time late sources
    g_GA3.resize(taut.size());
    for (size_t j = 0; j < taut.size(); j++) { g_GA3[j] = Gamma(taut[j][0]) * pow(at[j][1], 3.0); }
    g_Ftbg = &Ft;
    if (g_latehist) { cout << "PTL_LATEHIST=" << g_latehist << endl; }
    const double kmax = tmp[0], tkmax = tmp[1];

    // end of the transition, then a safety margin (main_CL.cpp / main_extended.cpp)
    int jtn_cut = 0;
    while (jtn_cut < (int)rhoVt.size() - 1 && rhoVt[jtn_cut][1] > 1e-10 * rhoVt[0][1]) { jtn_cut++; }
    jtn_cut += 50;

    // wall Lorentz factor: k-independent, built once (main_CL.cpp:92)
    vector<vector<double> > gamma_w = gamma_w_fun(taut, at, Ht, rhoVt[0][1], jtn_cut);

    // ---- k-independent kernels: once for the WHOLE run ----------------------
    vector<vector<double> > avgvtab, avgPitab;
    {
        thread a([&]() { avgv (Gamma, Ft, taut, at, Ht, rhoRt, gamma_w, avgvtab ); });
        thread b([&]() { avgPi(Gamma, Ft, taut, at, Ht, rhoRt, gamma_w, avgPitab); });
        a.join(); b.join();
    }

    // ---- the L-grid ---------------------------------------------------------
    // k_i = k0 * qq^(ii0 - i); i = nk-1 is the smallest k, i.e. the LARGEST L.
    // Constants verified against main_CL.cpp (qq/ii0/nns lines 263-265, jk0 line 42).
    const int    nk  = env_int("PTL_NK", 26);
    const double qq  = env_dbl("PTL_QQ", 1.0476);
    const int    ii0 = env_int("PTL_II0", 4);
    const int    jk0 = env_int("PTL_JK0", 12);

    vector<double> kfrac{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.82, 0.84,
                         0.86, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 1.0};
    const double k0 = kmax * kfrac[jk0];

    vector<double> kvec(nk), tkvec(nk), tevec(nk);
    for (int i = 0; i < nk; i++) {
        kvec[i]  = k0 * pow(qq, (double)(ii0 - i));
        tkvec[i] = findtk(kvec[i], tkmax, at, Ht);
        tevec[i] = (kvec[i] < kmax) ? tkvec[i] : trange[1];
    }
    // Generate at the largest L unless explicitly disabled (PTL_NOGENK=1 reproduces
    // the pre-fix behaviour for A/B testing only -- it is NOT physically correct).
    //
    // PTL_NKGEN DECOUPLES the generation scale from the number of EVALUATED rungs.
    // Without it, k_gen = kvec[nk-1], so raising nk to lift the grid ceiling ALSO
    // enlarges the generation patch (nk 26 -> 40 is a 7.1x volume change), which
    // changes the catalogue and confounds the two effects entirely. Measured that
    // way, nk 26 -> 40 moved median C_nl by +66% while freeing only 8.6% of
    // clipped peaks and leaving median L_max unchanged -- i.e. the shift came from
    // the catalogue, not from unclipping.
    //
    // Set PTL_NKGEN = N to generate at rung N-1 while evaluating only `nk` rungs.
    // Two arms with the SAME PTL_NKGEN share the generation patch and (same seeds)
    // the same catalogue, so differing only in nk isolates the ceiling cleanly.
    const bool nogenk = env_int("PTL_NOGENK", 0) != 0;
    const int  nkgen  = max(nk, env_int("PTL_NKGEN", nk));
    const double k_gen = nogenk ? k0 : (k0 * pow(qq, (double)(ii0 - (nkgen - 1))));

    // ---- PTL_DENSITY: hold the exactly treated NUMBER DENSITY fixed ---------
    // delta^(C) is controlled by J/V, not by J or by the generation radius
    // separately (bubbles enter the explicit sum in nucleation order and the
    // list closes at J, so a larger region spreads the same J thinner and
    // surrenders the near field to the averaged continuation).
    //
    // L_gen is not known until k_max has been computed, and k_max grows with
    // beta, so a beta scan at fixed J silently varies the density as beta^3.
    // Setting PTL_DENSITY makes the code solve for J itself:
    //
    //     J = density * L_gen^3
    //
    // Reference density is 195, the value of the beta/H*=5, J=800, L_gen=1.60
    // configuration against which everything else has been compared.
    {
        const double dens = env_dbl("PTL_DENSITY", 0.0);
        if (dens > 0.0) {
            const double Lg = 1.0 / k_gen;
            const int Jd = (int)(dens * Lg * Lg * Lg + 0.5);
            cout << "PTL_DENSITY=" << dens << ": L_gen=" << Lg
                 << " -> J = " << Jd << " (command-line J=" << J << " overridden)" << endl;
            J = max(1, Jd);
        }
    }

    // ---- PTL_JALIGN: put every rung's exact/mean-field handover at ONE time --
    // Without it, the handover is located per rung by the count condition
    // Nbark(k, t) = J, and Nbark scales with the patch volume, so the five-rung
    // set hands over at five different times spanning 0.41 in t. The catalogue
    // is shared and stops at the GENERATION rung's handover, so every other
    // rung has an unsourced window between the two, and doubling J slides the
    // window later without narrowing it. That is why delta^(C) never converged
    // in J.
    //
    // With PTL_JALIGN=1 the handover time is taken from the generation rung
    // and imposed on all of them, so the mean field starts exactly where the
    // catalogue ends everywhere. J then means "budget at the generation
    // patch", which is what the command line has always meant, and the smaller
    // patches get the equivalent J(k) = Nbark(k, t_c) for free.
    //
    // J also SIZES the per-bubble arrays, so with alignment it must be a
    // capacity rather than the stopping rule. PTL_JCAPFAC inflates it; the
    // solver sets g_jb_capacity_hit if the capacity binds anyway.
    const int jalign  = env_int("PTL_JALIGN", 0);
    const double jcapfac = env_dbl("PTL_JCAPFAC", 3.0);
    const int J_budget = J;                       // handover budget at k_gen
    if (jalign) { J = max(J_budget + 32, (int)(jcapfac * J_budget)); }

    int nworkers = env_int("PTL_NW", 10);
    { const char* e = getenv("SLURM_CPUS_PER_TASK"); if (e && *e) nworkers = atoi(e); }

    cout << "beta=" << beta << " js0=" << js0 << " Nsim=" << Nsim << " J=" << J
         << " NB=" << NB << " nk=" << nk << " workers=" << nworkers << endl;
    cout << "k_gen=" << k_gen << " (L_gen=" << 1.0 / k_gen << ")"
         << "  rungs " << kvec[nk - 1] << " .. " << kvec[0] << endl;

    // ---- PER-RUNG TIME TRUNCATION -------------------------------------------
    // This is an initial-value problem, so nothing after a rung's own evaluation
    // time teval can influence delta^(C)(teval). Integrating every rung out to the
    // global tmax is therefore pure waste, and the waste is large: teval runs from
    // ~0.94 (rung 2) to ~6.12 (rung 25) while the grid runs to tmax=10. Measured
    // against tmin ~ -2.35 the needed span is 27%-69% of the full range.
    //
    // Truncating the BACKGROUND arrays also truncates every k-dependent kernel
    // built from them (Nbark/ddist/Fk2/*_term_fun), so setup shrinks too.
    //
    // Bubbles nucleating after the cut simply never enter, which is correct: on
    // the histin path the catalogue is a list of (eta_nuc, d) and entries beyond
    // the horizon of the truncated grid cannot affect earlier times.
    //
    // MEASURED AND REJECTED (2026-09-04). DEFAULT OFF. The reasoning above is
    // WRONG, and the gate caught it: PTL_TRUNC=0 vs 1 gives max |rel diff| in
    // delta^(C) of 9.8e-2, and the speedup is only 2.7% (465.2 -> 452.6 s per
    // realisation) despite cutting the mean grid to 43% of full.
    //
    // Why the argument fails: this is NOT a pure initial-value problem in the
    // background. The j>J mean-field continuation (avgv/avgPi and the four
    // *_term_fun kernels) are INTEGRALS over the time grid, so shortening the
    // grid changes their values at every earlier time too. Truncating the
    // background therefore alters the kernels, not just the unused tail.
    //
    // Why the speedup is negligible: late timesteps are cheap (most bubbles have
    // finished, so the per-step bubble sum is small). Cutting 57% of the STEPS
    // removes only a few percent of the WORK.
    //
    // Kept behind the flag as a documented negative result. Do not enable.
    const bool trunc_on   = env_int("PTL_TRUNC", 0) != 0;
    const int  trunc_pad  = env_int("PTL_TRUNCPAD", 200);  // safety margin in steps

    auto prefix = [](const vector<vector<double> >& v, size_t n) {
        return vector<vector<double> >(v.begin(), v.begin() + min(n, v.size()));
    };
    // first index whose time is >= t, plus a pad
    auto cut_index = [&](double t) -> size_t {
        size_t j = 0;
        while (j < at.size() && at[j][0] < t) { j++; }
        return min(at.size(), j + (size_t)max(0, trunc_pad));
    };

    // locate the shared handover step on the GENERATION rung. Nbark is cheap
    // next to the kernels, so this extra call costs nothing measurable.
    if (jalign) {
        vector<vector<double> > Nk_gen = Nbark(Gamma, k_gen, Ft, taut, at);
        int j0 = 0;
        while (j0 < (int)Nk_gen.size() && Nk_gen[j0][1] < (double)J_budget) { j0++; }
        if (j0 >= (int)Nk_gen.size()) { j0 = (int)Nk_gen.size() - 1; }
        g_jt_split = j0;
        cout << "PTL_JALIGN=1: handover fixed at step " << j0 << " (t=" << Nk_gen[j0][0]
             << ") from J_budget=" << J_budget << " at k_gen=" << k_gen
             << "; array capacity J=" << J << endl;
    }

    // ---- CONV_TEST PATCH: PTL_JCUT -------------------------------------------
    // With the aligned split, replay on each rung only the catalogue bubbles that
    // enter THAT rung's ball before the split (see g_jcut in functions.cpp). The
    // explicit set and the mean field then partition the bubbles of every rung
    // exactly. Meaningless without PTL_JALIGN=1, so refuse it.
    g_jcut = env_int("PTL_JCUT", 0);
    if (g_jcut && !jalign) {
        cout << "ERROR: PTL_JCUT=1 requires PTL_JALIGN=1" << endl;
        return 3;
    }
    if (g_jcut) {
        cout << "PTL_JCUT=1: replay cut at the aligned split step " << g_jt_split
             << "; generation pass stops at step " << g_jt_split + 2 << endl;
    }
    vector<double> jbsum(nk + 1, 0.0);   // per-rung sum of explicit bubble counts; [nk] = generation
    std::mutex jbmu;

    // ---- builds the k-only tables; the thing we are amortising --------------
    // Takes the (possibly truncated) background explicitly so a rung can be built
    // on a shorter grid than the global one.
    auto build_prep = [&](double k, Prep& P,
                          vector<vector<double> >& Ft_, vector<vector<double> >& taut_,
                          vector<vector<double> >& at_, vector<vector<double> >& Ht_,
                          vector<vector<double> >& ttau_, vector<vector<double> >& gw_) {
        P.Nk = Nbark(Gamma, k, Ft_, taut_, at_);
        thread th_pd([&]() { P.pdk = ddist(Gamma, k, jdmax, Ft_, taut_, at_, ttau_); });
        thread th_b ([&]() { P.bt  = boundary_term_fun(Gamma, k, J + 1, P.Nk, at_, Ht_, taut_, Ft_, gw_); });
        thread th_l ([&]() { P.lpt = LaplPi_term_fun (Gamma, k, J + 1, P.Nk, at_, Ht_, taut_, Ft_, gw_); });
        thread th_v ([&]() { P.vt  = v_term_fun      (Gamma, k, J + 1, P.Nk, at_, Ht_, taut_, Ft_, gw_); });
        thread th_p ([&]() { P.pit = Pi_term_fun     (Gamma, k, J + 1, P.Nk, at_, Ht_, taut_, Ft_, gw_); });
        th_pd.join();
        P.FkW = Fk2(P.Nk, P.pdk, k, J + 1, taut_);
        th_b.join(); th_l.join(); th_v.join(); th_p.join();
        P.built = true;
        // ---- PTL_JDIAG: is the J truncation actually binding on this rung? ----
        // Nk[jt][1] is the EXPECTED cumulative number of bubbles that have
        // affected the patch of radius 1/k by time t. The mean-field
        // continuation is switched on at the single timestep jt0 where that
        // expectation reaches J, while the explicit sum stops at the J-th
        // REALISED bubble. Printing Nk_total against J says whether the exact
        // treatment covers the transition or is truncated deep inside it, and
        // jt0 says when the handover happens. Nk_total/J is the fraction of
        // the physical bubble content the mean field is being asked to carry.
        if (env_int("PTL_JDIAG", 0)) {
            const double Nk_tot = P.Nk[P.Nk.size() - 1][1];
            // report the handover the KERNELS actually used: the aligned index
            // when PTL_JALIGN is on, the count scan otherwise. (Reporting the
            // count scan under alignment would show the capacity J, not the
            // split, and read as if nothing had changed.)
            size_t jt0 = 0;
            if (g_jt_split >= 0) { jt0 = (size_t)g_jt_split; }
            else { while (jt0 < P.Nk.size() && P.Nk[jt0][1] < (double)J) { jt0++; } }
            const double t0 = (jt0 < P.Nk.size()) ? P.Nk[jt0][0] : std::numeric_limits<double>::quiet_NaN();
            printf("JDIAG k=%.4f L=%.4f  J=%d  Nk_total=%.1f  Nk_total/J=%.2f  "
                   "handover t*=%.3f (step %zu of %zu)  V=(4pi/3)/k^3=%.3f  J*k^3=%.1f\n",
                   k, 1.0 / k, J, Nk_tot, Nk_tot / (double)J, t0, jt0, P.Nk.size(),
                   4.18879 / (k * k * k), J * k * k * k);
            fflush(stdout);
        }
    };

    // one evolution; histout extracts a catalogue, histin replays one.
    // The background arrays are explicit so a rung can run on its truncated grid.
    auto evolve = [&](double k, Prep& P, rgen& mt,
                      vector<vector<double> >* histout,
                      vector<vector<double> >* histin,
                      double teval, double* dC_out, double* psi_out, double* R_out,
                      vector<vector<double> >& taut_, vector<vector<double> >& at_,
                      vector<vector<double> >& Ht_, vector<vector<double> >& rhoRt_,
                      vector<vector<double> >& rhoVt_, vector<vector<double> >& gw_,
                      double* prof_out = nullptr) {
        vector<vector<double> > F, dC, dN, phi, psi, v, B, R, Pi, LPi;
        rhoevolutionNG_new(F, dC, dN, phi, psi, v, B, R, Pi, LPi,
                           taut_, at_, Ht_, rhoRt_, rhoVt_, P.FkW, P.Nk,
                           avgvtab, avgPitab, P.pdk, k, J, jdmax, mt,
                           gw_, P.bt, P.lpt, P.vt, P.pit, histout, histin);
        if (dC_out) {
            const double aE = interpolate(teval, at_), HE = interpolate(teval, Ht_);
            const double rE = interpolate(teval, rhoVt_) + interpolate(teval, rhoRt_);
            const double pE = interpolate(teval, rhoRt_) / 3.0 - interpolate(teval, rhoVt_);
            const double eP = interpolate(teval, psi), eQ = interpolate(teval, v);
            *dC_out  = interpolate(teval, dC);
            *psi_out = eP;
            *R_out   = eP - aE * HE * eQ / (rE + pE);
        }
        // this rung's delta^(C) read at EVERY rung's evaluation time, so a
        // common-time profile can be assembled later at whichever t_L wins
        if (prof_out) {
            const double t_end = at_[at_.size() - 1][0];
            for (int q = 0; q < nk; q++) {
                prof_out[q] = (tevec[q] <= t_end) ? interpolate(tevec[q], dC)
                                                  : std::numeric_limits<double>::quiet_NaN();
            }
        }
    };

    // ---- results: one scalar per (realisation, rung) ------------------------
    vector<double> dCtab((size_t)Nsim * nk, 0.0), psitab((size_t)Nsim * nk, 0.0),
                   Rtab((size_t)Nsim * nk, 0.0);

    // ---- COMMON-TIME PROFILE, needed for the EGS threshold ------------------
    // The per-rung scalars above are each read at THAT rung's own evaluation
    // time, so the nk of them are not a profile at one instant. The Escriva
    // threshold needs q = -C''(r_M) r_M^2 / (4 C(r_M)), i.e. the curvature of
    // C(L) at a SINGLE time, so it cannot be formed from them.
    //
    // Fix: also store delta^(C)(L_j, t_i) for every pair of rungs, where t_i is
    // rung i's evaluation time. Since t_L is one of the tevec values (the one
    // belonging to L_max, which is not known until all rungs are done), holding
    // the full nk x nk block guarantees the needed slice is present whichever
    // rung wins. Filling it is nk interpolations of a trajectory already in
    // memory, so the cost is negligible next to the evolution.
    //
    // Memory: Nsim * nk^2 * 8 B. At nk=40 that is 12.8 kB per realisation, so
    // 13 MB at Nsim=1024 and 1.3 GB at Nsim=1e5. Shard beyond that, or set
    // PTL_PROFILE=0 for pure timing runs where the threshold is not needed.
    const bool want_prof = env_int("PTL_PROFILE", 1) != 0;
    vector<double> profTab;
    if (want_prof) {
        profTab.assign((size_t)Nsim * (size_t)nk * (size_t)nk, 0.0);
        cout << "common-time profile ON: " << Nsim << " x " << nk << " x " << nk
             << " float64 (" << (profTab.size() * 8.0 / 1.048576e6) << " MB)" << endl;
    }

    // ---- truncated background, built ONCE per rung (not per chunk) ----------
    struct BG { vector<vector<double> > Ft, taut, at, Ht, rhoRt, rhoVt, ttau, gw; size_t n; };
    auto make_bg = [&](double t_need) {
        BG g;
        g.n = trunc_on ? cut_index(t_need) : at.size();
        g.Ft = prefix(Ft, g.n); g.taut = prefix(taut, g.n); g.at = prefix(at, g.n);
        g.Ht = prefix(Ht, g.n); g.rhoRt = prefix(rhoRt, g.n); g.rhoVt = prefix(rhoVt, g.n);
        g.ttau = prefix(ttau, g.n); g.gw = prefix(gamma_w, g.n);
        return g;
    };
    // ---- PTL_ESTOP: stop the EVOLUTION at the last time actually read -------
    // Distinct from PTL_TRUNC, and safe where that one was not. PTL_TRUNC
    // shortens the BACKGROUND arrays, and the mean-field kernels are integrals
    // over the time grid, so shortening it changes their values at every
    // earlier time too (measured: 9.8e-2 relative error for a 2.7% saving,
    // rejected). g_jt_stop leaves the background and every kernel at full
    // length and only skips the per-step evolution body past jt_stop. The
    // evolution is a forward initial-value integration, so nothing after
    // jt_stop can influence the value AT jt_stop: this is exact, not an
    // approximation.
    //
    // The saving is the ratio of the last read time to tmax. It is large
    // whenever few rungs are evaluated: at nk=1, teval~1.36 against tmax=10.
    // g_jt_stop is read by every worker but written only between rungs, so
    // there is no race.
    //
    // With PTL_PROFILE=1 a trajectory is read at EVERY rung's teval, so the
    // stop must be the LAST of them, not this rung's own.
    const bool estop_on = env_int("PTL_ESTOP", 0) != 0;
    const int  estop_pad = env_int("PTL_ESTOPPAD", 8);
    auto step_of = [&](double t) -> int {
        size_t j = 0; while (j < at.size() && at[j][0] < t) { j++; }
        return (int)min(at.size() - 1, j + (size_t)max(0, estop_pad));
    };

    // the generation pass must cover the LARGEST rung's evaluation time
    double t_gen_need = 0.0;
    for (int i = 0; i < nk; i++) { t_gen_need = max(t_gen_need, tevec[i]); }
    BG bg_gen = make_bg(t_gen_need);
    const int estop_gen  = estop_on ? step_of(t_gen_need) : -1;
    if (estop_on) {
        cout << "PTL_ESTOP=1: evolution stops at step " << estop_gen << " of " << at.size()
             << " (t=" << t_gen_need << " of tmax=" << at[at.size()-1][0]
             << "), profile " << (want_prof ? "ON so all rungs share that stop" : "OFF so each rung stops at its own read time")
             << endl;
    }
    vector<BG> bg(nk);
    for (int i = 0; i < nk; i++) { bg[i] = make_bg(tevec[i]); }
    if (trunc_on) {
        double frac = 0.0;
        for (int i = 0; i < nk; i++) { frac += (double)bg[i].n / (double)at.size(); }
        cout << "per-rung truncation ON: mean grid fraction " << frac / nk
             << " (rung0 " << (double)bg[0].n / at.size()
             << ", rung" << nk - 1 << " " << (double)bg[nk-1].n / at.size() << ")" << endl;
    }

    const int nchunk = (Nsim + NB - 1) / NB;
    double t_setup_tot = 0.0, t_evo_tot = 0.0;
    auto NOW = []() { return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count(); };

    for (int c = 0; c < nchunk; c++) {
        const int b0 = c * NB;
        const int nb = min(NB, Nsim - b0);
        vector<vector<vector<double> > > hists(nb);

        // ---- pass 1: setup at k_gen ONCE, then extract nb catalogues --------
        {
            double t0 = NOW();
            Prep Pg; build_prep(k_gen, Pg, bg_gen.Ft, bg_gen.taut, bg_gen.at,
                                bg_gen.Ht, bg_gen.ttau, bg_gen.gw);
            t_setup_tot += NOW() - t0;
            // the catalogue has to contain every bubble any rung will replay,
            // so pass 1 always runs to the LAST read time, never a rung's own.
            g_jt_stop = estop_gen;
            // CONV_TEST PATCH: with the cut no bubble is ever added at or after the
            // split, so the generation evolution past it only costs time
            if (g_jcut) { g_jt_stop = g_jt_split + 2; }

            t0 = NOW();
            std::atomic<int> nxt(0);
            vector<thread> pool;
            for (int w = 0; w < nworkers; w++) {
                pool.emplace_back([&]() {
                    int b;
                    while ((b = nxt.fetch_add(1)) < nb) {
                        // seed from the GLOBAL index so a realisation is reproducible
                        // regardless of chunking or how the run is sharded
                        rgen mt_js(20260722u + 7919u * (unsigned)(js0 + b0 + b));
                        evolve(k_gen, Pg, mt_js, &hists[b], nullptr, 0.0, nullptr, nullptr, nullptr,
                               bg_gen.taut, bg_gen.at, bg_gen.Ht, bg_gen.rhoRt, bg_gen.rhoVt, bg_gen.gw);
                        { std::lock_guard<std::mutex> lk(jbmu); jbsum[nk] += (double)hists[b].size(); }
                    }
                });
            }
            for (auto& t : pool) t.join();
            t_evo_tot += NOW() - t0;
        }

        // ---- pass 2: per rung, setup ONCE, replay every catalogue ----------
        for (int i = 0; i < nk; i++) {
            double t0 = NOW();
            Prep P; build_prep(kvec[i], P, bg[i].Ft, bg[i].taut, bg[i].at,
                               bg[i].Ht, bg[i].ttau, bg[i].gw);
            t_setup_tot += NOW() - t0;
            g_jt_stop = estop_on ? (want_prof ? estop_gen : step_of(tevec[i])) : -1;

            t0 = NOW();
            std::atomic<int> nxt(0);
            vector<thread> pool;
            for (int w = 0; w < nworkers; w++) {
                pool.emplace_back([&]() {
                    int b;
                    while ((b = nxt.fetch_add(1)) < nb) {
                        rgen dummy(1u);   // unused on the histin path
                        const size_t o = (size_t)(b0 + b) * nk + i;
                        // profile block for (realisation, rung i): nk contiguous doubles
                        double* pr = want_prof
                            ? &profTab[((size_t)(b0 + b) * nk + i) * (size_t)nk]
                            : nullptr;
                        evolve(kvec[i], P, dummy, nullptr, &hists[b], tevec[i],
                               &dCtab[o], &psitab[o], &Rtab[o],
                               bg[i].taut, bg[i].at, bg[i].Ht, bg[i].rhoRt, bg[i].rhoVt, bg[i].gw,
                               pr);
                        { std::lock_guard<std::mutex> lk(jbmu); jbsum[i] += (double)g_tl_jb_end; }
                    }
                });
            }
            for (auto& t : pool) t.join();
            t_evo_tot += NOW() - t0;
        }

        cout << "chunk " << (c + 1) << "/" << nchunk << " (" << nb << " real.)"
             << "  setup " << t_setup_tot << " s  evolve " << t_evo_tot << " s" << endl << flush;
    }

    // ---- one binary dump, row-major [js][rung] -----------------------------
    {
        const string stem = "PTL_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_"
                          + to_string_prec(gammapbeta, 3) + "_js" + to_string(js0);
        struct { const char* s; vector<double>* v; } outs[] = {
            {"_dC.bin", &dCtab}, {"_psi.bin", &psitab}, {"_R.bin", &Rtab} };
        for (auto& o : outs) {
            const string fn = stem + o.s;
            FILE* f = fopen(fn.c_str(), "wb");
            if (!f) { cout << "ERROR: cannot open " << fn << endl; return 2; }
            if (fwrite(o.v->data(), sizeof(double), o.v->size(), f) != o.v->size()) {
                cout << "ERROR: short write on " << fn << endl; fclose(f); return 2; }
            fclose(f);
            cout << "wrote " << fn << " (" << Nsim << " x " << nk << " float64)" << endl;
        }
        if (want_prof) {
            const string fn = stem + "_prof.bin";
            FILE* f = fopen(fn.c_str(), "wb");
            if (!f) { cout << "ERROR: cannot open " << fn << endl; return 2; }
            if (fwrite(profTab.data(), sizeof(double), profTab.size(), f) != profTab.size()) {
                cout << "ERROR: short write on " << fn << endl; fclose(f); return 2; }
            fclose(f);
            cout << "wrote " << fn << " (" << Nsim << " x " << nk << " x " << nk
                 << " float64, layout [js][rung][time])" << endl;
        }
        ofstream m((stem + "_meta.txt").c_str());
        m << setprecision(12);
        m << "has_profile " << (want_prof ? 1 : 0) << "\nprofile_layout js_rung_time\n";
        m << "Nsim " << Nsim << "\nnk " << nk << "\njs0 " << js0 << "\nbeta " << beta
          << "\ngammapbeta " << gammapbeta << "\nJ " << J
          << "\njalign " << jalign << "\njt_split " << g_jt_split
          << "\nJ_budget " << J_budget << "\ncapacity_hit " << g_jb_capacity_hit
          << "\njdmax " << jdmax
          << "\nNB " << NB << "\nqq " << qq << "\nii0 " << ii0 << "\njk0 " << jk0
          << "\nk_gen " << k_gen << "\nnogenk " << (nogenk ? 1 : 0)
          << "\nseed0 20260722\nseed_stride 7919\nlayout row_major_js_by_rung\n";
        for (int i = 0; i < nk; i++) m << "k " << i << " " << kvec[i] << " " << tevec[i] << "\n";
        // CONV_TEST PATCH: mean number of explicitly treated bubbles per rung, and in the catalogue
        m << "jcut " << g_jcut << "\n";
        if (g_latehist) { m << "latehist " << g_latehist << "\n"; } // recorded only when on, so default metadata are unchanged
        m << "jbmean_gen " << jbsum[nk] / max(1, Nsim) << "\n";
        for (int i = 0; i < nk; i++) m << "jbmean " << i << " " << jbsum[i] / max(1, Nsim) << "\n";
    }

    cout << "TOTAL setup " << t_setup_tot << " s, evolve " << t_evo_tot << " s"
         << "  ->  " << (t_setup_tot + t_evo_tot) / max(1, Nsim) << " s/realisation" << endl;
    return 0;
}
