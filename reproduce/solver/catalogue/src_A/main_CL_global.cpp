// main_CL_global.cpp
// k-INDEPENDENT GLOBAL-CATALOGUE driver.
//
// A single global catalogue = a homogeneous Poisson bubble field sampled ONCE, uniformly in
// volume, in a fixed comoving ball of radius Rmax = 1/(kfrac_min*kmax) (k-independent). The
// SAME catalogue is evolved at a nested set of radii r = 1/k via rhoevolutionNG_new's histin
// replay path, giving ONE physical realization consistent across scales (larger AND smaller L).
//
// Modes:
//   search  : evolve every catalogue in [c0,c1) at k=0.9kmax, record delta^C(tk); accumulate
//             GATE-2 moments and the most extreme (largest positive) catalogue. Writes a
//             per-chunk summary + the winning catalogue's (eta_nuc,d) list and its dC value.
//   profile : regenerate ONE catalogue (index cstar) and evolve at ALL nested radii; write
//             delta^C(r,t), q/v(r,t), F(r,t), and the compaction profile C(r).
//   profbatch : the SAME outputs as "profile", for MANY catalogues READ FROM FILE, with the
//             per-scale kernels built ONCE for the whole batch.
//   catonly : background once + catalogue_A_g<c>.dat for every c in [c0,c1). NO kernel build,
//             NO nested-radii evolution at all -- for a downstream consumer (a Python
//             moment-hierarchy solver) that builds its own injection from the catalogue
//             directly and never touches this file's own C++ kernels. See the profbatch note
//             below: the kernel build is ~99% of profile's cost and this mode skips it
//             entirely, so it is the cheap way to generate MANY (e.g. 1e5+) catalogues.
//
// WHY profbatch EXISTS.  The k-dependent mean-field kernels (Nbark, ddist, Fk2, and the four
// remnant-term tables) depend only on (Gamma, k, J, background) -- NOT on the catalogue.  The
// per-realization "profile" mode rebuilds all Ns of them for every realization, and that build
// is ~99% of its cost (measured: ~3 min per scale single-core against <1 s for the evolution
// it feeds).  Running M realizations therefore costs M x Ns kernel builds when Ns would do.
// profbatch inverts the loops -- scale OUTER, catalogue INNER -- so the cost is
//        Ns kernel builds  +  M x Ns evolutions
// instead of M x Ns of each.  For M = 500 that is a ~100x saving and turns a multi-thousand
// core-hour job into a single-node hour.  Nothing about the physics or the output format
// changes: byte-for-byte the same profile_/compaction_/bkg_ tables as "profile".
//
// Per-catalogue seed is deterministic: catseed(c) = seed0*2654435761u + 40503u*(c+1).
//
// argv: mode beta gamma kfrac_min tmax c0 c1_or_cstar seed0 tnuc_cut J outtag [key=val ...]
//   search    5.0 0.0 0.15 2.0   0 1000000  20260724  1.0 100 A
//   profile   5.0 0.0 0.15 30.0  0 <cstar>  20260724  1.0 100 A
//   profbatch 5.0 0.0 0.10 30.0  0 0        20260724  1.0 100 A list=<f> outdir=<d>
//   catonly   5.0 0.0 0.10 30.0  0 100000   20260724  1.0 100 A
//   keys: list=  outdir=      (UNKNOWN KEYS ARE FATAL -- a silently dropped option produces
//                              a plausible but different calculation.)
#include "functions.h"
#include <thread>
#include <atomic>
#include <mutex>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <sstream>
#include <map>
#include <algorithm>
#include <sys/stat.h>

struct Traj { vector<vector<double> > F, dC, dN, phi, psi, v, Pi, B, R, LPi, dP; };

static inline unsigned catseed(unsigned seed0, long c) {
    return seed0 * 2654435761u + 40503u * (unsigned)(c + 1);
}

static unsigned nthreads_env() {
    const char* e = getenv("SLURM_CPUS_PER_TASK");
    if (!e) e = getenv("NTHREADS");
    if (e) { long v = atol(e); if (v > 0) return (unsigned)v; }
    return std::max(1u, std::thread::hardware_concurrency());
}

// Runaway guard on the sampled catalogue size, overridable with CATSIZE_MAX.
//
// The default 2e6 was set against the ~2.1e5 bubbles that beta/H*=5 produces
// with tnuc_cut=1, and it silently rejects EVERY history at beta/H* >= 8:
// measured sizes are 3.5e6 at beta/H*=8 rising to 2.07e7 at 12. Those sizes
// are real rather than a bug. The sampler nucleates at Gamma*V over the whole
// ball with no false-vacuum factor (the usual virtual-bubble construction), so
// with Gamma = e^{beta t} the count grows exponentially in the nucleation
// cutoff, and a cutoff fixed at t=1 sits further and further beyond the end of
// the transition as beta grows. Scaling tnuc_cut with the transition (see the
// scan jobs) is the real fix; this knob only stops the guard from blocking a
// legitimately larger catalogue. Keep it finite: it is still the only thing
// standing between a runaway sampler and the node's memory.
static long catsize_max() {
    const char* e = getenv("CATSIZE_MAX");
    if (e) { long v = atol(e); if (v > 0) return v; }
    return 2000000L;
}

// Distance-grid size for ddist. Default preserves every existing run
// bit-for-bit. The grid spans [0, dmax] with dmax ~ 1/k + e^{|tmin|}, so the
// resolution INSIDE the patch, Nd_inside_patch ~ jdmax/(k dmax), collapses as
// findtrange legitimately deepens tmin at low beta/H*: measured
// Nd(k09) = 139 at beta/H*=3 (1-3% integration error in Fk2), 12 at 2 (~10%),
// 1 at 1 (the inside-patch integral degenerates to a single rectangle).
// Raising JDMAX restores resolution at ~linear memory cost per kernel
// (~6.4 GB at beta/H*=2 with the default; profbatch builds one kernel at a
// time). Set JDMAX=60000 for beta/H* = 2 runs.
static int jdmax_opt() {
    const char* e = getenv("JDMAX");
    if (e) { long v = atol(e); if (v >= 1000 && v <= 2000000) return (int)v; }
    return 20000;
}

// ------------------------------------------------------------------ //
//  simple key=value command-line options (profbatch only)
// ------------------------------------------------------------------ //
static map<string, string> OPT;
static string opt(const string& k, const string& d = "") {
    auto it = OPT.find(k); return (it == OPT.end()) ? d : it->second;
}

int main(int argc, char* argv[]) {
    if (argc < 12) { cerr << "usage: mode beta gamma kfrac_min tmax c0 c1/cstar seed0 tnuc_cut J outtag [key=val]\n"; return 1; }
    const string mode   = argv[1];
    const double beta   = atof(argv[2]);
    const double gpb    = atof(argv[3]);
    const double kfmin  = atof(argv[4]);
    const double tmax_arg = atof(argv[5]);
    const long   c0     = atol(argv[6]);
    const long   c1     = atol(argv[7]);   // search: end index (exclusive); profile: cstar
    const unsigned seed0 = (unsigned)strtoul(argv[8], nullptr, 10);
    const double tnuc_cut = atof(argv[9]);
    const int    J      = atoi(argv[10]);
    const string tag    = argv[11];
    // key=value options.  UNKNOWN KEYS ARE A FATAL ERROR (same discipline as main_is.cpp):
    // an option that is silently ignored gives a plausible but different calculation.
    {
        static const char* KNOWN[] = {"list", "outdir", "nrows", nullptr};
        for (int i = 12; i < argc; i++) {
            string s = argv[i]; size_t p = s.find('=');
            if (p == string::npos) { cerr << "FATAL: argument '" << s << "' is not key=value\n"; return 1; }
            string k = s.substr(0, p);
            bool ok = false;
            for (int j = 0; KNOWN[j]; j++) if (k == KNOWN[j]) { ok = true; break; }
            if (!ok) { cerr << "FATAL: unknown option key '" << k << "'\n"; return 1; }
            OPT[k] = s.substr(p + 1);
        }
    }
    const int jdmax = jdmax_opt();

    function<double(double)> Gamma = [beta, gpb](double t) { return exp(beta*t - pow(gpb*beta*t,2.0)/2.0); };

    // ---- background (identical grid to main_CL / production) ----
    vector<double> trange = findtrange(Gamma, 0.0000001, 0.00001);
    double dtref = (100.0 - trange[0]) / 56800.0;
    int    jtmax = (int)((tmax_arg - trange[0]) / dtref + 0.5);
    double tmin  = trange[0];
    double tmax  = tmin + jtmax * dtref;
    double dt    = (tmax - tmin) / (1.0 * jtmax);
    vector<vector<double> > Ft, taut, at, Ht, rhoRt, rhoVt, ttau;
    vector<double> bgret = averageevolution(Gamma, tmin, jtmax, dt, Ft, taut, ttau, at, Ht, rhoRt, rhoVt);
    double kmax = bgret[0], tkmax = bgret[1];
    int jtn_cut = 0; while (jtn_cut < (int)rhoVt.size()-1 && rhoVt[jtn_cut][1] > 1e-10*rhoVt[0][1]) jtn_cut++; jtn_cut += 50;

    const double kmin = kfmin * kmax;
    const double Rmax = 1.0 / kmin;
    const double k09  = 0.9 * kmax;
    const double tk09 = findtk(k09, tkmax, at, Ht);
    int jt_nuc_max = -1;
    if (tnuc_cut > 0) { jt_nuc_max = 1; while (jt_nuc_max < (int)at.size()-1 && at[jt_nuc_max][0] < tnuc_cut) jt_nuc_max++; }

    cout << setprecision(8);
    cout << "# mode=" << mode << " beta=" << beta << " kfrac_min=" << kfmin << " Rmax=" << Rmax
         << " kmax=" << kmax << " k09=" << k09 << " tk09=" << tk09 << " J=" << J
         << " jt_nuc_max=" << jt_nuc_max << " (tnuc=" << tnuc_cut << ")"
         << " catsize_max=" << catsize_max() << " jdmax=" << jdmax << "\n";

    // ---- k-independent kernels (once) ----
    vector<vector<double> > gamma_w = gamma_w_fun(taut, at, Ht, rhoVt[0][1], jtn_cut);
    vector<vector<double> > avgvtab, avgPitab;
    { thread t1([&](){ avgv(Gamma,Ft,taut,at,Ht,rhoRt,gamma_w,avgvtab); });
      thread t2([&](){ avgPi(Gamma,Ft,taut,at,Ht,rhoRt,gamma_w,avgPitab); });
      t1.join(); t2.join(); }

    // per-k mean-field kernel bundle
    struct Kern { double k; vector<vector<double> > Nk, FkW, bt, lpt, vt, pit; vector<vector<vector<double> > > pdk; };
    auto build_kern = [&](double k) {
        Kern K; K.k = k;
        K.Nk = Nbark(Gamma, k, Ft, taut, at);
        { thread th_pd([&](){ K.pdk = ddist(Gamma,k,jdmax,Ft,taut,at,ttau); });
          thread th_b ([&](){ K.bt  = boundary_term_fun(Gamma,k,J+1,K.Nk,at,Ht,taut,Ft,gamma_w); });
          thread th_l ([&](){ K.lpt = LaplPi_term_fun (Gamma,k,J+1,K.Nk,at,Ht,taut,Ft,gamma_w); });
          thread th_v ([&](){ K.vt  = v_term_fun      (Gamma,k,J+1,K.Nk,at,Ht,taut,Ft,gamma_w); });
          thread th_p ([&](){ K.pit = Pi_term_fun     (Gamma,k,J+1,K.Nk,at,Ht,taut,Ft,gamma_w); });
          th_pd.join(); th_b.join(); th_l.join(); th_v.join(); th_p.join(); }
        K.FkW = Fk2(K.Nk, K.pdk, k, J+1, taut);
        return K;
    };
    auto evolve = [&](Kern& K, vector<vector<double> >* cat, Traj& tr) {
        rgen dummy(1u);
        rhoevolutionNG_new(tr.F, tr.dC, tr.dN, tr.phi, tr.psi, tr.v, tr.B, tr.R, tr.Pi, tr.LPi, tr.dP,
                           taut, at, Ht, rhoRt, rhoVt, K.FkW, K.Nk, avgvtab, avgPitab, K.pdk,
                           K.k, J, jdmax, dummy, gamma_w, K.bt, K.lpt, K.vt, K.pit, nullptr, cat);
    };
    // pre-filter helper: earliest-entering KEEP bubbles for radius L (exact for first J)
    auto prefilter = [&](vector<vector<double> >& cat, double L, int KEEP)->vector<vector<double> > {
        int N = (int)cat.size();
        vector<pair<double,int> > ent(N);
        for (int i=0;i<N;i++) ent[i] = { cat[i][0] + max(0.0, cat[i][1]-L), i };
        int keep = min(N, KEEP);
        if (N>keep) std::nth_element(ent.begin(), ent.begin()+keep, ent.end());
        std::sort(ent.begin(), ent.begin()+keep);
        vector<vector<double> > out; out.reserve(keep);
        for (int i=0;i<keep;i++) out.push_back(cat[ent[i].second]);
        return out;
    };

    // =====================================================================
    if (mode == "search") {
        Kern K09 = build_kern(k09);
        const double L09 = 1.0/k09;
        const unsigned nth = nthreads_env();
        vector<double> t_min(nth,1e9), t_max(nth,-1e9);
        vector<long>   t_n(nth,0);
        vector<double> t_bestdC(nth,-1e9); vector<long> t_bestc(nth,-1);
        vector<double> t_maxdist(nth,0), t_maxeta(nth,-1e9);
        // exact moments via raw power sums (long double)
        vector<long double> S1(nth,0),S2(nth,0),S3(nth,0);
        // positive-tail catalogue: every realization above TAILCUT is recorded with its index,
        // so extreme candidates are reproducible from the seed alone.
        const double TAILCUT = (getenv("TAILCUT") ? atof(getenv("TAILCUT")) : 0.40);
        vector<vector<pair<double,long> > > tail(nth);
        auto work2 = [&](unsigned tid){
            for (long c=c0+tid; c<c1; c+=nth) {
                rgen g(catseed(seed0,c));
                auto cat = sample_global_catalogue(Gamma, Rmax, taut, at, rhoVt, g, jt_nuc_max);
                { int N=(int)cat.size(); vector<pair<double,int> > e(N);
                  for(int i=0;i<N;i++) e[i]={cat[i][0]+max(0.0,cat[i][1]-L09),i};
                  int kp=min(N,J); if(N>kp) std::nth_element(e.begin(),e.begin()+kp,e.end());
                  double md=0,me=-1e9; for(int i=0;i<kp;i++){md=max(md,cat[e[i].second][1]);me=max(me,cat[e[i].second][0]);}
                  t_maxdist[tid]=max(t_maxdist[tid],md); t_maxeta[tid]=max(t_maxeta[tid],me); }
                auto cs = prefilter(cat, L09, 6*J);
                Traj tr; evolve(K09, &cs, tr);
                long double x = interpolate(tk09, tr.dC);
                S1[tid]+=x; S2[tid]+=x*x; S3[tid]+=x*x*x; t_n[tid]++;
                if(x<t_min[tid])t_min[tid]=x; if(x>t_max[tid])t_max[tid]=x;
                if(x>t_bestdC[tid]){t_bestdC[tid]=x; t_bestc[tid]=c;}
                if(x>TAILCUT) tail[tid].push_back({(double)x, c});
            }
        };
        vector<thread> pool; for(unsigned t=0;t<nth;t++) pool.emplace_back(work2,t); for(auto&th:pool)th.join();
        long double s1=0,s2=0,s3=0; long n=0; double gmin=1e9,gmax=-1e9,gbest=-1e9,gmd=0,gme=-1e9; long gbestc=-1;
        for(unsigned t=0;t<nth;t++){ s1+=S1[t]; s2+=S2[t]; s3+=S3[t]; n+=t_n[t];
            gmin=min(gmin,t_min[t]); gmax=max(gmax,t_max[t]); gmd=max(gmd,t_maxdist[t]); gme=max(gme,t_maxeta[t]);
            if(t_bestdC[t]>gbest){gbest=t_bestdC[t]; gbestc=t_bestc[t];} }
        double mean=(double)(s1/n);
        double var=(double)(s2/n)-mean*mean;
        double sd=sqrt(var);
        double m3=(double)(s3/n) - 3.0*mean*(double)(s2/n) + 2.0*mean*mean*mean;
        double skew=m3/pow(var,1.5);
        int gmenucidx=finditerG(gme,taut); double gmenuc=(gmenucidx>=0&&gmenucidx<(int)taut.size())?taut[gmenucidx][0]:NAN;
        cout << setprecision(8);
        cout << "### SEARCH RESULT chunk [" << c0 << "," << c1 << ")  N=" << n << "\n";
        cout << "dC_mean=" << mean << " dC_std=" << sd << " dC_skew=" << skew
             << " dC_min=" << gmin << " dC_max=" << gmax << "\n";
        cout << "best: cstar=" << gbestc << " dC=" << gbest << "\n";
        cout << "ball_adequacy_ratio=" << gmd/Rmax << " (maxdist=" << gmd << " Rmax=" << Rmax << ")\n";
        cout << "time_cutoff_adequacy: max_nuc_cosmic_time_firstJ=" << gmenuc << " (jt_nuc_max idx=" << jt_nuc_max << ")\n";
        // write compact summary line for aggregation
        {
            ofstream fo(("search_"+tag+"_"+to_string(c0)+"_"+to_string(c1)+".txt").c_str());
            fo << setprecision(10)
               << "N " << n << "\nsum1 " << (double)s1 << "\nsum2 " << (double)s2 << "\nsum3 " << (double)s3
               << "\nmin " << gmin << "\nmax " << gmax << "\nbest_c " << gbestc << "\nbest_dC " << gbest
               << "\nball_ratio " << gmd/Rmax << "\nmaxnuc_t " << gmenuc << "\n";
        }
        // write the positive-tail catalogue (sorted, descending): reproducible candidate list
        {
            vector<pair<double,long> > allt;
            for (unsigned t=0;t<nth;t++) for (auto& p : tail[t]) allt.push_back(p);
            sort(allt.begin(), allt.end(), [](const pair<double,long>&a, const pair<double,long>&b){ return a.first>b.first; });
            ofstream ft(("tail_"+tag+"_"+to_string(c0)+"_"+to_string(c1)+".txt").c_str());
            ft << "# deltaC(0.9kmax,tk)   cstar   (seed = catseed(seed0=" << seed0 << ", cstar); kfrac_min=" << kfmin
               << ", Rmax=" << Rmax << ", tailcut=" << TAILCUT << ")\n";
            ft << setprecision(10);
            for (auto& p : allt) ft << p.first << "   " << p.second << "\n";
            cout << "tail events above " << TAILCUT << ": " << allt.size() << "\n";
        }
        return 0;
    }

    // =====================================================================
    // catonly mode: catalogue_A_g<c>.dat for every c in [c0,c1), NO kernel
    // build and NO nested-radii evolution at all -- per "search" mode's own
    // measured cost breakdown (see file header), the per-scale kernel build
    // is ~99% of "profile" mode's cost while sample_global_catalogue() itself
    // is cheap (measured: 200 catalogues, ~8.5MB/each at the true ~211k-bubble
    // size for this Rmax/tnuc_cut, in 19.4s wall on 10 threads). This mode
    // skips the kernel build entirely and just writes the raw catalogues, for
    // "profbatch" (same binary, list= mode) to build the Ns kernels ONCE and
    // batch-evolve all of them cheaply afterward -- profbatch needs one file
    // per catalogue (it reads a list of paths), so this writes exactly that,
    // NOT a batched multi-catalogue file (an intermediate version tried that
    // and had to be reverted for this reason). Sharded into subdirectories
    // (1000 catalogues/dir) to keep any single directory's entry count sane
    // on a shared NFS filesystem.
    // =====================================================================
    if (mode == "catonly") {
        { ofstream fb(("bkg_"+tag+".dat").c_str());
          fb << "# t  a  H  calH\n" << setprecision(10);
          int sb=(int)at.size()/2000; if(sb<1)sb=1;
          for (int jt=0;jt<(int)at.size();jt+=sb) fb << at[jt][0] << " " << at[jt][1] << " " << Ht[jt][1] << " " << at[jt][1]*Ht[jt][1] << "\n"; }
        cout << "# catonly: wrote bkg_" << tag << ".dat ; generating [" << c0 << "," << c1 << ")\n";
        const unsigned nth = nthreads_env();
        std::atomic<long> done(0);
        const long SHARD = 1000;
        auto cwork = [&](unsigned tid){
            for (long c=c0+tid; c<c1; c+=nth) {
                rgen g(catseed(seed0,c));
                auto cat = sample_global_catalogue(Gamma, Rmax, taut, at, rhoVt, g, jt_nuc_max);
                if ((long)cat.size() > catsize_max()) {   // runaway guard, see catsize_max()
                    cerr << "ANOMALY c=" << c << " size=" << cat.size() << " -- SKIPPED\n"; cerr.flush();
                    continue;
                }
                string dir = "shard_" + to_string(c / SHARD);
                { struct stat st; if (stat(dir.c_str(), &st) != 0) mkdir(dir.c_str(), 0755); }
                ofstream fh((dir + "/catalogue_" + tag + "_g" + to_string(c) + ".dat").c_str());
                fh << "# eta_nuc(conformal)   d_comoving   (global k-independent catalogue, Rmax=" << Rmax << ")\n";
                fh << setprecision(17);
                for (auto& b : cat) fh << b[0] << "   " << b[1] << "\n";
                long d = ++done;
                if (tid == 0 && (d % 5000) == 0) cerr << "  " << d << "/" << (c1-c0) << "\n";
            }
        };
        vector<thread> pool; for(unsigned t=0;t<nth;t++) pool.emplace_back(cwork,t); for(auto&th:pool)th.join();
        cout << "# catonly: done, " << (c1-c0) << " catalogues written\n";
        return 0;
    }

    // =====================================================================
    // profile mode: evolve ONE catalogue (cstar=c1) at all nested radii
    // =====================================================================
    const long cstar = c1;
    // Nested evaluation scales, DECOUPLED from the ball radius: the largest reported patch must
    // sit comfortably INSIDE the sampling ball, otherwise its outside-entering population is
    // truncated. Ball is 1/(kfmin*kmax); scan starts at KSCAN_MIN*kmax (default 0.25) so
    // L_max = 1/(0.25 kmax) is well within Rmax = 1/(kfmin kmax) for kfmin <= 0.1.
    // Per-scale ball-adequacy ratios are written to the compaction table for auditing.
    vector<double> kfr;
    { double f0 = (getenv("KSCAN_MIN") ? atof(getenv("KSCAN_MIN")) : 0.25);
      if (f0 < kfmin) f0 = kfmin;
      double f1 = (getenv("KSCAN_MAX") ? atof(getenv("KSCAN_MAX")) : 3.0);
      int Ns = (getenv("KSCAN_N") ? atoi(getenv("KSCAN_N")) : 40);
      double r = pow(f1/f0, 1.0/(Ns-1));
      for (int i=0;i<Ns;i++) kfr.push_back(f0*pow(r,(double)i));
    }
    const int Ns = (int)kfr.size();
    vector<double> kvec(Ns), Lvec(Ns), tkv(Ns);
    for (int i=0;i<Ns;i++){ kvec[i]=kfr[i]*kmax; Lvec[i]=1.0/kvec[i]; tkv[i]=findtk(kvec[i],tkmax,at,Ht); }

    // =====================================================================
    // profbatch mode: the same outputs as "profile", for MANY catalogues read
    // from file, with each scale's kernel built ONCE for the whole batch.
    // Loop order is scale OUTER / catalogue INNER -- that is the whole point.
    // =====================================================================
    if (mode == "profbatch") {
        const string listf = opt("list");
        if (listf.empty()) { cerr << "FATAL: profbatch needs list=<file> (lines '<id> <catfile>')\n"; return 1; }
        string outdir = opt("outdir", ".");
        if (!outdir.empty() && outdir[outdir.size()-1] != '/') outdir += "/";
        vector<string> ids, paths;
        { ifstream fi(listf.c_str());
          if (!fi) { cerr << "FATAL: cannot open list " << listf << "\n"; return 1; }
          string line;
          while (getline(fi, line)) {
              if (line.empty() || line[0] == '#') continue;
              stringstream ss(line); string a, b;
              if (!(ss >> a >> b)) continue;
              ids.push_back(a); paths.push_back(b);
          } }
        const int M = (int)ids.size();
        if (M == 0) { cerr << "FATAL: empty list " << listf << "\n"; return 1; }
        const unsigned nth = nthreads_env();
        cout << "# profbatch: M=" << M << " catalogues, Ns=" << Ns
             << " scales, threads=" << nth << ", outdir=" << outdir << "\n" << flush;

        // ---- pass 1: read + REDUCE ------------------------------------------
        // Keep only the union over scales of the 8J earliest-ENTERING points, in
        // ORIGINAL FILE ORDER.  The per-scale prefilter then selects exactly the
        // same 8J set with exactly the same index tie-breaking as it would on the
        // full 2e5-point catalogue, at 1/30 of the memory.
        vector<vector<double> > red_e(M), red_d(M);
        vector<long> ncat(M, 0);
        vector<double> sc_ratio((size_t)M * Ns, 0.0), sc_nuc((size_t)M * Ns, -1e9);
        // GRID GATE.  eta_nuc must be EXACTLY a tabulated node taut[jt][1]: the evolver
        // places a bubble with finditerG(eta_nuc, taut), which returns jt-1 instead of jt
        // if eta_nuc is even one ulp low.  This catches BOTH a lossy catalogue writer and
        // a background grid that does not match the one the catalogue was drawn on (the
        // splitting run uses tmax=2, this one tmax=30; dt=dtref is shared, but that is an
        // assumption and assumptions get checked).
        vector<double> gridres(M, 0.0);
        {
            std::atomic<int> next(0);
            auto rworker = [&]() {
                int m;
                while ((m = next.fetch_add(1)) < M) {
                    vector<double> E, D;
                    { ifstream fi(paths[m].c_str());
                      if (!fi) continue;
                      string line;
                      while (getline(fi, line)) {
                          if (line.empty() || line[0] == '#') continue;
                          double e, d; stringstream ss(line);
                          if (!(ss >> e >> d)) continue;
                          E.push_back(e); D.push_back(d);
                      } }
                    int N = (int)E.size();
                    if (N == 0) continue;
                    vector<char> keep(N, 0);
                    vector<pair<double,int> > ent(N);
                    for (int i = 0; i < Ns; i++) {
                        double L = Lvec[i];
                        for (int j = 0; j < N; j++) ent[j] = { E[j] + max(0.0, D[j]-L), j };
                        int kp8 = min(N, 8*J);
                        if (N > kp8) std::nth_element(ent.begin(), ent.begin()+kp8, ent.end());
                        for (int j = 0; j < kp8; j++) keep[ent[j].second] = 1;
                        int kp = min(N, J);
                        if (kp8 > kp) std::nth_element(ent.begin(), ent.begin()+kp, ent.begin()+kp8);
                        double md = 0, me = -1e9;
                        for (int j = 0; j < kp; j++) { md = max(md, D[ent[j].second]); me = max(me, E[ent[j].second]); }
                        sc_ratio[(size_t)m*Ns+i] = md/Rmax; sc_nuc[(size_t)m*Ns+i] = me;
                    }
                    for (int j = 0; j < N; j++) if (keep[j]) { red_e[m].push_back(E[j]); red_d[m].push_back(D[j]); }
                    ncat[m] = N;
                    double gr = 0.0;
                    for (double e : red_e[m]) {
                        int jt = (int)finditerG(e, taut);
                        gr = max(gr, fabs(e - taut[jt][1]));
                    }
                    gridres[m] = gr;
                }
            };
            vector<thread> pool; for (unsigned t=0;t<nth;t++) pool.emplace_back(rworker); for (auto&th:pool) th.join();
        }
        { long bad = 0; long nmin = 1L<<62, nmax = 0; size_t rmax_ = 0;
          for (int m = 0; m < M; m++) { if (!ncat[m]) { bad++; cerr << "FATAL: unreadable/empty catalogue " << paths[m] << "\n"; }
                                        else { nmin = min(nmin, ncat[m]); nmax = max(nmax, ncat[m]); rmax_ = max(rmax_, red_e[m].size()); } }
          if (bad) return 4;
          cout << "# profbatch: catalogue sizes " << nmin << " .. " << nmax
               << ", reduced to <= " << rmax_ << " points (union of the " << Ns
               << " per-scale 8J prefilters)\n" << flush; }
        { double gr = 0.0; for (int m = 0; m < M; m++) gr = max(gr, gridres[m]);
          cout << "# profbatch GRID GATE: max |eta_nuc - taut[finditerG(eta_nuc)][1]| = "
               << gr << " (must be 0; dt=" << dt << ")\n" << flush;
          if (gr > 0.0) { cerr << "FATAL: catalogue eta_nuc values are not exactly on this "
                                  "run's taut grid (max offset " << gr << ", dt " << dt
                               << ").  Either the catalogue writer is lossy or the background "
                                  "grid differs from the one it was drawn on.\n"; return 4; } }

        // ---- headers + background, once per id -------------------------------
        for (int m = 0; m < M; m++) {
            ofstream fo((outdir+"profile_"+tag+"_"+ids[m]+".dat").c_str());
            fo << "# t  L  k  deltaC  q(=v)  F  Pi  phi  psi  LaplPi  dp   (id=" << ids[m]
               << ", tag=" << tag << ", from catalogue file " << paths[m] << ")\n";
            if (!fo) { cerr << "FATAL: cannot write " << outdir << "profile_" << tag << "_" << ids[m] << ".dat\n"; return 4; }
        }
        { int sb=(int)at.size()/2000; if(sb<1)sb=1;
          for (int m = 0; m < M; m++) {
              ofstream fb((outdir+"bkg_"+tag+"_"+ids[m]+".dat").c_str());
              fb << "# t  a  H  calH\n" << setprecision(10);
              for (int jt=0;jt<(int)at.size();jt+=sb)
                  fb << at[jt][0] << " " << at[jt][1] << " " << Ht[jt][1] << " " << at[jt][1]*Ht[jt][1] << "\n";
              if (!fb) { cerr << "FATAL: cannot write bkg for " << ids[m] << "\n"; return 4; }
          } }

        // ---- pass 2: scale OUTER, catalogue INNER ----------------------------
        // 11 stored compaction quantities per (catalogue, scale)
        vector<double> comp((size_t)M * Ns * 11, 0.0);
        const double calH09 = interpolate(tk09,at)*interpolate(tk09,Ht);
        // The output thinning stride must be FIXED before any thread writes, so it is
        // taken from the background grid exactly as mode "profile" takes it from
        // trs[0].dC.size(): rhoevolutionNG_new returns one row per background timestep.
        const int ntglob = (int)at.size();
        // nrows = target rows per scale in the long table (default 500, the shipped
        // thinning). nrows=0 writes EVERY background step, which is what a figure that
        // resolves the transition needs: the trajectory is already computed in full, the
        // stride only decides how much of it reaches disk, so this costs nothing but file
        // size. Any other positive value thins to about that many rows.
        const int nrows_opt = atoi(opt("nrows", "500").c_str());
        int stride = (nrows_opt <= 0) ? 1 : ntglob/nrows_opt;
        if (stride < 1) stride = 1;
        for (int i = 0; i < Ns; i++) {
            double t0k = (double)clock() / CLOCKS_PER_SEC;
            Kern K = build_kern(kvec[i]);
            double t1k = (double)clock() / CLOCKS_PER_SEC;
            std::atomic<int> next(0);
            auto eworker = [&]() {
                int m;
                while ((m = next.fetch_add(1)) < M) {
                    // prefilter on the reduced set == prefilter on the full catalogue
                    int N = (int)red_e[m].size();
                    vector<pair<double,int> > ent(N);
                    for (int j = 0; j < N; j++) ent[j] = { red_e[m][j] + max(0.0, red_d[m][j]-Lvec[i]), j };
                    int keep = min(N, 8*J);
                    if (N > keep) std::nth_element(ent.begin(), ent.begin()+keep, ent.end());
                    std::sort(ent.begin(), ent.begin()+keep);
                    vector<vector<double> > cs; cs.reserve(keep);
                    for (int j = 0; j < keep; j++)
                        cs.push_back(vector<double>{ red_e[m][ent[j].second], red_d[m][ent[j].second] });
                    Traj tr; evolve(K, &cs, tr);
                    const int nt = (int)tr.dC.size();
                    if (nt != ntglob) { cerr << "FATAL: trajectory length " << nt
                        << " != background grid " << ntglob << " (the stride assumption is broken)\n";
                        std::abort(); }
                    { ofstream fo((outdir+"profile_"+tag+"_"+ids[m]+".dat").c_str(), std::ios::app);
                      fo << setprecision(10);
                      for (int jt = 0; jt < nt; jt += stride)
                          fo << tr.dC[jt][0] << " " << Lvec[i] << " " << kvec[i] << " " << tr.dC[jt][1] << " "
                             << tr.v[jt][1] << " " << tr.F[jt][1] << " " << tr.Pi[jt][1] << " "
                             << tr.phi[jt][1] << " " << tr.psi[jt][1] << " "
                             << tr.LPi[jt][1] << " " << tr.dP[jt][1] << "\n";
                      if (!fo) { cerr << "FATAL: append failed for " << ids[m] << "\n"; std::abort(); } }
                    double* C = &comp[((size_t)m*Ns+i)*11];
                    double dctk = interpolate(tkv[i], tr.dC);
                    double calHk = interpolate(tkv[i],at)*interpolate(tkv[i],Ht);
                    C[0] = dctk;
                    C[1] = pow(calHk*Lvec[i],2.0)*dctk;
                    C[2] = interpolate(tk09, tr.dC);
                    C[3] = pow(calH09*Lvec[i],2.0)*C[2];
                    C[4] = interpolate(tkv[i], tr.v);
                    C[5] = interpolate(tkv[i], tr.F);
                    C[6] = interpolate(tkv[i], tr.R);
                    C[7] = interpolate(tkv[i], tr.dN);
                    C[8] = interpolate(tkv[i], tr.psi);
                    C[9] = interpolate(tkv[i], tr.phi);
                    C[10] = 1.0;                       // written flag
                }
            };
            vector<thread> pool; for (unsigned t=0;t<nth;t++) pool.emplace_back(eworker); for (auto&th:pool) th.join();
            double t2k = (double)clock() / CLOCKS_PER_SEC;
            cout << "  scale " << i+1 << "/" << Ns << "  k/kmax=" << kfr[i] << " L=" << Lvec[i]
                 << "  kernel=" << (t1k-t0k) << " core-s  evolve(" << M << ")=" << (t2k-t1k)
                 << " core-s\n" << flush;
        }

        // ---- compaction tables ------------------------------------------------
        long nmiss = 0;
        for (int m = 0; m < M; m++) {
            ofstream fo((outdir+"compaction_"+tag+"_"+ids[m]+".dat").c_str());
            fo << "# r  L  k  tk(k)  deltaC  C_lin  deltaC_at_tk09  C_at_tk09  q  F  ball_ratio  Rcurv  deltaN  psi  phi\n";
            fo << "# id=" << ids[m] << " catalogue=" << paths[m] << " npoints=" << ncat[m] << "\n";
            fo << "# same columns, same estimator and same frame conventions as mode 'profile'.\n";
            fo << setprecision(10);
            double mr = 0, mn = -1e9;
            for (int i = 0; i < Ns; i++) {
                const double* C = &comp[((size_t)m*Ns+i)*11];
                if (C[10] != 1.0) nmiss++;
                mr = max(mr, sc_ratio[(size_t)m*Ns+i]); mn = max(mn, sc_nuc[(size_t)m*Ns+i]);
                fo << Lvec[i] << " " << Lvec[i] << " " << kvec[i] << " " << tkv[i] << " " << C[0] << " " << C[1] << " "
                   << C[2] << " " << C[3] << " " << C[4] << " " << C[5] << " " << sc_ratio[(size_t)m*Ns+i] << " "
                   << C[6] << " " << C[7] << " " << C[8] << " " << C[9] << "\n";
            }
            int mni = finditerG(mn, taut); double mnt = (mni>=0 && mni<(int)taut.size()) ? taut[mni][0] : NAN;
            cout << "### PROFBATCH " << ids[m] << " npoints=" << ncat[m]
                 << " ball_adequacy_ratio=" << mr << " max_nuc_cosmic_time_firstJ=" << mnt << "\n";
        }
        if (nmiss) { cerr << "FATAL: " << nmiss << " (catalogue,scale) cells were never written\n"; return 4; }
        cout << "# profbatch done: M=" << M << " x Ns=" << Ns << ", nt=" << ntglob
             << " stride=" << stride << " (" << (ntglob+stride-1)/stride << " rows per scale)\n";
        return 0;
    }

    rgen g(catseed(seed0,cstar));
    auto cat = sample_global_catalogue(Gamma, Rmax, taut, at, rhoVt, g, jt_nuc_max);
    cout << "# profile: cstar=" << cstar << " catalogue_size=" << cat.size() << " Ns=" << Ns << "\n";

    // write catalogue
    { ofstream fh(("catalogue_"+tag+"_g"+to_string(cstar)+".dat").c_str());
      fh << "# eta_nuc(conformal)   d_comoving   (global k-independent catalogue, Rmax=" << Rmax << ")\n";
      // 17 DIGITS so the catalogue ROUND-TRIPS EXACTLY.  eta_nuc is a tabulated grid value
      // taut[jt][1] and the evolver locates a bubble with finditerG(eta_nuc, taut); at the
      // former 12 digits the value can land just below its own node, moving the bubble one
      // timestep and shifting delta^C by ~1e-3.  Harmless while only Python read these files,
      // fatal once mode profbatch reads them back.
      fh << setprecision(17);
      for (auto& b : cat) fh << b[0] << "   " << b[1] << "\n"; }

    // evolve at each scale; store full trajectories. Scales are independent -> run several
    // concurrently to fill the node (build_kern also spawns a few threads internally).
    vector<Traj> trs(Ns);
    vector<double> sc_ratio(Ns,0.0), sc_nuc(Ns,-1e9);
    { const unsigned nw = std::max(1u, min<unsigned>(Ns, nthreads_env()/4u + 1u));
      std::atomic<int> next(0);
      auto sworker = [&](){
        int i;
        while ((i = next.fetch_add(1)) < Ns) {
            Kern K = build_kern(kvec[i]);
            auto cs = prefilter(cat, Lvec[i], 8*J);
            { int N=(int)cat.size(); double L=Lvec[i]; vector<pair<double,int> > e(N);
              for(int j=0;j<N;j++) e[j]={cat[j][0]+max(0.0,cat[j][1]-L),j};
              int kp=min(N,J); if(N>kp)std::nth_element(e.begin(),e.begin()+kp,e.end());
              double md=0,me=-1e9; for(int j=0;j<kp;j++){md=max(md,cat[e[j].second][1]);me=max(me,cat[e[j].second][0]);}
              sc_ratio[i]=md/Rmax; sc_nuc[i]=me; }
            evolve(K, &cs, trs[i]);
            cerr << "." << flush;
        }
      };
      vector<thread> sp; for(unsigned t=0;t<nw;t++) sp.emplace_back(sworker); for(auto&th:sp)th.join();
    }
    cerr << "\n";
    double maxratio=0, maxnuc=-1e9;
    for (int i=0;i<Ns;i++){ maxratio=max(maxratio,sc_ratio[i]); maxnuc=max(maxnuc,sc_nuc[i]); }
    int mni=finditerG(maxnuc,taut); double mnt=(mni>=0&&mni<(int)taut.size())?taut[mni][0]:NAN;
    cout << "# profile ball_adequacy_ratio=" << maxratio << " max_nuc_cosmic_time_firstJ=" << mnt << " (jt_nuc_max idx=" << jt_nuc_max << ")\n";

    // full-trajectory long table (thinned)
    { const int nt=(int)trs[0].dC.size();
      const int nrows_opt = atoi(opt("nrows", "500").c_str());
      int stride = (nrows_opt <= 0) ? 1 : nt/nrows_opt; if(stride<1)stride=1;
      ofstream fo(("profile_"+tag+"_g"+to_string(cstar)+".dat").c_str());
      fo << "# t  L  k  deltaC  q(=v)  F  Pi  phi  psi  LaplPi  dp   (cstar=" << cstar << ", tag=" << tag << ")\n";
      fo << setprecision(10);
      for (int i=0;i<Ns;i++) for (int jt=0;jt<nt;jt+=stride)
          fo << trs[i].dC[jt][0] << " " << Lvec[i] << " " << kvec[i] << " " << trs[i].dC[jt][1] << " "
             << trs[i].v[jt][1] << " " << trs[i].F[jt][1] << " " << trs[i].Pi[jt][1] << " "
             << trs[i].phi[jt][1] << " " << trs[i].psi[jt][1] << " "
             << trs[i].LPi[jt][1] << " " << trs[i].dP[jt][1] << "\n"; }

    // compaction profile: at each scale's own horizon crossing tk(k), and at a common t* = tk09.
    // C = (calH * L)^2 * deltaC ; calH = a*H. At horizon crossing calH=k so calH*L=1 -> C=deltaC.
    { ofstream fo(("compaction_"+tag+"_g"+to_string(cstar)+".dat").c_str());
      fo << "# r  L  k  tk(k)  deltaC  C_lin  deltaC_at_tk09  C_at_tk09  q  F  ball_ratio  Rcurv  deltaN  psi  phi\n";
      fo << "# r=L=1/k comoving patch radius. deltaC,C_lin,q,F,Rcurv,deltaN,psi,phi are AT THAT\n";
      fo << "# SCALE'S OWN horizon crossing t=tk(k); the _at_tk09 pair is the same realization at\n";
      fo << "# the COMMON time tk(0.9kmax).\n";
      fo << "# FRAME (read this before applying any collapse threshold):\n";
      fo << "#   deltaC = domain-averaged COMOVING-GAUGE density contrast delta_rho/rho within the\n";
      fo << "#            ball of comoving radius r, from the continuity update\n";
      fo << "#            d(deltarho_C) = (boundary + 2 H LaplPi - 3 H deltarho_C) dt.\n";
      fo << "#            It is a LINEAR density amplitude, NOT itself a compaction.\n";
      fo << "#   C_lin  = (calH*r)^2 * deltaC. NOTE at that scale's own horizon crossing calH*r = 1\n";
      fo << "#            EXACTLY, so C_lin == deltaC there; the two readings are degenerate on this\n";
      fo << "#            column alone, which is why Rcurv and deltaN are provided below.\n";
      fo << "#   Rcurv  = comoving curvature perturbation R = psi - a H q/(rho+P) (the zeta-like\n";
      fo << "#            variable). Use it to fix the frame instead of guessing.\n";
      fo << "#   deltaN = Newtonian/longitudinal-slice density contrast; psi, phi = metric potentials.\n";
      fo << "# ball_ratio = (max distance among the first-J entering bubbles)/Rmax; rows with\n";
      fo << "# ball_ratio -> 1 are truncated by the finite sampling ball and must not be trusted.\n";
      fo << setprecision(10);
      double calH09 = interpolate(tk09,at)*interpolate(tk09,Ht);
      for (int i=0;i<Ns;i++){
          double dctk = interpolate(tkv[i], trs[i].dC);
          double calHk = interpolate(tkv[i],at)*interpolate(tkv[i],Ht);
          double C_tk  = pow(calHk*Lvec[i],2.0)*dctk;
          double dc09  = interpolate(tk09, trs[i].dC);
          double C_09  = pow(calH09*Lvec[i],2.0)*dc09;
          double qtk   = interpolate(tkv[i], trs[i].v);
          double Ftk   = interpolate(tkv[i], trs[i].F);
          double Rtk   = interpolate(tkv[i], trs[i].R);
          double dNtk  = interpolate(tkv[i], trs[i].dN);
          double pstk  = interpolate(tkv[i], trs[i].psi);
          double phtk  = interpolate(tkv[i], trs[i].phi);
          fo << Lvec[i] << " " << Lvec[i] << " " << kvec[i] << " " << tkv[i] << " " << dctk << " " << C_tk << " "
             << dc09 << " " << C_09 << " " << qtk << " " << Ftk << " " << sc_ratio[i] << " "
             << Rtk << " " << dNtk << " " << pstk << " " << phtk << "\n";
      } }

    // background
    { int sb=(int)at.size()/2000; if(sb<1)sb=1;
      ofstream fb(("bkg_"+tag+"_g"+to_string(cstar)+".dat").c_str());
      fb << "# t  a  H  calH\n" << setprecision(10);
      for (int jt=0;jt<(int)at.size();jt+=sb) fb << at[jt][0] << " " << at[jt][1] << " " << Ht[jt][1] << " " << at[jt][1]*Ht[jt][1] << "\n"; }

    // GATE 3 + cross-check summary
    cout << "### PROFILE cstar=" << cstar << "\n";
    cout << "# nested-radii consistency (delta^C at tk09 across scales; smooth = one realization):\n";
    for (int i=0;i<Ns;i++){ if (kfr[i]>=0.7 && kfr[i]<=1.1) {
        cout << "  k/kmax=" << kfr[i] << " L=" << Lvec[i] << " dC(tk09)=" << interpolate(tk09,trs[i].dC) << "\n"; } }
    return 0;
}
