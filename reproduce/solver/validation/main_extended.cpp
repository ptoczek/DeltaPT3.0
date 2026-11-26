// original version of main.cpp, designed with purpose of small scans and plotting intermediate results

#include "functions_optimized.h"
#include <thread>
#include <atomic>
#include <mutex>
#include <cstdlib>

int main (int argc, char *argv[]) {
    
    // parameters of the nucleation rate:
    const double beta = atof(argv[1]);
    const double gammapbeta = atof(argv[2]);
    
    int Nsim = 1000; // number of realizations (optional 3rd command-line argument)
    if (argc > 3) { Nsim = atoi(argv[3]); }
    const int J = 100; // average F for j>J

    clock_t time_req = clock();
    cout << setprecision(4) << fixed;
    
    rgen mt(20260722); // fixed seed: identical bubble histories across scenario builds
      
    // bubble nucleation rate, units are chosen such that H0 = 1;
    function<double(double)> Gamma = [beta, gammapbeta](double t) {
        return exp(beta*t - pow(gammapbeta*beta*t,2.0)/2.0);
    };
    
    int jdmax = 20000; // precision in binning of nucleation distance generating function
    
    // find the time range so that barN(tmin,kmax)=10^-7 and barF(tmax)=10^-5
    vector<double> trange = findtrange(Gamma, 0.0000001, 0.00001);
    // grid end from optional 5th argument (must cover the evaluation time of the chosen k); same dt as the t=100 reference grid
    double tmax_arg = (argc > 5) ? atof(argv[5]) : 1.077;
    double dtref = (100.0 - trange[0]) / 56800.0;
    int jtmax = (int)((tmax_arg - trange[0]) / dtref + 0.5);
    double tmin = trange[0]; double tmax = tmin + jtmax * dtref;
    double dt = (tmax-tmin)/(1.0*jtmax);
   
    // average evolution
    vector<vector<double> > Ft, taut, at, Ht, rhoRt, rhoVt, ttau;
    vector<double> tmp(2);
    tmp = averageevolution(Gamma, tmin, jtmax, dt, Ft, taut, ttau, at, Ht, rhoRt, rhoVt);
        
    int jtn_cut = 0;
    while (jtn_cut < (int)rhoVt.size() - 1 && rhoVt[jtn_cut][1] > 1e-10 * rhoVt[0][1]) { jtn_cut++; }
    jtn_cut += 50; // safety margin beyond the end of the transition

    double kmax = tmp[0]; // maximum value of k that reaches the Hubble horizon
    double tkmax = tmp[1]; // time at which kmax reaches the horizon
    
    string filename, filename2, filename3, filename4, filename5, filename6;
    ofstream outfileF, outfileD1, outfileD2, outfileD3, outfileD4, outfileD5, outfilepdk, outfilePi;

    // print evolution of the average patch
    filename = "bkg_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());

    for (int i = 0; i < at.size(); i++) {
        if (i > jtn_cut + 200 && (i % 8) != 0) { continue; } // thin the output after the transition
        outfileF << at[i][0] << "   " << at[i][1] << "   " << Ht[i][1] << "   " << taut[i][1] << "   " << rhoVt[i][1] << "   " << rhoRt[i][1] << endl;
    }
    outfileF.close();
    
    filename = "tkR_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + ".dat";
    outfileF.open(filename.c_str());
    
    outfileF << tkmax << "   " << kmax << "   " << interpolate(tkmax, Ht) << "   " << Rstar(Gamma, Ft, at, tkmax) << endl;
    outfileF.close();
    
    // list of k/kmax values
    vector<double> klist {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 1.0};
      
    // compute the times when the scales k re-enter horizon
    int jkmax = klist.size();
    vector<double> tklist(jkmax);
    filename = "klist_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jk = 0; jk < jkmax; jk++) {
        klist[jk] = kmax*klist[jk];
        tklist[jk] = findtk(klist[jk], tkmax, at, Ht);
        outfileF << klist[jk] << "   " << tklist[jk] << "   " << interpolate(tklist[jk],Ht) << endl;
    }
    outfileF.close();
    
    double k;
    vector<vector<vector<double> > > FkW(klist.size());
    vector<vector<vector<double> > > Nk(klist.size());
    vector<vector<double> > gamma_w; // Lorentz factor of uncollided bubble walls (flat table)
    vector<vector<vector<double> > > boundary_term(klist.size()); // evaluate the energy flux from j>j_c bubbles from their time and distance distributions
    vector<vector<vector<double> > > LaplPi_term(klist.size()); // evaluate the Laplacian of the anisotropic stress from j>j_c bubbles from their time and distance distributions
    vector<vector<vector<double> > > v_term(klist.size()); // evaluate the velocity scalar potential from j>j_c bubbles from their time and distance distributions
    vector<vector<vector<double> > > Pi_term(klist.size()); // evaluate the anisotropic stress scalar potential from j>j_c bubbles from their time and distance distributions

    // evolution of wall gamma factor for uncollided bubble gamma_w[jt][jt_n][t,t_n,tau,tau_n,gamma*sigma]
    cout << "Starting computation of gamma\n";
    gamma_w = gamma_w_fun(taut, at, Ht, rhoVt[0][1], jtn_cut); // gamma_w[jt_n][jt][t,t_n,tau,tau_n,gamma*sigma] 

    // compute the constant term in the perturbed velocity potential
    vector<vector<double> > avgvtab, avgPitab;

    // avgv and avgPi run inside the parallel kernel stage of the k loop below

    filename = "avgv_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jk = 0; jk < avgvtab.size(); jk++) {
        outfileF << avgvtab[jk][0] << "   " << avgvtab[jk][1] << endl;
    }
    outfileF.close();

    filename = "avgPi_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jk = 0; jk < avgPitab.size(); jk++) {
        outfileF << avgPitab[jk][0] << "   " << avgPitab[jk][1] << endl;
    }
    outfileF.close();

    // initialize delta binning
    int Nbins = 10000, jbin;
    double xbin = 1.0 / (1.0 * Nsim * 2.0 / (1.0 * Nbins)); // to properly normalize the distributions
    vector<vector<double> > deltaNbins(Nbins, vector<double>(jkmax + 1));
    for (int j = 0; j < Nbins; j++) {
        deltaNbins[j][0] = 2.0 * j / (1.0 * Nbins - 1.0) - 1.0;
        for (int jk = 0; jk < kmax; jk++) {
            deltaNbins[j][jk + 1] = 0.0;
        }
    }
    vector<vector<double> > phibins = deltaNbins;
    vector<vector<double> > psibins = deltaNbins;
    vector<vector<double> > deltaCbins = deltaNbins;
    vector<vector<double> > Rbins = deltaNbins;


    // this part can be computed separately to generate intermediate results independent of simulations - switched off as it messes up with RAM
    /*
    
    vector<vector<vector<vector<double> > > > pdk(klist.size());

    for (int jk = 0; jk < jkmax; jk++) {
        k = klist[jk];
        cout << "jk = " << jk << ", k = " << k << endl;

        cout << "Compute Nk\n";
        // evolution of expected number of bubbles, Nk[jk][jt][t,N,dN/dt]
        Nk[jk] = Nbark(Gamma, k, Ft, taut, at);
        if (interpolate(tklist[jk], Nk[jk]) < J) {
            cout << "WARNING: Nbark at horizon reentry is smaller than J\n";
        }

        cout << "Compute pdk\n";
        // distributions of nucleation distances, pdk[jk][jt][jd][d,CDF]
        pdk[jk] = ddist(Gamma, k, jdmax, Ft, taut, at, ttau);


        cout << "Compute FkW\n";
        // evolution from j>J bubbles FkW[jk][jt][t,F]
        FkW[jk] = Fk(Gamma, Nk[jk], k, J + 1, taut, at);

        cout << "Compute FkW2\n";
        // evolution from j>J bubbles FkW[jk][jt][t,F]
        FkW2[jk] = Fk2(Nk[jk], pdk[jk], k, J + 1, taut);

        cout << "boundary_term\n";
        // boundary_term[jk][jt][t, \mathcal B(t,k)]
        boundary_term[jk] = boundary_term_fun(Gamma, k, J+1, Nk[jk], at, Ht, taut, Ft, gamma_w);

        cout << "computed boundary_term\n";

        // numerical check, switched off
        
        // cout << "boundary_term2\n";
        // boundary_term2[jk] = boundary_term_fun2(k, J + 1, Nk[jk], pdk[jk], at, Ht, taut, Ft, gamma_w_tmp);
        

    }
    */
    
    //vector<vector<vector<Row> > > gamma_w_c; // Lorentz factor of collided bubble walls - outdated idea, keep for making plots, then remove

    //gamma_w_c = gamma_w_c_fun(taut, at, Ht, gamma_w);

    
    // bunch of outputs below
    /*
    //output the boundary term
    filename = "boundary_approx_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < boundary_term[0].size(); jt++) {
        outfileF << boundary_term[0][jt][0]; // time
        // for(int jk = 12; jk < 13; jk++){
        for (int jk = 0; jk < jkmax; jk++) {
            outfileF << "   " << boundary_term[jk][jt][1]; // value of boundary_term for given k
        }
        outfileF << endl;
    }
    outfileF.close();
    
    
    //output the boundary term
    filename = "boundary_check_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < boundary_term[12].size(); jt++) {
        outfileF << boundary_term[12][jt][0] << "   " << boundary_term[12][jt][1] << "   " << boundary_term2[12][jt][1] << endl;
    }
    outfileF.close();
    */
    /*
    //output pdk for k = 0.9kmax
    for (int i = 0; i < pdk[12].size(); i++) {
        if (i % 320 == 1) {
            filename = "pdk_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_t_" + to_string_prec(taut[i][0], 3) + ".dat";
            outfileF.open(filename.c_str());
            for (int jd = 0; jd < pdk[12][i].size(); jd++) {
                outfileF << pdk[12][i][jd][0] << "   " << pdk[12][i][jd][1] << "   " << pdk[12][i][jd][2] << endl;
            }
            outfileF.close();
        }
    }

    cout << "1.0 / k = " << 1.0 / klist[12] << endl;

    //output R_n vs R_H
    filename = "R_n_vs_R_H_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < R_n_vs_R_H.size(); jt++) {
        outfileF << R_n_vs_R_H[jt][0] << "   " << R_n_vs_R_H[jt][1] << "   " << R_n_vs_R_H[jt][2] << "   " << R_n_vs_R_H[jt][3] << "   " << R_n_vs_R_H[jt][4] << endl;

    }
    outfileF.close();
    
    // output the evolution of Lorentz factor
    for (int i = 0; i < gamma_w.size(); i++) {
        if (i % 320 == 0) {
            filename = "gamma_w2_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_t_" + to_string_prec(gamma_w[i][0][0], 3) + ".dat";
            outfileF.open(filename.c_str());
            for (int jt = 0; jt < gamma_w[i].size(); jt++) {
                outfileF << gamma_w[i][jt][0] << "   " << gamma_w[i][jt][1] << "   " << gamma_w[i][jt][2] << "   " << gamma_w[i][jt][3] << "   " << gamma_w[i][jt][4] << endl;
            }
            outfileF.close();
        }
    }

    // we want to print out the evolution of Lorentz factor after collision for bubble nucleated at t = -0.89 (jt = 1280)
    
    int itn = 1280; 
    vector<vector<Row> > gamma_w_c_print;
    vector<Row> tmp2d;

    gamma_w_c_print = gamma_w_c[0];

    cout << endl << gamma_w_c_print.size() << endl;

    for (int i = 0; i < gamma_w_c_print.size(); i++) {
        if (i % ((gamma_w_c_print.size()+1)/10) == 1) {
            cout << i << endl;
            filename = "gamma_w_c2_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_tn_" + to_string_prec(gamma_w_c_print[i][0].t_n, 3) + "_tc_" + to_string_prec(gamma_w_c_print[i][0].t_c, 3) + ".dat";
            outfileF.open(filename.c_str());
            for (int jt = 0; jt < gamma_w_c_print[i].size(); jt++) {
                outfileF << gamma_w_c_print[i][jt].t << "   " << gamma_w_c_print[i][jt].t_n << "   " << gamma_w_c_print[i][jt].t_c << "   " << gamma_w_c_print[i][jt].tau << "   " << gamma_w_c_print[i][jt].tau_n << "   " << gamma_w_c_print[i][jt].tau_c << "   " << gamma_w_c_print[i][jt].gamma << endl;
            }
            outfileF.close();
        }
    }
    */

    /*
    filename = "Fk_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + ".dat";
    outfileF.open(filename.c_str());
    filename2 = "deltak_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + ".dat";
    outfileD1.open(filename2.c_str());
    filename3 = "phik_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + ".dat";
    outfileD2.open(filename3.c_str());
    filename4 = "psik_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + ".dat";
    outfileD3.open(filename4.c_str());
    filename5 = "dNdt_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat"; // need to commento out this if we don't implement extra corrections
    outfileD4.open(filename5.c_str());
    filename6 = "An_stress_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfilePi.open(filename6.c_str());
    */

    ofstream outfile_c; // combined results from first 10 sims - print out everything we can
    string filename_c;

    ofstream outfile_bub, outfile_check;
    string filename_bub;
    
    vector<vector<vector<double> > > pdk; // this object is the most expensive in terms of RAM memory, so we want to keep it only for the value of k we're currently working on

    // generate Nsim realizations
    double x0;
    int output_counter = 0, output_counter2 = 0, output_counter_rand = 0; // to avoid generating too many output files
    vector<vector<double> > F, delta, phi, psi, v, Boundary, R;
    vector<vector<double> > F2, delta2, phi2, psi2, v2, Boundary2, R2, Lapl_phi2, delta_C2, Pi2, Lapl_Pi2, deltarhoR, deltarhoR3; // testing Ville's system
    vector<vector<double> > Pi, Lapl_Pi; // anisotropic stress and its Laplacian
    vector<vector<double> > dNdttab; // check how much perturbations impact dN/dt
    vector<vector<vector<double> > > deltapd; // check how much perturbations impact pd
    vector<vector<double> > delta_C; // new, super smart method

    vector<vector<double>> Nbubblest; // # of bubbles as a function of time

    vector<vector<double> > avg_Boundary; // identify why mean delta_C != 0
    for (int i = 0; i < at.size(); i++) {
        tmp[0] = at[i][0];
        tmp[1] = 0.0;
        avg_Boundary.emplace_back(tmp);
    }

    vector<vector<double> > avg_F; // identify why mean delta_C != 0
    for (int i = 0; i < at.size(); i++) {
        tmp[0] = at[i][0];
        tmp[1] = 0.0;
        avg_F.emplace_back(tmp);
    }

    vector<vector<double> > avg_deltaC; // identify why mean delta_C != 0
    for (int i = 0; i < at.size(); i++) {
        tmp[0] = at[i][0];
        tmp[1] = 0.0;
        avg_deltaC.emplace_back(tmp);
    }

    vector<vector<double> > avg_Nbub; // identify why mean delta_C != 0
    for (int i = 0; i < at.size(); i++) {
        tmp[0] = at[i][0];
        tmp[1] = 0.0;
        avg_Nbub.emplace_back(tmp);
    }

    vector<vector<double> > avg_v; // identify why mean delta_C != 0
    for (int i = 0; i < at.size(); i++) {
        tmp[0] = at[i][0];
        tmp[1] = 0.0;
        avg_v.emplace_back(tmp);
    }

    vector<vector<double> > avg_phi; // identify why mean delta_C != 0
    for (int i = 0; i < at.size(); i++) {
        tmp[0] = at[i][0];
        tmp[1] = 0.0;
        avg_phi.emplace_back(tmp);
    }

    vector<vector<double> > avg_psi; // identify why mean delta_C != 0
    for (int i = 0; i < at.size(); i++) {
        tmp[0] = at[i][0];
        tmp[1] = 0.0;
        avg_psi.emplace_back(tmp);
    }

    vector<vector<double> > avg_Pi; // identify why mean delta_C != 0
    for (int i = 0; i < at.size(); i++) {
        tmp[0] = at[i][0];
        tmp[1] = 0.0;
        avg_Pi.emplace_back(tmp);
    }

    vector<vector<double> > avg_laplPi; // identify why mean delta_C != 0
    for (int i = 0; i < at.size(); i++) {
        tmp[0] = at[i][0];
        tmp[1] = 0.0;
        avg_laplPi.emplace_back(tmp);
    }

    vector<vector<double> > sim_bubbles; // collect nucleation times and distances of all bubbles in a given simulation

    // big loop over different volumes of evolving patch
    //for (int jk = 0; jk < jkmax; jk++) {
    int jk_sel = (argc > 4) ? atoi(argv[4]) : 12; // k index from optional 4th argument
    for(int jk = jk_sel; jk < jk_sel + 1; jk++){
        k = klist[jk];
        cout << "jk = " << jk << ",k = " << k << endl;

        // bin the distribution of nucleation distances of bubbles - no normalization bc we don't know the # of bubbles before simulations start
        double dmax = 1. / k + taut[taut.size() - 1][1] - taut[0][1];
        // distbins removed: it was only used in commented-out diagnostics and cost 4.5 GB on long grids

        cout << "Compute Nk\n";
        // evolution of expected number of bubbles, Nk[jk][jt][t,N,dN/dt]
        Nk[jk] = Nbark(Gamma, k, Ft, taut, at);
        if (interpolate(tklist[jk], Nk[jk]) < J) {
            cout << "WARNING: Nbark at horizon reentry is smaller than J\n";
        }

        cout << "Compute kernels (parallel)\n";
        {
            thread th_av([&]() { avgv(Gamma, Ft, taut, at, Ht, rhoRt, gamma_w, avgvtab); });
            thread th_ap([&]() { avgPi(Gamma, Ft, taut, at, Ht, rhoRt, gamma_w, avgPitab); });
            thread th_pd([&]() { pdk = ddist(Gamma, k, jdmax, Ft, taut, at, ttau); });
            thread th_b([&]() { boundary_term[jk] = boundary_term_fun(Gamma, k, J + 1, Nk[jk], at, Ht, taut, Ft, gamma_w); });
            thread th_l([&]() { LaplPi_term[jk] = LaplPi_term_fun(Gamma, k, J + 1, Nk[jk], at, Ht, taut, Ft, gamma_w); });
            thread th_v([&]() { v_term[jk] = v_term_fun(Gamma, k, J + 1, Nk[jk], at, Ht, taut, Ft, gamma_w); });
            thread th_p([&]() { Pi_term[jk] = Pi_term_fun(Gamma, k, J + 1, Nk[jk], at, Ht, taut, Ft, gamma_w); });
            th_pd.join();
            FkW[jk] = Fk2(Nk[jk], pdk, k, J + 1, taut);
            th_b.join(); th_l.join(); th_v.join(); th_p.join(); th_av.join(); th_ap.join();
        }


        filename = "remnant_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfile_check.open(filename.c_str());
        for (int jt = 0; jt < boundary_term[jk].size(); jt++) {
            outfile_check << boundary_term[jk][jt][0] << "   " << boundary_term[jk][jt][1] << endl;
        }
        outfile_check.close();

        filename = "remnant_LaplPi_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfile_check.open(filename.c_str());
        for (int jt = 0; jt < LaplPi_term[jk].size(); jt++) {
            outfile_check << LaplPi_term[jk][jt][0] << "   " << LaplPi_term[jk][jt][1] << endl;
        }
        outfile_check.close();

        filename = "remnant_v_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfile_check.open(filename.c_str());
        for (int jt = 0; jt < v_term[jk].size(); jt++) {
            outfile_check << v_term[jk][jt][0] << "   " << v_term[jk][jt][1] << endl;
        }
        outfile_check.close();

        filename = "remnant_Pi_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfile_check.open(filename.c_str());
        for (int jt = 0; jt < Pi_term[jk].size(); jt++) {
            outfile_check << Pi_term[jk][jt][0] << "   " << Pi_term[jk][jt][1] << endl;
        }
        outfile_check.close();


        cout << "Starting simulations (parallel)\n";

        // evaluation time: horizon crossing for k < kmax, percolation for k >= kmax
        double teval = (klist[jk] < kmax) ? tklist[jk] : trange[1];
        ofstream outfile_eval;
        outfile_eval.open(("deltaC_eval_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat").c_str());
        outfile_eval << setprecision(10);
        const double a_ev = interpolate(teval, at), H_ev = interpolate(teval, Ht);
        const double rho_ev = interpolate(teval, rhoVt) + interpolate(teval, rhoRt);
        const double P_ev = interpolate(teval, rhoRt) / 3.0 - interpolate(teval, rhoVt);
        outfile_eval << "# js   teval   deltaN(teval)   deltaC(teval)   psi(teval)   q(teval)   R(teval)" << endl;
        std::mutex eval_mtx;

        // run all realizations concurrently; workers evaluate at teval and write incrementally,
        // only the first nkeep trajectories are stored for the trajectory output files
        const int nkeep = (Nsim < 10) ? Nsim : 10;
        vector<vector<vector<double> > > Fp(nkeep), dCp(nkeep), dNp(nkeep), phip(nkeep), psip(nkeep), vp(nkeep), Bp(nkeep), Rp(nkeep), Pip(nkeep), LPip(nkeep);
        {
            std::atomic<int> next_js(0);
            vector<thread> pool;
            int nworkers = 10;
            { const char* e = getenv("SLURM_CPUS_PER_TASK"); if (e) { nworkers = atoi(e); } }
            for (int w = 0; w < nworkers; w++) {
                pool.emplace_back([&]() {
                    while (true) {
                        int js = next_js.fetch_add(1);
                        if (js >= Nsim) { break; }
                        rgen mt_js(20260722u + 7919u * (unsigned)js);
                        vector<vector<double> > Fl, dCl, dNl, phil, psil, vl, Bl, Rl, Pil, LPil;
                        rhoevolutionNG_new(Fl, dCl, dNl, phil, psil, vl, Bl, Rl, Pil, LPil, taut, at, Ht, rhoRt, rhoVt, FkW[jk], Nk[jk], avgvtab, avgPitab, pdk, klist[jk], J, jdmax, mt_js, gamma_w, boundary_term[jk], LaplPi_term[jk], v_term[jk], Pi_term[jk]);
                        double eN = interpolate(teval, dNl), eC = interpolate(teval, dCl), eP = interpolate(teval, psil), eQ = interpolate(teval, vl);
                        {
                            std::lock_guard<std::mutex> lk(eval_mtx);
                            outfile_eval << js << "   " << teval << "   " << eN << "   " << eC << "   " << eP << "   " << eQ << "   "
                                         << (eP - a_ev * H_ev * eQ / (rho_ev + P_ev)) << endl;
                        }
                        if (js < nkeep) {
                            Fp[js] = std::move(Fl); dCp[js] = std::move(dCl); dNp[js] = std::move(dNl); phip[js] = std::move(phil); psip[js] = std::move(psil);
                            vp[js] = std::move(vl); Bp[js] = std::move(Bl); Rp[js] = std::move(Rl); Pip[js] = std::move(Pil); LPip[js] = std::move(LPil);
                        }
                    }
                });
            }
            for (auto& th : pool) { th.join(); }
        }

        // sequential post-processing of the first stored realizations
        for (int js = 0; js < nkeep; js++) {
            if (js % 32 == 0) {
                cout << "\r" << js / (1.0 * Nsim) << "    " << flush;
            }

            F = std::move(Fp[js]); delta_C = std::move(dCp[js]); delta = std::move(dNp[js]); phi = std::move(phip[js]); psi = std::move(psip[js]); v = std::move(vp[js]); Boundary = std::move(Bp[js]); R = std::move(Rp[js]); Pi = std::move(Pip[js]); Lapl_Pi = std::move(LPip[js]);

            // F2.clear(); delta_C2.clear(); delta2.clear(); phi2.clear(); psi2.clear(); v2.clear(); Boundary2.clear(); R2.clear(); Lapl_phi2.clear(); Pi2.clear(), Lapl_Pi2.clear(), deltarhoR.clear(), deltarhoR3.clear();
            // evolution already computed in the parallel pool above
            // rhoevolutionNG_new_5(F, delta_C, delta, phi, psi, v, Boundary, R, Pi, Lapl_Pi, taut, at, Ht, rhoRt, rhoVt, FkW[jk], Nk[jk], avgvtab, avgPitab, pdk, klist[jk], J, jdmax, mt, gamma_w, boundary_term[jk], LaplPi_term[jk], sim_bubbles, Nbubblest, F2, delta_C2, delta2, phi2, psi2, v2, Boundary2, R2, Lapl_phi2, Pi2, Lapl_Pi2, deltarhoR, deltarhoR3);
            // rhoevolutionNG_new1(Gamma, F, delta_C, delta, phi, psi, v, Boundary, R, Pi, Lapl_Pi, taut, at, Ht, rhoRt, rhoVt, FkW[jk], Nk[jk], avgvtab, avgPitab, pdk, klist[jk], J, jdmax, mt, gamma_w, boundary_term[jk], LaplPi_term[jk], v_term[jk], Pi_term[jk], dNdttab);
            // rhoevolutionNG_new2(Gamma, F, delta_C, delta, phi, psi, v, Boundary, R, Pi, Lapl_Pi, taut, at, Ht, rhoRt, rhoVt, FkW[jk], Nk[jk], avgvtab, avgPitab, pdk, klist[jk], J, jdmax/20, mt, gamma_w, boundary_term[jk], LaplPi_term[jk], v_term[jk], Pi_term[jk], dNdttab, deltapd);
            // rhoevolutionNG_new4(Gamma, F, delta_C, delta, phi, psi, v, Boundary, R, Pi, Lapl_Pi, taut, at, Ht, rhoRt, rhoVt, FkW[jk], Nk[jk], avgvtab, avgPitab, pdk, klist[jk], J, jdmax/40, mt, gamma_w, boundary_term[jk], LaplPi_term[jk], v_term[jk], Pi_term[jk], dNdttab, deltapd);
            
            /*
            // output F and rho for k=0.9kmax from the first 50 simulations
            if (js < 50 && jk == 12) {
                for (int jt = 0; jt < at.size(); jt++) {
                    outfileF << F[jt][1] << "   ";
                    outfileD1 << delta[jt][1] << "   ";
                    outfileD2 << phi[jt][1] << "   ";
                    outfileD3 << phiB[jt][1] << "   ";
                    outfileD4 << dNdttab[jt][1] << "   ";
                }
                outfileF << endl;
                outfileD1 << endl;
                outfileD2 << endl;
                outfileD3 << endl;
                outfileD4 << endl;

                for (int jt = 0; jt < at.size(); jt++) {
                    outfileD4 << dNdttab[jt][2] << "   ";
                }
                outfileD4 << endl;

                //output pdk for k = 0.9kmax
                for (int i = 0; i < pdk.size(); i++) {
                    if (i % 320 == 1) {
                        filename = "pdkv2_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_t_" + to_string_prec(taut[i][0], 3) + ".dat";
                        outfilepdk.open(filename.c_str(), ios::app);
                        outfilepdk << pdk[i][0][0];
                        for (int jd = 1; jd < pdk[i].size(); jd++) {
                            outfilepdk << "   " << pdk[i][jd][0];
                        }
                        outfilepdk << endl;
                        outfilepdk << pdk[i][0][1];
                        for (int jd = 1; jd < pdk[i].size(); jd++) {
                            outfilepdk << "   " << pdk[i][jd][1];
                        }
                        outfilepdk << endl;
                        outfilepdk << pdk[i][0][2];
                        for (int jd = 1; jd < pdk[i].size(); jd++) {
                            outfilepdk << "   " << pdk[i][jd][2];
                        }
                        outfilepdk << endl;
                        outfilepdk << deltapd[i][0][1];
                        for (int jd = 1; jd < deltapd[i].size(); jd++) {
                            outfilepdk << "   " << deltapd[i][jd][1];
                        }
                        outfilepdk << endl;
                        outfilepdk << deltapd[i][0][2];
                        for (int jd = 1; jd < deltapd[i].size(); jd++) {
                            outfilepdk << "   " << deltapd[i][jd][2];
                        }
                        outfilepdk << endl;
                        outfilepdk.close();
                    }
                }

                filename_c = "results_combined_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_" + to_string(js) + ".dat";
                outfile_c.open(filename_c.c_str());
                for (int jt = 0; jt < at.size(); jt++) {
                    outfile_c << F[jt][0] << "   " << F[jt][1] << "   " << delta_C[jt][1] << "   " << delta[jt][1] << "   " << phi[jt][1] << "   " << v[jt][1] << "   " << Boundary[jt][1] << "   " << R[jt][1] << "   " << Lapl_phi[jt][1] << endl;
                }

                outfile_c.close();
            }
            */
            //cout << at.size() << "   " << Pi.size() << "   " << Lapl_Pi.size() << endl;

            /*
            // extra output for testing
            if ((interpolate(tklist[jk], delta_C) > 0.4 || interpolate(tklist[jk], delta_C) < -0.7) && jk == 12 && output_counter < 10 || js < 10) {
                filename_c = "OMG_results_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_" + to_string(js) + ".dat";
                outfile_c.open(filename_c.c_str());
                for (int jt = 0; jt < at.size(); jt++) {
                    outfile_c << F[jt][0] << "   " << F[jt][1] << "   " << delta_C[jt][1] << "   " << delta[jt][1] << "   " << phi[jt][1] << "   " << psi[jt][1] << "   " << v[jt][1] << "   " << Boundary[jt][1] << "   " << R[jt][1] << "   " << Lapl_phi[jt][1] << "   " << Pi[jt][1] << "   " << Lapl_Pi[jt][1] << "   " << F2[jt][1] << "   " << delta_C2[jt][1] << "   " << delta2[jt][1] << "   " << phi2[jt][1] << "   " << psi2[jt][1] << "   " << v2[jt][1] << "   " << Boundary2[jt][1] << "   " << R2[jt][1] << "   " << Lapl_phi2[jt][1] << "   " << Pi2[jt][1] << "   " << Lapl_Pi2[jt][1] << "   " << deltarhoR[jt][1] << "   " << deltarhoR3[jt][1] << endl;
                }

                outfile_c.close();

            }
            */

            // output for the most extreme cases only - k = 0.9kmax
            // if(interpolate(tklist[jk], psi) + interpolate(tklist[jk], phi) > 1.0 && output_counter < 10){
            // if ((interpolate(tklist[jk], delta_C) > 0.4 || interpolate(tklist[jk], delta_C) < -0.7) && jk == 12 && output_counter < 10 || abs(interpolate(tklist[jk], psi))>0.7) {
            if ((interpolate(tklist[jk], delta_C) > 0.4 || interpolate(tklist[jk], delta_C) < -0.69) && jk == 12 && output_counter < 10) {
                output_counter++;

                //cout << "a\n";

                //cout << dNdttab.size() << "   " << Pi.size() << "   " << Lapl_Pi.size() << endl;
                /*
                for (int jt = 0; jt < at.size(); jt++) {
                    //cout << "\r" << jt << flush;
                    outfileF << F[jt][1] << "   ";
                    outfileD1 << delta[jt][1] << "   ";
                    outfileD2 << phi[jt][1] << "   ";
                    outfileD3 << psi[jt][1] << "   ";
                    outfileD4 << dNdttab[jt][1] << "   ";
                    outfilePi << Pi[jt][1] << "   ";
                }
                outfileF << endl;
                outfileD1 << endl;
                outfileD2 << endl;
                outfileD3 << endl;
                outfileD4 << endl;
                outfilePi << endl;

                //cout << "a\n";

                for (int jt = 0; jt < at.size(); jt++) {
                    //cout << jt << "   " << dNdttab[jt][2] << endl;
                    outfileD4 << dNdttab[jt][2] << "   ";
                    outfilePi << Lapl_Pi[jt][1] << "   ";
                }
                outfileD4 << endl;
                outfilePi << endl;
                */
                //cout << "a\n";

                /*
                //output pdk for k = 0.9kmax
                for (int i = 0; i < pdk.size(); i++) {
                    if (i % 320 == 1) {
                        filename = "pdk_4_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_t_" + to_string_prec(taut[i][0], 3) + ".dat";
                        outfilepdk.open(filename.c_str(), ios::app);
                        outfilepdk << pdk[i][0][0];
                        for (int jd = 1; jd < pdk[i].size(); jd++) {
                            outfilepdk << "   " << pdk[i][jd][0];
                        }
                        outfilepdk << endl;
                        outfilepdk << pdk[i][0][1];
                        for (int jd = 1; jd < pdk[i].size(); jd++) {
                            outfilepdk << "   " << pdk[i][jd][1];
                        }
                        outfilepdk << endl;
                        outfilepdk << pdk[i][0][2];
                        for (int jd = 1; jd < pdk[i].size(); jd++) {
                            outfilepdk << "   " << pdk[i][jd][2];
                        }
                        outfilepdk << endl;
                        outfilepdk << deltapd[i][0][1];
                        for (int jd = 1; jd < deltapd[i].size(); jd++) {
                            outfilepdk << "   " << deltapd[i][jd][1];
                        }
                        outfilepdk << endl;
                        outfilepdk << deltapd[i][0][2];
                        for (int jd = 1; jd < deltapd[i].size(); jd++) {
                            outfilepdk << "   " << deltapd[i][jd][2];
                        }
                        outfilepdk << endl;
                        outfilepdk.close();
                    }
                }
                */

                filename_c = "results_combined_delta_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_" + to_string(js) + ".dat";
                outfile_c.open(filename_c.c_str());
                for (int jt = 0; jt < at.size(); jt++) {
                    if (jt > jtn_cut + 200 && (jt % 8) != 0) { continue; } // thin the output after the transition
                    outfile_c << F[jt][0] << "   " << F[jt][1] << "   " << delta_C[jt][1] << "   " << delta[jt][1] << "   " << phi[jt][1] << "   " << psi[jt][1] << "   " << v[jt][1] << "   " << Boundary[jt][1] << "   " << R[jt][1] << "   " << Pi[jt][1] << "   " << Lapl_Pi[jt][1] << endl;
                }

                outfile_c.close();

            }

            else if ((interpolate(tklist[jk], phi) > 1 || interpolate(tklist[jk], psi) > 1 || interpolate(tklist[jk], phi) + interpolate(tklist[jk], psi) > 1)  && jk == 12 && output_counter2 < 10) {
                output_counter2++;

                filename_c = "results_combined_phi_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_" + to_string(js) + ".dat";
                outfile_c.open(filename_c.c_str());
                for (int jt = 0; jt < at.size(); jt++) {
                    if (jt > jtn_cut + 200 && (jt % 8) != 0) { continue; } // thin the output after the transition
                    outfile_c << F[jt][0] << "   " << F[jt][1] << "   " << delta_C[jt][1] << "   " << delta[jt][1] << "   " << phi[jt][1] << "   " << psi[jt][1] << "   " << v[jt][1] << "   " << Boundary[jt][1] << "   " << R[jt][1] << "   " << Pi[jt][1] << "   " << Lapl_Pi[jt][1] << endl;
                }

                outfile_c.close();
            }

            if (jk == 12 && output_counter_rand < 10) {
                output_counter_rand++;

                filename_c = "results_combined_rand_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_" + to_string(js) + ".dat";
                outfile_c.open(filename_c.c_str());
                for (int jt = 0; jt < at.size(); jt++) {
                    if (jt > jtn_cut + 200 && (jt % 8) != 0) { continue; } // thin the output after the transition
                    outfile_c << F[jt][0] << "   " << F[jt][1] << "   " << delta_C[jt][1] << "   " << delta[jt][1] << "   " << phi[jt][1] << "   " << psi[jt][1] << "   " << v[jt][1] << "   " << Boundary[jt][1] << "   " << R[jt][1] << "   " << Pi[jt][1] << "   " << Lapl_Pi[jt][1] << endl;
                }

                outfile_c.close();
            }

            // compute the average evolution of the boundary term from Nsim simulations
            for (int i = 0; i < avg_Boundary.size(); i++) {
                avg_Boundary[i][1] += Boundary[i][1] / Nsim;
            }

            // compute the average evolution of the false vacuum fraction from Nsim simulations
            for (int i = 0; i < avg_F.size(); i++) {
                avg_F[i][1] += F[i][1] / Nsim;
            }

            for (int i = 0; i < avg_deltaC.size(); i++) {
                avg_deltaC[i][1] += delta_C[i][1] / Nsim;
            }

            for (int i = 0; i < avg_v.size(); i++) {
                avg_v[i][1] += v[i][1] / Nsim;
            }

            for (int i = 0; i < avg_phi.size(); i++) {
                avg_phi[i][1] += phi[i][1] / Nsim;
            }

            for (int i = 0; i < avg_psi.size(); i++) {
                avg_psi[i][1] += psi[i][1] / Nsim;
            }

            // compute the average evolution of the anisotropic stress from Nsim simulations
            for (int i = 0; i < avg_Pi.size(); i++) {
                avg_Pi[i][1] += Pi[i][1] / Nsim;
            }

            for (int i = 0; i < avg_laplPi.size(); i++) {
                avg_laplPi[i][1] += Lapl_Pi[i][1] / Nsim;
            }
            /*
            //bin the nucleation distance distribution
            for (int jb = 0; jb < sim_bubbles.size(); jb++) {
                jbin = (int) (sim_bubbles[jb][2] * Nbins / dmax);
                distbins[jbin][sim_bubbles[jb][0] + 1] += 1; // add bubble to the correct bin
            }
            */

            // bin the delta_N, delta_C, phi and R distributions
            x0 = interpolate(tklist[jk], delta);
            jbin = max(0, min(Nbins-1, (int) round(Nbins*(x0+1.0)/2.0)));
            deltaNbins[jbin][jk+1] += xbin;

            x0 = interpolate(tklist[jk], delta_C);
            jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
            deltaCbins[jbin][jk + 1] += xbin;
            
            x0 = interpolate(tklist[jk], phi);
            jbin = max(0, min(Nbins-1, (int) round(Nbins*(x0+1.0)/2.0)));
            phibins[jbin][jk+1] += xbin;

            x0 = interpolate(tklist[jk], psi);
            jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
            psibins[jbin][jk + 1] += xbin;
            
            x0 = interpolate(tklist[jk], R);
            jbin = max(0, min(Nbins-1, (int) round(Nbins*(x0+1.0)/2.0)));
            Rbins[jbin][jk+1] += xbin;

        }

        outfile_eval.close();

        // output nucleation distance distribution
        /*
        filename_bub = "bub_dist_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfile_bub.open(filename_bub.c_str());
        for (int jd = 0; jd < distbins.size(); jd += 1) {
            outfile_bub << distbins[jd][0];
            for (int jt = 1; jt < distbins[jd].size(); jt++) {
                outfile_bub << "   " << distbins[jd][jt];
            }
            outfile_bub << endl;
        }
        outfile_bub.close();
        */

        cout << "\r" << "1.0000    " << endl;
    }
    
    
    outfileF.close();
    outfileD1.close();
    outfileD2.close();
    outfileD3.close();
    outfileD4.close();
    outfilePi.close();

    // output t, F and FW for k=0.9*kmax
    filename = "FkW_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < at.size(); jt += 1) {
        outfileF << Ft[jt][0] << "   " << Ft[jt][1] << "   " << FkW[jk_sel][jt][1] << "   " << Nk[jk_sel][jt][1] << "   " << Nk[jk_sel][jt][2];
        outfileF << endl;
    }
    outfileF.close();

    /*
    // output avg_Boundary
    filename = "boundary_avg_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < at.size(); jt += 1) {
        outfileF << avg_Boundary[jt][0] << "   " << avg_Boundary[jt][1]  << endl;
    }
    outfileF.close();

    // output avg_F
    filename = "F_avg_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < at.size(); jt += 1) {
        outfileF << avg_F[jt][0] << "   " << avg_F[jt][1] << endl;
    }
    outfileF.close();

    filename = "deltaC_avg_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < at.size(); jt += 1) {
        outfileF << avg_deltaC[jt][0] << "   " << avg_deltaC[jt][1] << endl;
    }
    outfileF.close();

    // output avg_Nbub
    filename = "Nbub_avg_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < at.size(); jt += 1) {
        outfileF << avg_Nbub[jt][0] << "   " << avg_Nbub[jt][1] << "   " << Nk[12][jt][1] << endl;
    }
    outfileF.close();

    filename = "v_avg_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < at.size(); jt += 1) {
        outfileF << avg_v[jt][0] << "   " << avg_v[jt][1] << endl;
    }
    outfileF.close();

    filename = "phi_avg_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < at.size(); jt += 1) {
        outfileF << avg_phi[jt][0] << "   " << avg_phi[jt][1] << endl;
    }
    outfileF.close();

    filename = "psi_avg_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < at.size(); jt += 1) {
        outfileF << avg_psi[jt][0] << "   " << avg_psi[jt][1] << endl;
    }
    outfileF.close();

    // output avg_F
    filename = "Pi_avg_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < at.size(); jt += 1) {
        outfileF << avg_Pi[jt][0] << "   " << avg_Pi[jt][1] << endl;
    }
    outfileF.close();

    filename = "LaplPi_avg_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < at.size(); jt += 1) {
        outfileF << avg_laplPi[jt][0] << "   " << avg_laplPi[jt][1] << endl;
    }
    outfileF.close();
    */

    
    // output delta distribution
    filename = "deltaNbinsk_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + ".dat";
    outfileD1.open(filename.c_str());
    filename2 = "phibinsk_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + ".dat";
    outfileD2.open(filename2.c_str());
    filename3 = "deltaCbinsk_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + ".dat";
    outfileD3.open(filename3.c_str());
    filename4 = "Rbinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileD4.open(filename4.c_str());
    filename5 = "psibinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileD5.open(filename5.c_str());
    for (int j = 0; j < Nbins; j++) {
        outfileD1 << deltaNbins[j][0] << "    ";
        outfileD2 << phibins[j][0] << "    ";
        outfileD3 << deltaCbins[j][0] << "    ";
        outfileD4 << Rbins[j][0] << "    ";
        outfileD5 << psibins[j][0] << "    ";
        for (int jk = 0; jk < jkmax; jk++) {
            outfileD1 << deltaNbins[j][jk+1] << "    ";
            outfileD2 << phibins[j][jk+1] << "    ";
            outfileD3 << deltaCbins[j][jk+1] << "    ";
            outfileD4 << Rbins[j][jk+1] << "    ";
            outfileD5 << psibins[j][jk + 1] << "    ";
        }
        outfileD1 << endl;
        outfileD2 << endl;
        outfileD3 << endl;
        outfileD4 << endl;
        outfileD5 << endl;
    }
    outfileD1.close();
    outfileD2.close();
    outfileD3.close();
    outfileD4.close();
    outfileD5.close();

    time_req = clock() - time_req;
    cout << "total evaluation time: " << ((double) time_req/CLOCKS_PER_SEC/60.0) << " minutes." << endl;
    
    return 0;
}
