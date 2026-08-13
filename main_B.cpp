// original version of main.cpp, designed with purpose of small scans and plotting intermediate results
// scenario B - energy stored in the bubble walls thermalizes instantly after the collision

#include "functions.h"

int main (int argc, char *argv[]) {
    
    // parameters of the nucleation rate:
    const double beta = atof(argv[1]);
    const double gammapbeta = atof(argv[2]);
    
    const int Nsim = 100000; // number of realizations
    const int J = 100; // bubble cutoff, j>J bubbles follow the average nucleation and their contribution to the generation of perturbation is computed using average distributions

    clock_t time_req = clock();
    cout << setprecision(4) << fixed;
    
    rgen mt(time(NULL)*(1+beta)); // random number generator
      
    // bubble nucleation rate, units are chosen such that H0 = 1;
    function<double(double)> Gamma = [beta, gammapbeta](double t) {
        return exp(beta*t - pow(gammapbeta*beta*t,2.0)/2.0);
    };
    
    int jdmax = 20000; // precision in the binning of nucleation distance generating function 
    
    // find the time range so that barN(tmin,kmax)=10^-7 and barF(tmax)=10^-5
    //vector<double> trange = findtrange(Gamma, 0.0000001, 0.00001);
    // find the time range so that barN(tmin,kmax)=10^-7 and a(tmax)H(kmax) = 0.5 kmax
    vector<double> trange = findtrange2(Gamma, 0.0000001, 0.5);
    int jtmax = 6400; // number of timesteps
    double tmin = trange[0]; double tmax = trange[1];
    double dt = (tmax - tmin) / (1.0 * jtmax);
   
    // average evolution
    vector<vector<double> > Ft, taut, at, Ht, rhoRt, rhoVt, ttau;
    vector<double> tmp(2);
    tmp = averageevolution(Gamma, tmin, jtmax, dt, Ft, taut, ttau, at, Ht, rhoRt, rhoVt);
        
    double kmax = tmp[0]; // maximum value of k that reaches the Hubble horizon
    double tkmax = tmp[1]; // time at which kmax reaches the horizon
    
    string filename, filename2, filename3, filename4, filename5;
    ofstream outfileF, outfileD1, outfileD2, outfileD3, outfileD4, outfileD5, outfilepdk;

    // print evolution of the average patch
    filename = "bkg_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());

    for (int i = 0; i < at.size(); i++) {
        outfileF << at[i][0] << "   " << at[i][1] << "   " << Ht[i][1] << "   " << taut[i][1] << "   " << rhoVt[i][1] << "   " << rhoRt[i][1] << endl;
    }
    outfileF.close();
    
    // print kmax and its associated quantities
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
    vector<vector<vector<double> > > FkW(klist.size()); // evolution of false vacuum fraction from j>J bubbles
    vector<vector<vector<double> > > Nk(klist.size()); // average # of nucleated bubbles in the patch of size 1/k
    vector<vector<vector<double> > > gamma_w; // Lorentz factor of uncollided bubble walls
    vector<vector<vector<double> > > Laplq_term(klist.size()); // evaluate the energy flux from j>j_c bubbles from their time and distance distributions
    vector<vector<vector<double> > > LaplPi_term(klist.size()); // evaluate the Laplacian of the anisotropic stress from j>j_c bubbles from their time and distance distributions
    vector<vector<vector<double> > > v_term(klist.size()); // evaluate the velocity scalar potential from j>j_c bubbles from their time and distance distributions
    vector<vector<vector<double> > > Pi_term(klist.size()); // evaluate the anisotropic stress scalar potential from j>j_c bubbles from their time and distance distributions

    // evolution of wall gamma factor for uncollided bubble gamma_w[jt][jt_n][t,t_n,tau,tau_n,gamma*sigma]
    cout << "Starting computation of gamma\n";
    gamma_w = gamma_w_fun(taut, at, Ht, rhoVt[0][1]); // gamma_w[jt_n][jt][t,t_n,tau,tau_n,gamma*sigma] 

    // compute the constant term in the perturbed velocity potential and the anisotropic stress potential
    vector<vector<double> > avgvtab, avgPitab;

    avgv_B(Gamma, Ft, taut, at, Ht, rhoRt, gamma_w, avgvtab);
    avgPi_B(Gamma, Ft, taut, at, Ht, rhoRt, gamma_w, avgPitab);


    // initialize binning of distributions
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



    ofstream outfile_c; // combined results from first 10 sims - print out everything we can
    string filename_c;
    
    vector<vector<vector<double> > > pdk; // bubble nucleation distance CDF - this object is the most expensive in terms of RAM memory, so we want to keep it only for the value of k we're currently working on

    // generate Nsim realizations
    double x0;
    int output_counter = 0, output_counter_rand = 0; // to avoid generating too many output files
    vector<vector<double> > F; // evolution of false vacuum fraction
    vector<vector<double> > delta, delta_C, phi, psi, R; // evolution of key perturbations
    vector<vector<double> > q, Laplq; // velocity potential and its Laplacian - different normalization wrt the paper, q = v(\bar \rho + \bar p) / \mathcal H
    vector<vector<double> > q_free; // momentum carried by uncollided bubble walls in scenario B
    vector<vector<double> > Pi, Lapl_Pi; // anisotropic stress and its Laplacian - different normalization wrt the paper, Pi_code = (\bar \rho + \bar p)/(a^2 H^2) Pi_paper


    // big loop over different volumes of evolving patch
    
    // choose whether you compute evolution for all k values or just k = 0.9 kmax (jk = 12)
    //for (int jk = 0; jk < jkmax; jk++) {
    for(int jk = 12; jk < 13; jk++){
        k = klist[jk];
        cout << "jk = " << jk << ",k = " << k << endl;

        cout << "Compute Nk\n";
        // evolution of expected number of bubbles, Nk[jk][jt][t,N,dN/dt]
        Nk[jk] = Nbark(Gamma, k, Ft, taut, at);
        if (interpolate(tklist[jk], Nk[jk]) < J) {
            cout << "WARNING: Nbark at horizon reentry is smaller than J\n";
        }

        cout << "Compute pdk\n";
        // distributions of nucleation distances, pdk[jt][jd][d,CDF]
        pdk = ddist(Gamma, k, jdmax, Ft, taut, at, ttau);


        cout << "Compute FkW2\n";
        // evolution from j>J bubbles FkW[jk][jt][t,F]
        FkW[jk] = Fk(Gamma, k, J + 1, Nk[jk], at, Ht, taut);

        cout << "boundary_term\n";
        // Laplq_term[jk][jt][t, Lapl q(t,k)]
        Laplq_term[jk] = Laplq_term_fun_B(Gamma, k, J + 1, Nk[jk], at, Ht, taut, Ft, gamma_w);

        cout << "anisotropic_stress\n";
        // LaplPi_term[jk][jt][t, Lapl Pi(t,k)]
        LaplPi_term[jk] = LaplPi_term_fun_B(Gamma, k, J + 1, Nk[jk], at, Ht, taut, Ft, gamma_w);

        cout << "velocity potential\n";
        // v_term[jk][jt][t, v(t,k)]
        v_term[jk] = v_term_fun_B(Gamma, k, J + 1, Nk[jk], at, Ht, taut, Ft, gamma_w);

        // Pi_term[jk][jt][t, Pi(t,k)]
        Pi_term[jk] = Pi_term_fun_B(Gamma, k, J + 1, Nk[jk], at, Ht, taut, Ft, gamma_w);




        cout << "Starting simulations\n";

        // now simulations go
        for (int js = 0; js < Nsim; js++) {
            if (js % 32 == 0) {
                cout << "\r" << js / (1.0 * Nsim) << "    " << flush;
            }

            F.clear(); delta_C.clear(); delta.clear(); phi.clear(); psi.clear(); q_free.clear(); q.clear(); Laplq.clear(); R.clear(); Pi.clear(), Lapl_Pi.clear();
            rhoevolutionNG_B(F, delta_C, delta, phi, psi, q_free, q, Laplq, R, Pi, Lapl_Pi, taut, at, Ht, rhoRt, rhoVt, FkW[jk], Nk[jk], avgvtab, avgPitab, pdk, klist[jk], J, jdmax, mt, gamma_w, Laplq_term[jk], LaplPi_term[jk], v_term[jk], Pi_term[jk]);
            
            // output for the most extreme cases only - k = 0.9kmax
            if ((interpolate(tklist[jk], delta_C) > 0.3 || interpolate(tklist[jk], delta_C) < -0.55) && jk == 12 && output_counter < 10) {
                output_counter++;


                filename_c = "results_combined_delta_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_" + to_string(js) + ".dat";
                outfile_c.open(filename_c.c_str());
                for (int jt = 0; jt < at.size(); jt++) {
                    outfile_c << F[jt][0] << "   " << F[jt][1] << "   " << delta_C[jt][1] << "   " << delta[jt][1] << "   " << phi[jt][1] << "   " << psi[jt][1] << "   " << q_free[jt][1] << "   " << q[jt][1] << "   " << Laplq[jt][1] << "   " << R[jt][1] << "   " << Pi[jt][1] << "   " << Lapl_Pi[jt][1] << endl;
                }

                outfile_c.close();

            }
            if (jk == 12 && output_counter_rand < 10) {
                output_counter_rand++;

                filename_c = "results_combined_rand_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_" + to_string(js) + ".dat";
                outfile_c.open(filename_c.c_str());
                for (int jt = 0; jt < at.size(); jt++) {
                    outfile_c << F[jt][0] << "   " << F[jt][1] << "   " << delta_C[jt][1] << "   " << delta[jt][1] << "   " << phi[jt][1] << "   " << psi[jt][1] << "   " << q_free[jt][1] << "   " << q[jt][1] << "   " << Laplq[jt][1] << "   " << R[jt][1] << "   " << Pi[jt][1] << "   " << Lapl_Pi[jt][1] << endl;
                }

                outfile_c.close();
            }

            if (k / kmax >= 0.5) { // if the scale re-enters horizon before the simulation ends, we can directly read the values of perturbations 
                // bin the delta_N, delta_C, phi, psi and R distributions
                x0 = interpolate(tklist[jk], delta);
                jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
                deltaNbins[jbin][jk + 1] += xbin;

                x0 = interpolate(tklist[jk], delta_C);
                jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
                deltaCbins[jbin][jk + 1] += xbin;

                x0 = interpolate(tklist[jk], phi);
                jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
                phibins[jbin][jk + 1] += xbin;

                x0 = interpolate(tklist[jk], psi);
                jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
                psibins[jbin][jk + 1] += xbin;

                x0 = interpolate(tklist[jk], R);
                jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
                Rbins[jbin][jk + 1] += xbin;
            }

            else {
                double t = at[jtmax - 1][0];
                double a_hor = at[jtmax - 1][1];
                double H_hor = Ht[jtmax - 1][1];
                double rhoR_hor;
                double deltaN_hor = delta[jtmax - 1][1];
                double deltaC_hor = delta_C[jtmax - 1][1];
                double phi_hor = phi[jtmax - 1][1];
                double psi_hor = psi[jtmax - 1][1];
                double R_hor = R[jtmax - 1][1];
                double q_hor = q[jtmax - 1][1];
                // evolve perturbations until the scale re-enters horizon with the assumption that the sources have already decayed
                while (a_hor * H_hor > k) {
                    // radiation domination
                    H_hor -= 2.0 * H_hor * H_hor * dt;
                    a_hor += H_hor * a_hor * dt;
                    t += dt;
                    rhoR_hor = 3. * H_hor * H_hor / 8. / PI;

                    deltaC_hor += (H_hor * deltaC_hor + k * k * q_hor / a_hor / rhoR_hor) * dt;
                    deltaN_hor += dt * k * k * q_hor / a_hor / rhoR_hor;
                    phi_hor -= (H_hor * phi_hor + 4. * PI * a_hor * q_hor) * dt;
                    psi_hor -= (H_hor * phi_hor + 4. * PI * a_hor * q_hor) * dt;

                    q_hor -= dt * (4. * H_hor * q_hor + (4. * rhoR_hor / 3.) * (phi_hor + deltaN_hor / 3.0) / a_hor);
                    R_hor = psi_hor - a_hor * H_hor * q_hor / (4. * rhoR_hor / 3.);
                }

                // bin the delta_N, delta_C, phi, psi and R distributions
                x0 = deltaN_hor;
                jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
                deltaNbins[jbin][jk + 1] += xbin;

                x0 = deltaC_hor;
                jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
                deltaCbins[jbin][jk + 1] += xbin;

                x0 = phi_hor;
                jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
                phibins[jbin][jk + 1] += xbin;

                x0 = psi_hor;
                jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
                psibins[jbin][jk + 1] += xbin;

                x0 = R_hor;
                jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
                Rbins[jbin][jk + 1] += xbin;
            }

        }

        cout << "\r" << "1.0000    " << endl;
    }
    

    // output t, F and FW for k=0.9*kmax
    filename = "FkW_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileF.open(filename.c_str());
    for (int jt = 0; jt < at.size(); jt += 1) {
        outfileF << Ft[jt][0] << "   " << Ft[jt][1] << "   " << FkW[12][jt][1] << "   " << Nk[12][jt][1] << "   " << Nk[12][jt][2];
        outfileF << endl;
    }
    outfileF.close();

    // output delta distribution
    filename = "deltaNbinsk_B_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + ".dat";
    outfileD1.open(filename.c_str());
    filename2 = "phibinsk_B_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + ".dat";
    outfileD2.open(filename2.c_str());
    filename3 = "deltaCbinsk_B_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + ".dat";
    outfileD3.open(filename3.c_str());
    filename4 = "Rbinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileD4.open(filename4.c_str());
    filename5 = "psibinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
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
