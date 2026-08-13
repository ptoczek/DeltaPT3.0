// second version of main.cpp, prepared specifically to be run on the cluster - generate realizations of simulations
// scenario B - energy stored in the bubble walls thermalizes instantly after the collision

#include "functions.h"

int main (int argc, char *argv[]) {
    
    // parameters of the nucleation rate:
    const double beta = atof(argv[1]);
    const double gammapbeta = atof(argv[2]);

    // size of the patch to be evaluated; k_index takes values from 0 to jkmax-1
    const int k_index = atoi(argv[3]);
    
    const int Nsim = 1e6; // number of realizations
    const int J = 100; // average F for j>J

    clock_t time_req = clock();
    cout << setprecision(4) << fixed;
    
    rgen mt(time(NULL)*(1+beta)); // random number generator
      
    // bubble nucleation rate, units are chosen such that H0 = 1;
    function<double(double)> Gamma = [beta, gammapbeta](double t) {
        return exp(beta*t - pow(gammapbeta*beta*t,2.0)/2.0);
    };
    
    int jdmax = 20000; // precision in binning of nucleation distance generating function
    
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
    ofstream outfileF, outfileD1, outfileD2, outfileD3, outfileD4, outfileD5;

    if (k_index == 12) {
        // print evolution of the average patch
        filename = "bkg_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfileF.open(filename.c_str());

        for (int i = 0; i < at.size(); i++) {
            outfileF << at[i][0] << "   " << at[i][1] << "   " << Ht[i][1] << "   " << taut[i][1] << "   " << rhoVt[i][1] << "   " << rhoRt[i][1] << endl;
        }
        outfileF.close();

        // print kmax and its associated quantities
        filename = "tkR_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfileF.open(filename.c_str());

        outfileF << tkmax << "   " << kmax << "   " << interpolate(tkmax, Ht) << "   " << Rstar(Gamma, Ft, at, tkmax) << endl;
        outfileF.close();
    }
        
    // list of k/kmax values
    vector<double> klist {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 1.0};
      
    // compute the times when the scales k re-enter horizon
    int jkmax = klist.size();
    vector<double> tklist(jkmax);
    for (int jk = 0; jk < jkmax; jk++) {
        klist[jk] = kmax*klist[jk];
        tklist[jk] = findtk(klist[jk], tkmax, at, Ht);
    }

    if (k_index == 12) {
        filename = "klist_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfileF.open(filename.c_str());
        for (int jk = 0; jk < jkmax; jk++) {
            outfileF << klist[jk] << "   " << tklist[jk] << "   " << interpolate(tklist[jk], Ht) << endl;
        }
        outfileF.close();
    }

    // new variables pointing to the scale of interest & the time it re-enters horizon
    double k = klist[k_index];
    double tk = tklist[k_index];

    vector<vector<double> >  FkW; // evolution of false vacuum fraction from j>J bubbles
    vector<vector<double> > Nk; // average # of nucleated bubbles in the patch of size 1/k
    vector<vector<vector<double> > > gamma_w; // Lorentz factor of uncollided bubble walls
    vector<vector<double> > Laplq_term; // evaluate the energy flux from j>j_c bubbles from their time and distance distributions
    vector<vector<double> > LaplPi_term; // evaluate the Laplacian of the anisotropic stress from j>j_c bubbles from their time and distance distributions
    vector<vector<double> > v_term; // evaluate the velocity scalar potential from j>j_c bubbles from their time and distance distributions
    vector<vector<double> > Pi_term; // evaluate the anisotropic stress scalar potential from j>j_c bubbles from their time and distance distributions


    // evolution of wall gamma factor for uncollided bubble gamma_w[jt][jt_n][t,t_n,tau,tau_n,gamma*sigma]
    gamma_w = gamma_w_fun(taut, at, Ht, rhoVt[0][1]); // gamma_w[jt_n][jt][t,t_n,tau,tau_n,gamma*sigma] 

    // compute the constant term in the perturbed velocity & an. stress potential
    vector<vector<double> > avgvtab, avgPitab;

    avgv_B(Gamma, Ft, taut, at, Ht, rhoRt, gamma_w, avgvtab);
    avgPi_B(Gamma, Ft, taut, at, Ht, rhoRt, gamma_w, avgPitab);

    // initialize binning of distributions
    int Nbins = 10000, jbin;
    double xbin = 1.0 / (1.0 * Nsim * 2.0 / (1.0 * Nbins)); // to properly normalize the distributions
    vector<vector<double> > deltaNbins(Nbins, vector<double>(2));
    for (int j = 0; j < Nbins; j++) {
        deltaNbins[j][0] = 2.0 * j / (1.0 * Nbins - 1.0) - 1.0;
        deltaNbins[j][1] = 0.0;
    }
    vector<vector<double> > phibins = deltaNbins;
    vector<vector<double> > psibins = deltaNbins;
    vector<vector<double> > deltaCbins = deltaNbins;
    vector<vector<double> > Rbins = deltaNbins;

        
    vector<vector<vector<double> > > pdk; // bubble nucleation distance CDF - this object is the most expensive in terms of RAM memory, so we want to keep it only for the value of k we're currently working on

    // generate Nsim realizations
    double x0;
    // different normalization of q and Pi wrt the paper, q = v(\bar \rho + \bar p) / \mathcal H, Pi_code = (\bar \rho + \bar p)/(a^2 H^2) Pi_paper
    vector<vector<double> > F, delta, phi, psi, q, Laplq, q_free, R, Pi, Lapl_Pi; // every variable in Newtonian gauge, unless specified
    vector<vector<double> > delta_C; // density contrast in the comoving gauge

    // evolution of expected number of bubbles, Nk[jt][t,N,dN/dt]
    Nk = Nbark(Gamma, k, Ft, taut, at);
    if (interpolate(tk, Nk) < J) {
        cout << "WARNING: Nbark at horizon reentry is smaller than J\n";
    }

    // distributions of nucleation distances, pdk[jt][jd][d,CDF]
    pdk = ddist(Gamma, k, jdmax, Ft, taut, at, ttau);
    
    // evolution from j>J bubbles FkW[jt][t,F]
    FkW = Fk(Gamma, k, J + 1, Nk, at, Ht, taut);

    // Laplq_term[jk][jt][t, Lapl q(t,k)]
    Laplq_term = Laplq_term_fun_B(Gamma, k, J + 1, Nk, at, Ht, taut, Ft, gamma_w);

    // LaplPi_term[jt][t, Lapl Pi(t,k)]
    LaplPi_term = LaplPi_term_fun_B(Gamma, k, J + 1, Nk, at, Ht, taut, Ft, gamma_w);

    // v_term[jk][jt][t, v(t,k)]
    v_term = v_term_fun_B(Gamma, k, J + 1, Nk, at, Ht, taut, Ft, gamma_w);

    // Pi_term[jk][jt][t, Pi(t,k)]
    Pi_term = Pi_term_fun_B(Gamma, k, J + 1, Nk, at, Ht, taut, Ft, gamma_w);

    // now simulations go
    for (int js = 0; js < Nsim; js++) {
        if (js % 32 == 0) {
            //cout << "\r" << js / (1.0 * Nsim) << "    " << flush;
        }
        F.clear(); delta_C.clear(); delta.clear(); phi.clear(); psi.clear(); q_free.clear(); q.clear(); Laplq.clear(); R.clear(); Pi.clear(), Lapl_Pi.clear();
        rhoevolutionNG_B(F, delta_C, delta, phi, psi, q_free, q, Laplq, R, Pi, Lapl_Pi, taut, at, Ht, rhoRt, rhoVt, FkW, Nk, avgvtab, avgPitab, pdk, k, J, jdmax, mt, gamma_w, Laplq_term, LaplPi_term, v_term, Pi_term);


        if (k / kmax >= 0.5) { // if the scale re-enters horizon before the simulation ends, we can directly read the values of perturbations 
            // bin the delta_N, delta_C, phi, psi and R distributions
            x0 = interpolate(tk, delta);
            jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
            deltaNbins[jbin][1] += xbin;

            x0 = interpolate(tk, delta_C);
            jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
            deltaCbins[jbin][1] += xbin;

            x0 = interpolate(tk, phi);
            jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
            phibins[jbin][1] += xbin;

            x0 = interpolate(tk, psi);
            jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
            psibins[jbin][1] += xbin;

            x0 = interpolate(tk, R);
            jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
            Rbins[jbin][1] += xbin;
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
            deltaNbins[jbin][1] += xbin;

            x0 = deltaC_hor;
            jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
            deltaCbins[jbin][1] += xbin;

            x0 = phi_hor;
            jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
            phibins[jbin][1] += xbin;

            x0 = psi_hor;
            jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
            psibins[jbin][1] += xbin;

            x0 = R_hor;
            jbin = max(0, min(Nbins - 1, (int)round(Nbins * (x0 + 1.0) / 2.0)));
            Rbins[jbin][1] += xbin;
        }
    }

    //cout << "\r" << "1.0000    " << endl;
    
    // output t, F and FW for k=0.9*kmax
    if (k_index == 12) {
        filename = "FkW_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfileF.open(filename.c_str());
        for (int jt = 0; jt < at.size(); jt += 1) {
            outfileF << Ft[jt][0] << "   " << Ft[jt][1] << "   " << FkW[jt][1] << "   " << Nk[jt][1] << "   " << Nk[jt][2];
            outfileF << endl;
        }
        outfileF.close();
    }
    
    // output delta distribution
    filename = "deltaNbinsk_B_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + "_k_index_" + to_string(k_index) + ".dat";
    outfileD1.open(filename.c_str());
    filename2 = "phibinsk_B_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + "_k_index_" + to_string(k_index) + ".dat";
    outfileD2.open(filename2.c_str());
    filename3 = "deltaCbinsk_B_beta_" + to_string_prec(beta,3) + "_gammaperbeta_" + to_string_prec(gammapbeta,3) + "_k_index_" + to_string(k_index) + ".dat";
    outfileD3.open(filename3.c_str());
    filename4 = "Rbinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(k_index) + ".dat";
    outfileD4.open(filename4.c_str());
    filename5 = "psibinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(k_index) + ".dat";
    outfileD5.open(filename5.c_str());
    for (int j = 0; j < Nbins; j++) {
        outfileD1 << deltaNbins[j][0] << "    " << deltaNbins[j][1] << endl;
        outfileD2 << phibins[j][0] << "    " << phibins[j][1] << endl;
        outfileD3 << deltaCbins[j][0] << "    " << deltaCbins[j][1] << endl;
        outfileD4 << Rbins[j][0] << "    " << Rbins[j][1] << endl;
        outfileD5 << psibins[j][0] << "    " << psibins[j][1] << endl;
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
