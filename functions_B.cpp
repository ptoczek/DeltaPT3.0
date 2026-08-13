#include "functions.h"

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
        
        // update the false vacuum fraction
        Nt = 0.0;
        F0 = F;
        for (int j = 0; j < taut.size(); j++) {
            Nt += 4.0*PI/3.0*dt*Gamma(taut[j][0])*pow(at[j][1]*radius(tau,taut[j][1]), 3.0);
        }
        F = exp(-Nt);
        
        // update the radiation energy density
        rhoR += -rhoV0*(F-F0) - 4.0*H*rhoR*dt;
        
        t += dt;
    }
    
    tmp[0] = kmax;
    tmp[1] = tkmax;
    
    return tmp;
}

// computation in the Newtonian gauge - scenario B, with the correction to the bubble radius only
void rhoevolutionNG_B(vector<vector<double> >& F, vector<vector<double> >& deltaC, vector<vector<double> >& deltaN, vector<vector<double> >& phiN, vector<vector<double> >& psiN, vector<vector<double> >& v_free, vector<vector<double> >& vN, vector<vector<double> >& Laplq_tab, vector<vector<double> >& R, vector<vector<double> >& Pi, vector<vector<double> >& Lapl_Pi, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& rhoVt, vector<vector<double> >& FW, vector<vector<double> >& N, vector<vector<double> >& vbkgt, vector<vector<double> >& Pibkgt, vector<vector<vector<double> > >& pd, double k, int J, int jdmax, rgen& mt, vector<vector<vector<double> > >& gamma_w_vec, vector<vector<double> >& LaplqJ, vector<vector<double> >& LaplPiJ, vector<vector<double> >& vJ, vector<vector<double> >& PiJ) {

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
    v_free.push_back(tmp);
    vN.push_back(tmp);
    R.push_back(tmp);
    Laplq_tab.push_back(tmp);

    Pi.push_back(tmp);
    Lapl_Pi.push_back(tmp);


    deltaC.push_back(tmp);


    double deltarhoV = 0.0, deltarhoR = 0.0, deltarho = 0.0, deltaP = 0.0, Phi = 0.0, Psi = 0.0;
    double Pi_s = 0.0, Pi_temp, LaplPi = 0.0, LaplPi_temp; // Pi & LaplPi have different normalization wrt the paper, Pi_code = (rho + p)/(a^2 H^2) Pi_paper
    double v_bub, v_temp;
    double deltarho_C = 0.; // delta in comoving gauge, computed with new method
    double q = 0.; // v(\bar \rho + \bar p) / \mathcal H
    double q_pl = 0.; // momentum carried by thermalized plasma
    double Laplq, Laplq_temp; // \nabla^2 v(\bar \rho + \bar p) / \mathcal H
    double tau, H, a, FS, rhoV, rhoVb, rhoRb, rho, P, deltarhoV0, dPsi, Fnotj0;
    double dR, R_n, dA;
    int Nbubbles; // in case we nucleate >1 bubble at a single timestep
    vector<double> tauj, dj, rj;
    vector<int> jtn; // iterators for nucleation times
    vector<double> siggam(J, 0.); // collision-history-averaged wall energy per unit area
    vector<vector<vector<double> > > dFnotj(J); // change of volume fraction of all the bubbles other than jth, \dot F_k^{\neq j}(t) * dt - dFnotj[jb][F^{\neq j}, dF^{\neq j}]

    // optimization things
    vector<double> Vfrac_cache(J, 0.); // keep Vfrac for bubbles
    double R2, R4, k3, invk2, d2;
    k3 = k * k * k;
    invk2 = 1. / k / k;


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

        Laplq = LaplqJ[jt][1]; // add the contribution from j>j_c bubbles

        Pi_s = -Pibkgt[jt][1]; // add the constant term in the anisotropic stress scalar potential
        Pi_s += PiJ[jt][1]; // add the contribution from j>j_c bubbles <- switched off, bc sth is wrong
        LaplPi = LaplPiJ[jt][1]; // add the contribution from j>j_c bubbles

        // (rho + P)v
        v_bub = -vbkgt[jt][1]; // add the constant term in the scalar velocity potential
        v_bub += vJ[jt][1]; // add the contribution from j>j_c bubbles <- switched off, bc sth is wrong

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
                if (abs(1. - Vfrac_cache[j]) > 1e-12) { // make sure not to divide by 0
                    tmpFnotj[0] = FS * FW[jt][1] / (1. - Vfrac_cache[j]);
                }
                else {
                    tmpFnotj[0] = 1.;
                    for (int i = 0; i < jb; i++) { // compute F^{\neq j} sourced by bubbles in the simulation
                        if (i != j) {
                            tmpFnotj[0] *= 1. - Vfrac_cache[j];
                        }
                    }
                    tmpFnotj[0] *= FW[jt][1]; // include the influence of the late bubbles
                }
                tmpFnotj[1] = tmpFnotj[0] - Fnotj0; //dF
                dFnotj[j].emplace_back(tmpFnotj);
            }
        }


        // compute the average sigma*gamma[j]_free 
        for (int j = 0; j < jb; j++) {
            siggam[j] = dFnotj[j][jt][0] * gamma_w_vec[jtn[j]][jt - jtn[j]][4];               
        }

        // compute the boundary term - we can do it now cause bubble nucleating at jt wouldn't influence it anyway
        for (int j = 0; j < jb; j++) {
            dA = dArea(rj[j], dj[j], k);
            //cout << "dA = " <<  dA << endl;
            if (dA != 0.) {
                Laplq_temp = -dA * siggam[j] / a;
            }
            else {
                Laplq_temp = 0;
            }
            Laplq += Laplq_temp;
        }

        //cout << "boundary end\n";

        //outfile << t << "   " << boundary;

        //cout << "Anisotropic stress start\n";

        // compute Pi and Lapl_Pi
        for (int j = 0; j < jb; j++) {
            R_n = rj[j] + max(0., dj[j] - 1. / k); // actual radius of the bubble
            R2 = R_n * R_n;
            R4 = R2 * R2;
            d2 = dj[j] * dj[j];
            if (dj[j] <= 1.0 / k - R_n) { // bubble fully inside the patch
                Pi_temp = siggam[j] * R4 * k3 / a / 5.;
                LaplPi_temp = 0.;
            }
            else if (dj[j] < R_n - 1.0 / k) { // bubble fully enclosing the patch                
                Pi_temp = siggam[j] * (5. * R2 - 3. * invk2 - 5 * d2) / (10. * R_n * a);
                LaplPi_temp = -3.0 * siggam[j] / a / R_n;
            }
            else if (dj[j] >= abs(1.0 / k - R_n) && dj[j] <= R_n + 1.0 / k) { // bubble crossing the surface of the patch
                Pi_temp = siggam[j] * (dj[j] * d2 + 5. * pow(1. / k - R_n, 3.0) + 3. * d2 * (1. / k + R_n) - dj[j] * (9. * invk2 - 12. * R_n / k - R2)) * pow(1. / k + R_n - dj[j], 3.0) * k3 / (160. * a * dj[j] * R_n);
                LaplPi_temp = siggam[j] * 3. * k3 * (4. * pow(1. / k - dj[j], 2.0) * invk2 - pow(invk2 + R2 - d2, 2.0)) / (16. * a * R_n * dj[j]);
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
            v_temp = -Vfrac_cache[j] * siggam[j] / a;
            v_bub += v_temp;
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
                    }
                    //outfileBub << jt << "   " << dj[jb] << endl;

                    jb++;
                }
            }
        }

        // compute the false vacuum fraction
        FS = 1.0;
        for (int j = 0; j < jb; j++) {
            rj[j] += sqrt(abs(1.0 + 2. * Psi + 2. * Phi)) * dt / a; // this is the part which simply breaks down when Phi or Psi gets too large. There is nothing we can do about that, it just can happen, although it shouldn't modify the tails of delta_C distribution
            // rj[j] += (1.0 + Phi + Psi) * dt / a;
            Vfrac_cache[j] = Vfrac(rj[j], dj[j], k);
            FS *= 1.0 - Vfrac_cache[j];
        }
        rhoV = rhoV0 * FS * FW[jt][1];

        deltarhoV0 = deltarhoV; // in previous timestep
        deltarhoV = rhoV - rhoVb;

        // full system in NG - scenario B
        dPsi = dt * (-H * Phi - 4 * PI * a * q);

        deltarhoR += -(deltarhoV - deltarhoV0) + 3.0 * (rho + P) * dPsi + (-Laplq / a - 3 * H * (deltarho + deltaP) + k * k * q_pl / a) * dt;
        Psi += dPsi;

        q -= dt * (4. * H * q + ((rho + P) * Phi + deltaP + 2. / 3. * LaplPi) / a);

        Phi = Psi - 8 * PI * a * a * Pi_s;

        q_pl = q - v_bub;

        // delta_C in a smart way incorporating the anisotropic stress
        deltarho_C += (-Laplq / a + k * k * q_pl / a + 2. * H * LaplPi - 3. * H * deltarho_C) * dt;

        if (abs(Phi + Psi) >= 1) {
            //cout << "t = " << t << ", Phi = " << Phi << ", Psi = " << Psi << ", DeltaC = " << deltarho_C << endl;
        }

        deltarho = deltarhoR + deltarhoV;
        deltaP = deltarhoR / 3.0 - deltarhoV;

        if (abs(deltarho_C - (deltarho - 3. * a * H * q)) > 0.001)
            cout << "deltaC " << deltarho_C << "   " << deltarho - 3. * a * H * q << endl;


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

        tmp[1] = v_bub;
        v_free.push_back(tmp);

        tmp[1] = q;
        vN.push_back(tmp);

        tmp[1] = Psi - a * H * q / (rho + P);
        R.push_back(tmp);

        tmp[1] = Laplq;
        Laplq_tab.push_back(tmp);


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

// time of horizon reentry of scale k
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
    vector<double> tmp(3);
    vector<vector<double> > Nt;
    for (int jt = 0; jt < at.size(); jt++) {
        t = at[jt][0];
        tau = taut[jt][1];
        
        Np = N;
        N = 0.0;
        dNdt = 4.0 * PI / 3.0 * Gamma(t) * pow(at[jt][1] / k, 3.0);
        for (int j = 0; j < jt; j++) {
            //N += 4.0*PI/3.0*dt*Gamma(taut[j][0])*pow(at[j][1]*(1.0/k + radius(tau,taut[j][1])),3.0);
            N += 4.0 * PI / 3.0 * dt * (Gamma(taut[j][0]) * pow(at[j][1] * (1.0 / k + tau - taut[j][1]), 3.0) + Gamma(taut[j+1][0]) * pow(at[j+1][1] * (1.0 / k + tau - taut[j+1][1]), 3.0)) / 2.;
            dNdt += 4.0 * PI * dt * Gamma(taut[j][0]) * pow(at[j][1], 3.0) * pow(1.0 / k + tau - taut[j][1], 2.0) / at[jt][1];
        }
        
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

// finds the time range where the computation should be performed
vector<double> findtrange2(function<double(double)> Gamma, double Nbarmin, double kmin) {
    vector<double> trange(2);
    vector<vector<double> > Ft, taut, at, Ht, rhoRt, rhoVt, ttau;
    vector<double> tmp(2);

    int jtmax = 10000;
    double dt = 0.001;
    tmp = averageevolution(Gamma, -3.0, jtmax, dt, Ft, taut, ttau, at, Ht, rhoRt, rhoVt);

    double kmax = tmp[0];
    double tkmax = tmp[1];

    vector<vector<double> > Nk = Nbark(Gamma, kmax, Ft, taut, at);

    vector<vector<double> > Nt(jtmax, vector<double>(2, 0.0));
    for (int jt = 0; jt < jtmax; jt++) {
        Nt[jt][0] = Nk[jt][0];
        Nt[jt][1] = Nk[jt][1];
    }

    vector<vector<double> > kt;
    for (int jt = 0; jt < jtmax; jt++) {
        tmp[0] = Ft[jt][0];
        tmp[1] = 1 / at[jt][1] / Ht[jt][1]; // 1/aH is a growing function after tkmax
        if (tmp[0] > tkmax) {
            kt.push_back(tmp);
        }
    }

    trange[0] = findrootG(Nbarmin, dt, Nt);
    trange[1] = findrootG(1 / kmin / kmax, dt, kt);

    cout << Ft[jtmax - 1][0] << "   " << trange[1] << endl;

    return trange;
}

// the fraction of false vacuum including only j>J bubbles
vector<vector<double>> Fk(function<double(double)> Gamma, const double k, int J, vector<vector<double>>& Nk, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& taut)
{
    vector<vector<double>> F(taut.size());
    vector<double> Nt(taut.size(), 0.);
    vector<double> tmp(2);
    double Rtt0, Rttn, Rt0tn; // R(t; t_*), R(t; t_n), R(t_*; t_n)
    double dR;
    double Ga3n;
    double dt = taut[1][0] - taut[0][0];

    // find the timestep at which bubble cutoff J is reached
    int jt = 0;
    while (Nk[jt][1] < J) {
        jt++;
    }
    int jt0 = jt; // point to the start of approximation


    // it is better to perform large loop over the nucleation time since it's easier to control the evolution of Lorentz factor
    // when the nucleation time remains fixed
    vector<double> gamma_w_c;
    for (int jt_n = 0; jt_n < jt0; jt_n++) { //loop over nucleation times before bubble j_c nucleates
        Ga3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);

        Rt0tn = radius(taut[jt0][1], taut[jt_n][1]);

        //jt = jt0 gives 0 bc R(t, t_*) = 0
        for (jt = jt0 + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
            Rtt0 = radius(taut[jt][1], taut[jt0][1]);


            if (Rtt0 <= 2 / k) { // Theta function
                Nt[jt] += PI * k / 24. * pow(Rtt0, 3.0) * ((3. * Rttn + Rt0tn) * (6. + k * Rt0tn * (6. + k * Rt0tn)) - (Rttn + 3. * Rt0tn) * k * k * Rttn * Rttn) * dt * Ga3n; // power of a is due to integration over the cosmic (not conformal) time
            }
            else {
                cout << "2/k - R(t, t_*) < 0\n";
            }
        }
    }

    for (int jt_n = jt0; jt_n < taut.size(); jt_n++) { // loop over times after bubble j_c is nucleated
        Ga3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);

        for (jt = jt_n + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);

            Nt[jt] += 4. * PI / 3. * pow(Rttn, 3.0) * dt * Ga3n; // power of a is due to integration over the cosmic (not conformal) time
        }
    }

    for (int jt = 0; jt < taut.size(); jt++) {
        tmp[0] = taut[jt][0];
        tmp[1] = exp(-Nt[jt]);
        F[jt] = tmp;
    }

    return F;
}

// the evolution of wall gamma factor (times sigma) before collision obtained by solving (2.5) from 2305.04924
// we approximate the \sqrt(1-1/gamma^2) term by 1, since it's only relevant for R~R_H, when gamma >> 1
// we additionally assume P_{fric} << \Delta V
vector<vector<vector<double>>> gamma_w_fun(vector<vector<double>>& taut, vector<vector<double>>& at, vector<vector<double>>& Ht, const double rhoV0)
{
    vector<vector<vector<double> > > gamma_w_tmp; // gamma_w[jt_n][jt][t, t_n, tau, tau_n, gamma]
    vector<vector<vector<double> > > gamma_w_vec; // gamma_w[jt][jt_n][t, t_n, tau, tau_n, gamma]
    vector< vector<double> > tmp2d;
    vector<double> tmp(5), tmpR(5);
    double t, t_n, tau, tau_n, gamma, gamma0, dR, R_n;
    // we want to run first over all t > t_n keeping t_n fixed
    for (int jt_n = 0; jt_n < taut.size()-2; jt_n++) {
        tmp2d.clear();
        t_n = taut[jt_n][0];
        tau_n = taut[jt_n][1];
        t = t_n;
        tau = tau_n;

        // we put i.c. manually for t = t_n (+dt)
        // we use gamma(R) -> a*R*DeltaV/(2*sigma) as R->0
        gamma = 0; // R(t_n;t_n)=0

        tmp[0] = t;
        tmp[1] = t_n;
        tmp[2] = tau;
        tmp[3] = tau_n;
        tmp[4] = gamma;

        tmp2d.push_back(tmp);

        t = taut[jt_n + 1][0];
        tau = taut[jt_n + 1][1];
        gamma = rhoV0 * radius(taut[jt_n + 1][1], taut[jt_n][1]) * at[jt_n + 1][1] / 2.;

        tmp[0] = t;
        tmp[2] = tau;
        tmp[4] = gamma;

        tmp2d.push_back(tmp);

        tmpR[0] = t_n;
        tmpR[2] = tau_n;

        for (int jt = jt_n + 2; jt < taut.size(); jt++) {
            dR = taut[jt][1] - taut[jt - 1][1]; // we change dt to dR, solving for gamma(t(R))
            R_n = radius(taut[jt][1], taut[jt_n][1]); // radius of bubble nucleated at t_n;

            tmp[0] = taut[jt][0];
            tmp[2] = taut[jt][1];

            gamma0 = gamma;
            gamma += dR * (at[jt][1] * rhoV0 - (2 * gamma0 / R_n) * (1 + 3 * R_n * at[jt][1] * Ht[jt][1] / 2));
            tmp[4] = gamma;

            tmp2d.push_back(tmp);
        }
        gamma_w_tmp.push_back(tmp2d);

    }
    // we add last two values of jt_n manually
    tmp2d.clear();


    tmp[0] = taut[taut.size() - 2][0]; // t
    tmp[1] = tmp[0]; // t_n
    tmp[2] = taut[taut.size() - 2][1]; // tau
    tmp[3] = tmp[2]; // tau_n
    tmp[4] = 0; // gamma

    tmp2d.push_back(tmp);

    tmp[0] = taut[taut.size() - 1][0]; // t
    tmp[2] = taut[taut.size() - 1][1]; // tau
    tmp[4] = rhoV0 * radius(taut[taut.size() - 1][1], taut[taut.size() - 2][1]) * at[taut.size() - 1][1] / 2; // gamma
    tmp2d.push_back(tmp);

    gamma_w_tmp.push_back(tmp2d);

    tmp2d.clear();


    tmp[1] = tmp[0];
    tmp[3] = tmp[2];
    tmp[4] = 0;

    tmp2d.push_back(tmp);
    gamma_w_tmp.push_back(tmp2d);


    return gamma_w_tmp;
}

// gamma(jtmax, jtn, jtc), where jtc represents the collision time and jtmax gives the t at which gamma is measured
vector<double> gamma_c_at_t(const int jtmax, const int jtn, vector<vector<double>>& taut, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<vector<double>>>& gamma_w_vec)
{
    vector<double> gamma_c;
    double gamma, gamma0, dR, R_n;

    // gamma_c.push_back(0.); // no collision happens at t_c = t_n

    // all collision fragments share the same per-step decay factor, so
    // gamma_c(jtc) = gamma_free(jtc) * Prod_{jt = jtc+1}^{jtmax} f(jt): one backward sweep
    gamma_c.assign(jtmax > jtn ? jtmax - jtn : 0, 0.);
    double P = 1.0;
    for (int jtc = jtmax; jtc >= jtn + 1; jtc--) {
        gamma_c[jtc - jtn - 1] = gamma_w_vec[jtn][jtc - jtn][4] * P;
        dR = taut[jtc][1] - taut[jtc - 1][1];
        R_n = taut[jtc][1] - taut[jtn][1];
        P *= (1. - dR * (2. / R_n) * (1 + 3 * R_n * at[jtc][1] * Ht[jtc][1] / 2));
    }

    return gamma_c;
}

// compute the evolution of the boundary term sourced by j>J bubbles
vector<vector<double>> Laplq_term_fun_B(function<double(double)> Gamma, const double k, int J, vector<vector<double>>& Nk, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& taut, vector<vector<double>>& Ft, vector<vector<vector<double>>>& gamma_w_vec)
{
    vector<vector<double>> Laplq_vec(taut.size());
    vector<double> tmp(2);
    double Rtt0, Rttn, Rt0tn; // R(t; t_*), R(t; t_n), R(t_*; t_n)
    double dR;
    double dt = taut[1][0] - taut[0][0];
    double Ga3n;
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
    while (Nk[jt][1] < J) {
        tmp[0] = Nk[jt][0];
        Laplq_vec[jt] = tmp;
        jt++;
    }
    int jt0 = jt; // point to the start of approximation

    // initialize the rest of boundary_vec with 0's
    while (jt < taut.size()) {
        tmp[0] = Nk[jt][0];
        Laplq_vec[jt] = tmp;
        jt++;
    }

    // it is better to perform large loop over the nucleation time since it's easier to control the evolution of Lorentz factor
    // when the nucleation time remains fixed
    for (int jt_n = 0; jt_n < jt0; jt_n++) {
        Ga3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);

        Rt0tn = radius(taut[jt0][1], taut[jt_n][1]);

        //jt = jt0 gives 0 bc R(t, t_*) = 0
        for (jt = jt0 + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
            Rtt0 = radius(taut[jt][1], taut[jt0][1]);
            energy_sum = Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n][4];

            if (Rtt0 <= 2. / k) { // Theta function
                Laplq_vec[jt][1] -= 3 * PI * pow(k, 3.0) / (4 * at[jt][1]) * Rtt0 * (2. / k - Rtt0) * dt * (Rttn + Rt0tn) * (2. / k + Rttn + Rt0tn) * Ga3n * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
            }
            else {
                cout << "2/k - R(t, t_*) < 0\n";
            }
        }
    }



    return Laplq_vec;
}

// compute the evolution of the laplacian of the anisotropic stress sourced by j>J bubbles
vector<vector<double>> LaplPi_term_fun_B(function<double(double)> Gamma, const double k, int J, vector<vector<double>>& Nk, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& taut, vector<vector<double>>& Ft, vector<vector<vector<double>>>& gamma_w_vec)
{
    vector<vector<double>> LaplPi_vec(taut.size());
    vector<double> tmp(2);
    double Rtt0, Rttn, Rt0tn; // R(t; t_*), R(t; t_n), R(t_*; t_n)
    double dR;
    double dt = taut[1][0] - taut[0][0];
    double Ga3n;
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
    while (Nk[jt][1] < J) {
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
    for (int jt_n = 0; jt_n < jt0; jt_n++) {
        Ga3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);

        Rt0tn = radius(taut[jt0][1], taut[jt_n][1]);

        //jt = jt0 gives 0 bc R(t, t_*) = 0
        for (jt = jt0 + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
            Rtt0 = radius(taut[jt][1], taut[jt0][1]);
            energy_sum = Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n][4];


            if (Rtt0 <= 2 / k) { // Theta function
                LaplPi_vec[jt][1] += 3. * PI * pow(k, 3.0) / (4 * pow(at[jt][1], 1.0)) * Ga3n * (1. / Rttn) * (1. / 6.) * Rtt0 * Rtt0 * dt * pow(Rttn + Rt0tn, 2.0) * (6. / k / k + 6. * Rt0tn / k - Rtt0 * (Rttn + Rt0tn)) * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
            }
            else {
                LaplPi_vec[jt][1] += 4. * PI / at[jt][1] * Ga3n * (1. / Rttn) * dt * pow(1. / k + Rt0tn, 3.0); // power of a is due to integration over the cosmic (not conformal) time
            }
        }
    }



    return LaplPi_vec;
}

// compute the evolution of the scalar velocity potential term sourced by j>J bubbles
vector<vector<double>> v_term_fun_B(function<double(double)> Gamma, const double k, int J, vector<vector<double>>& Nk, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& taut, vector<vector<double>>& Ft, vector<vector<vector<double>>>& gamma_w_vec)
{
    vector<vector<double>> v_vec(taut.size());
    vector<double> tmp(2);
    double Rtt0, Rttn, Rt0tn; // R(t; t_*), R(t; t_n), R(t_*; t_n)
    double dR;
    double dt = taut[1][0] - taut[0][0];
    double Ga3n;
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
    while (Nk[jt][1] < J) {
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
    for (int jt_n = 0; jt_n < jt0; jt_n++) { //loop over nucleation times before bubble j_c nucleates
        Ga3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);

        Rt0tn = radius(taut[jt0][1], taut[jt_n][1]);

        //jt = jt0 gives 0 bc R(t, t_*) = 0
        for (jt = jt0 + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
            Rtt0 = radius(taut[jt][1], taut[jt0][1]);
            energy_sum = Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n][4];


            if (Rtt0 <= 2 / k) { // Theta function
                v_vec[jt][1] -= PI * k / (24 * at[jt][1]) * pow(Rtt0, 3.0) * ( (3. * Rttn + Rt0tn) * (6. + k * Rt0tn * (6. + k * Rt0tn)) - (Rttn + 3. * Rt0tn) * k * k * Rttn * Rttn ) * dt * Ga3n * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
            }
            else {
                v_vec[jt][1] -= 4. * PI / (3. * at[jt][1]) * (pow(Rttn, 3.0) - pow(1. / k + Rt0tn, 3.0)) * dt * Ga3n * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
            }
        }
    }

    for (int jt_n = jt0; jt_n < taut.size(); jt_n++) { // loop over times after bubble j_c is nucleated
        Ga3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);

        for (jt = jt_n + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
            energy_sum = Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n][4];

            v_vec[jt][1] -= 4. * PI / (3. * at[jt][1]) * pow(Rttn, 3.0) * dt * Ga3n * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
        }
    }

    return v_vec;
}

// compute the evolution of the anisotropic stress scalar potential sourced by j>J bubbles
vector<vector<double>> Pi_term_fun_B(function<double(double)> Gamma, const double k, int J, vector<vector<double>>& Nk, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& taut, vector<vector<double>>& Ft, vector<vector<vector<double>>>& gamma_w_vec)
{
    vector<vector<double>> Pi_vec(taut.size());
    vector<double> tmp(2);
    double Rtt0, Rttn, Rt0tn; // R(t; t_*), R(t; t_n), R(t_*; t_n)
    double dR;
    double dt = taut[1][0] - taut[0][0];
    double Ga3n;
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
    while (Nk[jt][1] < J) {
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
    for (int jt_n = 0; jt_n < jt0; jt_n++) { //loop over nucleation times before bubble j_c nucleates
        Ga3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);

        Rt0tn = radius(taut[jt0][1], taut[jt_n][1]);

        //jt = jt0 gives 0 bc R(t, t_*) = 0
        for (jt = jt0 + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
            Rtt0 = radius(taut[jt][1], taut[jt0][1]);
            energy_sum = Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n][4];

            if (Rtt0 <= 2 / k) { // Theta function
                Pi_vec[jt][1] += PI * k / (960 * at[jt][1]) * pow(Rtt0, 4.0) * (24. * (1. + k * Rt0tn) * (5. * Rttn + 4. * Rt0tn + Rt0tn * Rt0tn / Rttn) - k * k * (Rttn + Rt0tn) * (5. * Rttn * Rttn + 15. * Rttn * Rt0tn - 25. * Rt0tn * Rt0tn + 3. * pow(Rt0tn, 3.0) / Rttn)) * dt * Ga3n * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
            }
            else {
                Pi_vec[jt][1] += 2. * PI / (15. * at[jt][1]) * pow(k, -5.0) * (6. + k * (2. * k * k * k * k * pow(Rttn, 5.0) + 24. * Rt0tn - 5. * k * Rttn * Rttn * pow(1. + k * Rt0tn, 3.0) + 3. * k * Rt0tn * Rt0tn * (13. + k * Rt0tn * (11. + k * Rt0tn * (5. + k * Rt0tn))))) * dt * Ga3n * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
            }
        }
    }

    for (int jt_n = jt0; jt_n < taut.size(); jt_n++) { // loop over times after bubble j_c is nucleated
        Ga3n = Gamma(taut[jt_n][0]) * pow(at[jt_n][1], 3.0);

        for (jt = jt_n + 1; jt < taut.size(); jt++) {

            dR = taut[jt][1] - taut[jt - 1][1];
            Rttn = radius(taut[jt][1], taut[jt_n][1]);
            energy_sum = Ft[jt][1] * gamma_w_vec[jt_n][jt - jt_n][4];

            Pi_vec[jt][1] += 4. * PI / (15. * at[jt][1]) * pow(Rttn, 4.0) * dt * Ga3n * energy_sum; // power of a is due to integration over the cosmic (not conformal) time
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
    vector<vector<vector<double> > > Cd(taut.size(), vector<vector<double> >(jdmax, vector<double>(3)));
    for (int jt = 0; jt < taut.size(); jt++) {

        if (jt > 0 && Ft[jt][1] < 1e-12) { // nucleation impossible: row stays empty - proper care necessary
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

// compute (rho + p)v averaged over infinite volume of the Universe
void avgv_B(function<double(double)> Gamma, vector<vector<double>>& Ft, vector<vector<double>>& taut, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& rhoRt, vector<vector<vector<double> > >& gamma_w_vec, vector<vector<double>>& avgvt)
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
    for (int jt = 1; jt < at.size(); jt++) {
        v = 0.;

        // loop over nucleation times
        for (int it = 0; it < jt; it++) {
            siggam = gamma_w_vec[it][jt - it][4] * puncol[jt][1];

            v += dt * Gamma(at[it][0]) * siggam * pow(taut[jt][1] - taut[it][1], 3.0) * pow(at[it][1], 3.0);
        }

        v *= -4. * PI / (3. * at[jt][1]);

        tmp[0] = at[jt][0];
        tmp[1] = v;
        avgvt.push_back(tmp);
    }
}

// compute Pi averaged over infinite volume of the Universe
void avgPi_B(function<double(double)> Gamma, vector<vector<double>>& Ft, vector<vector<double>>& taut, vector<vector<double>>& at, vector<vector<double>>& Ht, vector<vector<double>>& rhoRt, vector<vector<vector<double> > >& gamma_w_vec, vector<vector<double>>& avgPit)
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
    for (int jt = 1; jt < at.size(); jt++) {
        Pi = 0.;

        // loop over nucleation times
        for (int it = 0; it < jt; it++) {
            siggam = gamma_w_vec[it][jt - it][4] * puncol[jt][1];

            Pi += dt * Gamma(at[it][0]) * siggam * pow(taut[jt][1] - taut[it][1], 4.0) * pow(at[it][1], 3.0);
        }

        Pi *= 4. * PI / (15. * at[jt][1]);

        tmp[0] = at[jt][0];
        tmp[1] = Pi;
        avgPit.push_back(tmp);
    }
}