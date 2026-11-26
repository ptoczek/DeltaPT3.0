#include "basics.h"

vector<double> averageevolution(function<double(double)> Gamma, const double tmin, const int jtmax, const double dt, vector<vector<double> > &Ft, vector<vector<double> > &taut, vector<vector<double> > &ttau, vector<vector<double> > &at, vector<vector<double> > &Ht, vector<vector<double> > &rhoRt, vector<vector<double> > &rhoVt);

// deltaP_out is a pure OUTPUT table, one row {t, deltaP} per background timestep, with
// deltaP = deltarhoR/3 - deltarhoV. Together with Lapl_Pi it makes the Euler residual of
// Eq. (Euler_residual) directly measurable from the profile tables instead of rebuilt:
//   dq/dt + 4 H q + ((rho+P) Phi + deltaP + (2/3) LaplPi)/a = 0
// is the very update this routine integrates for q_dyn, so all five terms are now written.
void rhoevolutionNG_new(vector<vector<double> >& F, vector<vector<double> >& deltaC, vector<vector<double> >& deltaN, vector<vector<double> >& phiN, vector<vector<double> >& psiN, vector<vector<double> >& vN, vector<vector<double> >& Boundary, vector<vector<double> >& R, vector<vector<double> >& Pi, vector<vector<double> >& Lapl_Pi, vector<vector<double> >& deltaP_out, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& rhoVt, vector<vector<double> >& FW, vector<vector<double> >& N, vector<vector<double> >& vbkgt, vector<vector<double> >& Pibkgt, vector<vector<vector<double> > >& pd, double k, int J, int jdmax, rgen& mt, vector<vector<double> >& gamma_w_vec, vector<vector<double> >& boundaryJ, vector<vector<double> >& LaplPiJ, vector<vector<double> >& vJ, vector<vector<double> >& PiJ, std::vector<std::vector<double>>* histout = nullptr, std::vector<std::vector<double>>* histin = nullptr);

// [disabled dead variant] void rhoevolutionNG_new0(vector<vector<double> >& F, vector<vector<double> >& deltaC, vector<vector<double> >& deltaN, vector<vector<double> >& phiN, vector<vector<double> >& psiN, vector<vector<double> >& vN, vector<vector<double> >& Boundary, vector<vector<double> >& R, vector<vector<double> >& Pi, vector<vector<double> >& Lapl_Pi, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& rhoVt, vector<vector<double> >& FW, vector<vector<double> >& N, vector<vector<double> >& vbkgt, vector<vector<double> >& Pibkgt, vector<vector<vector<double> > >& pd, double k, int J, int jdmax, rgen& mt, vector<vector<double> >& gamma_w_vec, vector<vector<double> >& boundaryJ, vector<vector<double> >& LaplPiJ, vector<vector<double> >& vJ, vector<vector<double> >& PiJ);

// [disabled dead variant] void rhoevolutionNG_new1(function<double(double)> Gamma, vector<vector<double> >& F, vector<vector<double> >& deltaC, vector<vector<double> >& deltaN, vector<vector<double> >& phiN, vector<vector<double> >& psiN, vector<vector<double> >& vN, vector<vector<double> >& Boundary, vector<vector<double> >& R, vector<vector<double> >& Pi, vector<vector<double> >& Lapl_Pi, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& rhoVt, vector<vector<double> >& FW, vector<vector<double> >& N, vector<vector<double> >& vbkgt, vector<vector<double> >& Pibkgt, vector<vector<vector<double> > >& pd, double k, int J, int jdmax, rgen& mt, vector<vector<double> >& gamma_w_vec, vector<vector<double> >& boundaryJ, vector<vector<double> >& LaplPiJ, vector<vector<double> >& vJ, vector<vector<double> >& PiJ, vector<vector<double> >& dNdttab);

// [disabled dead variant] void rhoevolutionNG_new2(function<double(double)> Gamma, vector<vector<double> >& F, vector<vector<double> >& deltaC, vector<vector<double> >& deltaN, vector<vector<double> >& phiN, vector<vector<double> >& psiN, vector<vector<double> >& vN, vector<vector<double> >& Boundary, vector<vector<double> >& R, vector<vector<double> >& Pi, vector<vector<double> >& Lapl_Pi, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& rhoVt, vector<vector<double> >& FW, vector<vector<double> >& N, vector<vector<double> >& vbkgt, vector<vector<double> >& Pibkgt, vector<vector<vector<double> > >& pd, double k, int J, int jdmax, rgen& mt, vector<vector<double> >& gamma_w_vec, vector<vector<double> >& boundaryJ, vector<vector<double> >& LaplPiJ, vector<vector<double> >& vJ, vector<vector<double> >& PiJ, vector<vector<double> >& dNdttab, vector<vector<vector<double> > >& deltapd);

// [disabled dead variant] void rhoevolutionNG_new4(function<double(double)> Gamma, vector<vector<double> >& F, vector<vector<double> >& deltaC, vector<vector<double> >& deltaN, vector<vector<double> >& phiN, vector<vector<double> >& psiN, vector<vector<double> >& vN, vector<vector<double> >& Boundary, vector<vector<double> >& R, vector<vector<double> >& Pi, vector<vector<double> >& Lapl_Pi, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& rhoVt, vector<vector<double> >& FW, vector<vector<double> >& N, vector<vector<double> >& vbkgt, vector<vector<double> >& Pibkgt, vector<vector<vector<double> > >& pd, double k, int J, int jdmax, rgen& mt, vector<vector<double> >& gamma_w_vec, vector<vector<double> >& boundaryJ, vector<vector<double> >& LaplPiJ, vector<vector<double> >& vJ, vector<vector<double> >& PiJ, vector<vector<double> >& dNdttab, vector<vector<vector<double> > >& deltapd);

double findtk(double k, double tkmax, vector<vector<double> > &at, vector<vector<double> > &Ht);

vector<vector<double> > Nbark(function<double(double)> Gamma, const double k, vector<vector<double> > &Ft, vector<vector<double> > &taut, vector<vector<double> > &at);

std::vector<std::vector<double> > sample_global_catalogue(function<double(double)> Gamma, const double Rmax, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& rhoVt, rgen& mt, int jt_nuc_max = -1);

double Rstar(function<double(double)> Gamma, vector<vector<double> > &Ft, vector<vector<double> > &at, double tp);

vector<double> findtrange(function<double(double)> Gamma, double Nbarmin, double Fmin);

vector<vector<double> > Fk2(vector<vector<double> >& Nk, vector<vector<vector<double> > >& pd, const double k, int J, vector<vector<double> >& taut);

vector<vector<double> > gamma_w_fun(vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, const double rhoV0, const int jtn_cut);

vector<double> gamma_c_at_t(const int jtmax, const int jtn, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double> >& Ht, vector<vector<double> >& gamma_w_vec);

vector<vector<double> > boundary_term_fun(function<double(double)> Gamma, const double k, int J, vector<vector<double> >& Nk, vector<vector<double> >& at, vector<vector<double>>& Ht, vector<vector<double> >& taut, vector<vector<double> >& Ft, vector<vector<double> >& gamma_w_vec);

vector<vector<double> > LaplPi_term_fun(function<double(double)> Gamma, const double k, int J, vector<vector<double> >& Nk, vector<vector<double> >& at, vector<vector<double>>& Ht, vector<vector<double> >& taut, vector<vector<double> >& Ft, vector<vector<double> >& gamma_w_vec);

vector<vector<double> > v_term_fun(function<double(double)> Gamma, const double k, int J, vector<vector<double> >& Nk, vector<vector<double> >& at, vector<vector<double>>& Ht, vector<vector<double> >& taut, vector<vector<double> >& Ft, vector<vector<double> >& gamma_w_vec);

vector<vector<double> > Pi_term_fun(function<double(double)> Gamma, const double k, int J, vector<vector<double> >& Nk, vector<vector<double> >& at, vector<vector<double>>& Ht, vector<vector<double> >& taut, vector<vector<double> >& Ft, vector<vector<double> >& gamma_w_vec);

vector<vector<vector<double> > > ddist(function<double(double)> Gamma, const double k, int jdmax, vector<vector<double> > &Ft, vector<vector<double> > &taut, vector<vector<double> > &at, vector<vector<double> > &ttau);

double Vfrac(double rj, double dj, double k);

double dArea(double rj, double dj, double k);

double radius_pert(double tau, double taun, int jt, int jtn, vector<vector<double> >& phi, vector<vector<double> >& at);

double Sint2(double d, double R, double k);

void avgv(function<double(double)> Gamma, vector<vector<double> >& Ft, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double>>& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& gamma_w_vec, vector<vector<double> >& avgvt);

void avgPi(function<double(double)> Gamma, vector<vector<double> >& Ft, vector<vector<double> >& taut, vector<vector<double> >& at, vector<vector<double>>& Ht, vector<vector<double> >& rhoRt, vector<vector<double> >& gamma_w_vec, vector<vector<double> >& avgPit);
