// second version of main.cpp, prepared specifically to be run on the cluster - combine the results from main_cluster_run.cpp for given {beta, gamma}

#include "functions.h"

int main (int argc, char *argv[]) {
    
    // parameters of the nucleation rate:
    const double beta = atof(argv[1]);
    const double gammapbeta = atof(argv[2]);

    // list of k/kmax values
    vector<double> klist{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 1.0 };
    int jkmax = klist.size();

    int Nbins = 10000; // # of bins, make sure it does not vary between files

    string filename, filename2, filename3, filename4, filename5;
    ofstream outfileD1, outfileD2, outfileD3, outfileD4, outfileD5;
    ifstream infileD1, infileD2, infileD3, infileD4, infileD5;

    double temp; // auxiliary container to dump the \delta values of P(\delta) distributions when reading files

    vector<vector<double> > deltaNbins(Nbins, vector<double>(jkmax+1));
    vector<vector<double> > phibins(Nbins, vector<double>(jkmax + 1));
    vector<vector<double> > psibins(Nbins, vector<double>(jkmax + 1));
    vector<vector<double> > deltaCbins(Nbins, vector<double>(jkmax + 1));
    vector<vector<double> > Rbins(Nbins, vector<double>(jkmax + 1));

    // input distributions
    filename = "deltaNbinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
    infileD1.open(filename.c_str());
    filename2 = "phibinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
    infileD2.open(filename2.c_str());
    filename3 = "deltaCbinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
    infileD3.open(filename3.c_str());
    filename4 = "Rbinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
    infileD4.open(filename4.c_str());
    filename5 = "psibinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
    infileD5.open(filename5.c_str());
    for (int j = 0; j < Nbins; j++) {
        infileD1 >> deltaNbins[j][0] >> deltaNbins[j][1];
        infileD2 >> phibins[j][0] >> phibins[j][1];
        infileD3 >> deltaCbins[j][0] >> deltaCbins[j][1];
        infileD4 >> Rbins[j][0] >> Rbins[j][1];
        infileD5 >> psibins[j][0] >> psibins[j][1];
    }
    infileD1.close();
    infileD2.close();
    infileD3.close();
    infileD4.close();
    infileD5.close();

    for (int jk = 1; jk < jkmax; jk++) {
        filename = "deltaNbinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
        infileD1.open(filename.c_str());
        filename2 = "phibinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
        infileD2.open(filename2.c_str());
        filename3 = "deltaCbinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
        infileD3.open(filename3.c_str());
        filename4 = "Rbinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
        infileD4.open(filename4.c_str());
        filename5 = "psibinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
        infileD5.open(filename5.c_str());
        for (int j = 0; j < Nbins; j++) {
            infileD1 >> temp >> deltaNbins[j][jk+1];
            infileD2 >> temp >> phibins[j][jk + 1];
            infileD3 >> temp >> deltaCbins[j][jk + 1];
            infileD4 >> temp >> Rbins[j][jk + 1];
            infileD5 >> temp >> psibins[j][jk + 1];
        }
        infileD1.close();
        infileD2.close();
        infileD3.close();
        infileD4.close();
        infileD5.close();
    }

    // output distributions
    filename = "deltaNbinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileD1.open(filename.c_str());
    filename2 = "phibinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
    outfileD2.open(filename2.c_str());
    filename3 = "deltaCbinsk_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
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
            outfileD1 << deltaNbins[j][jk + 1] << "    ";
            outfileD2 << phibins[j][jk + 1] << "    ";
            outfileD3 << deltaCbins[j][jk + 1] << "    ";
            outfileD4 << Rbins[j][jk + 1] << "    ";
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
    
    return 0;
}
