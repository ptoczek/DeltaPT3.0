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

    bool scenario_A_exist, scenario_B_exist; // check if both scenarios have been realized for the particular (beta, gamma) point
    string filename0;
    ifstream infile0;

    // we want to check if result file corresponding to the scale k = 0.9kmax has been generated, as it's one of the quickest and in the most important range of scales
    filename0 = "deltaCbinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_12.dat";
    infile0.open(filename0.c_str());
    scenario_A_exist = infile0.is_open();
    infile0.close();
    filename0 = "deltaCbinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_12.dat";
    infile0.open(filename0.c_str());
    scenario_B_exist = infile0.is_open();
    infile0.close();


    double temp; // auxiliary container to dump the \delta values of P(\delta) distributions when reading files

    vector<vector<double> > deltaNbins(Nbins, vector<double>(jkmax+1, 0.0));
    vector<vector<double> > phibins(Nbins, vector<double>(jkmax + 1, 0.0));
    vector<vector<double> > psibins(Nbins, vector<double>(jkmax + 1, 0.0));
    vector<vector<double> > deltaCbins(Nbins, vector<double>(jkmax + 1, 0.0));
    vector<vector<double> > Rbins(Nbins, vector<double>(jkmax + 1, 0.0));

    bool first_file_open = 1; // if some first input files were not generated, properly construct the output and fill with 0's where necessary

    if (scenario_A_exist) {
        // input distributions
        filename = "deltaNbinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
        infileD1.open(filename.c_str());
        if (!infileD1.is_open()) { // no input file
            first_file_open = 0;
        }
        filename2 = "phibinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
        infileD2.open(filename2.c_str());
        filename3 = "deltaCbinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
        infileD3.open(filename3.c_str());
        filename4 = "Rbinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
        infileD4.open(filename4.c_str());
        filename5 = "psibinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
        infileD5.open(filename5.c_str());
        if (first_file_open) {
            for (int j = 0; j < Nbins; j++) {
                infileD1 >> deltaNbins[j][0] >> deltaNbins[j][1];
                infileD2 >> phibins[j][0] >> phibins[j][1];
                infileD3 >> deltaCbins[j][0] >> deltaCbins[j][1];
                infileD4 >> Rbins[j][0] >> Rbins[j][1];
                infileD5 >> psibins[j][0] >> psibins[j][1];
            }
        }        
        infileD1.close();
        infileD2.close();
        infileD3.close();
        infileD4.close();
        infileD5.close();

        for (int jk = 1; jk < jkmax; jk++) {
            filename = "deltaNbinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
            infileD1.open(filename.c_str());
            filename2 = "phibinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
            infileD2.open(filename2.c_str());
            filename3 = "deltaCbinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
            infileD3.open(filename3.c_str());
            filename4 = "Rbinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
            infileD4.open(filename4.c_str());
            filename5 = "psibinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
            infileD5.open(filename5.c_str());
            if (infileD1.is_open() && !first_file_open) { // if it's the first accessible result file
                first_file_open = 1;
                for (int j = 0; j < Nbins; j++) {
                    infileD1 >> deltaNbins[j][0] >> deltaNbins[j][jk + 1];
                    infileD2 >> phibins[j][0] >> phibins[j][jk + 1];
                    infileD3 >> deltaCbins[j][0] >> deltaCbins[j][jk + 1];
                    infileD4 >> Rbins[j][0] >> Rbins[j][jk + 1];
                    infileD5 >> psibins[j][0] >> psibins[j][jk + 1];
                }
            }
            if (infileD1.is_open() && first_file_open) {
                for (int j = 0; j < Nbins; j++) {
                    infileD1 >> temp >> deltaNbins[j][jk + 1];
                    infileD2 >> temp >> phibins[j][jk + 1];
                    infileD3 >> temp >> deltaCbins[j][jk + 1];
                    infileD4 >> temp >> Rbins[j][jk + 1];
                    infileD5 >> temp >> psibins[j][jk + 1];
                }
            }            
            infileD1.close();
            infileD2.close();
            infileD3.close();
            infileD4.close();
            infileD5.close();
        }

        // output distributions
        filename = "deltaNbinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfileD1.open(filename.c_str());
        filename2 = "phibinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfileD2.open(filename2.c_str());
        filename3 = "deltaCbinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfileD3.open(filename3.c_str());
        filename4 = "Rbinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfileD4.open(filename4.c_str());
        filename5 = "psibinsk_A_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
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

    }

    if (scenario_B_exist) {
        first_file_open = 1;

        // clear output vectors in case they were filled with scenario A results
        deltaNbins.assign(Nbins, vector<double>(jkmax + 1, 0.0));
        phibins.assign(Nbins, vector<double>(jkmax + 1, 0.0));
        psibins.assign(Nbins, vector<double>(jkmax + 1, 0.0));
        deltaCbins.assign(Nbins, vector<double>(jkmax + 1, 0.0));
        Rbins.assign(Nbins, vector<double>(jkmax + 1, 0.0));

        // input distributions
        filename = "deltaNbinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
        infileD1.open(filename.c_str());
        if (!infileD1.is_open()) { // no input file
            first_file_open = 0;
        }
        filename2 = "phibinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
        infileD2.open(filename2.c_str());
        filename3 = "deltaCbinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
        infileD3.open(filename3.c_str());
        filename4 = "Rbinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
        infileD4.open(filename4.c_str());
        filename5 = "psibinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_0.dat";
        infileD5.open(filename5.c_str());
        if (first_file_open) {
            for (int j = 0; j < Nbins; j++) {
                infileD1 >> deltaNbins[j][0] >> deltaNbins[j][1];
                infileD2 >> phibins[j][0] >> phibins[j][1];
                infileD3 >> deltaCbins[j][0] >> deltaCbins[j][1];
                infileD4 >> Rbins[j][0] >> Rbins[j][1];
                infileD5 >> psibins[j][0] >> psibins[j][1];
            }
        }
        infileD1.close();
        infileD2.close();
        infileD3.close();
        infileD4.close();
        infileD5.close();

        for (int jk = 1; jk < jkmax; jk++) {
            filename = "deltaNbinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
            infileD1.open(filename.c_str());
            filename2 = "phibinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
            infileD2.open(filename2.c_str());
            filename3 = "deltaCbinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
            infileD3.open(filename3.c_str());
            filename4 = "Rbinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
            infileD4.open(filename4.c_str());
            filename5 = "psibinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + "_k_index_" + to_string(jk) + ".dat";
            infileD5.open(filename5.c_str());
            if (infileD1.is_open() && !first_file_open) { // if it's the first accessible result file
                first_file_open = 1;
                for (int j = 0; j < Nbins; j++) {
                    infileD1 >> deltaNbins[j][0] >> deltaNbins[j][jk + 1];
                    infileD2 >> phibins[j][0] >> phibins[j][jk + 1];
                    infileD3 >> deltaCbins[j][0] >> deltaCbins[j][jk + 1];
                    infileD4 >> Rbins[j][0] >> Rbins[j][jk + 1];
                    infileD5 >> psibins[j][0] >> psibins[j][jk + 1];
                }
            }
            if (infileD1.is_open() && first_file_open) {
                for (int j = 0; j < Nbins; j++) {
                    infileD1 >> temp >> deltaNbins[j][jk + 1];
                    infileD2 >> temp >> phibins[j][jk + 1];
                    infileD3 >> temp >> deltaCbins[j][jk + 1];
                    infileD4 >> temp >> Rbins[j][jk + 1];
                    infileD5 >> temp >> psibins[j][jk + 1];
                }
            }
            infileD1.close();
            infileD2.close();
            infileD3.close();
            infileD4.close();
            infileD5.close();
        }

        // output distributions
        filename = "deltaNbinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfileD1.open(filename.c_str());
        filename2 = "phibinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
        outfileD2.open(filename2.c_str());
        filename3 = "deltaCbinsk_B_beta_" + to_string_prec(beta, 3) + "_gammaperbeta_" + to_string_prec(gammapbeta, 3) + ".dat";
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

    }
    
    return 0;
}
