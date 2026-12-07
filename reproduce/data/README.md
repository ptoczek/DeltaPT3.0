# Data

The data are on Zenodo (DOI to be added) as two archives, which `python data/fetch.py`
downloads and unpacks here. Set `DELTAPT_DATA` to use a data folder elsewhere.

| Archive | Size | Needed for |
|---|---|---|
| `deltapt3_figure_data.tar.gz` | 175 MB | `make figures` |
| `deltapt3_raw_production.tar.gz` | 1.7 GB | `make pipeline` (`python data/fetch.py --raw`) |

## Figure data

| Folder | Content | Made by |
|---|---|---|
| `catalogue/` | One nucleation history at beta/H_* = 5 on a large ball (the "global catalogue", index g1692999): its bubbles `catalogue_A_g1692999.dat` (conformal nucleation time, comoving distance), the background `bkg_{A,B}_*.dat` (t, a, H, aH), and the ball averages on 32 nested radii `profile_{A,B}_*.dat` for closures A and B. `dense/` holds the ball of Fig. `fig:bkg_and_pert` (L = 1.032194) at every time step of the solver, with the momentum-flux source of delta^(C) as a twelfth column. `sigmagamma_dump_A_*.dat.gz` holds the collision-averaged wall energy of a few bubbles. | `solver/catalogue` |
| `validation/runA`, `runB` | Ten histories at beta/H_* = 8 and k = 0.9 k_max, evolved to t H_* = 100, closures A and B, with the background and the list of k. | `solver/validation` |
| `spectrum/` | Variance of the curvature perturbation in top-hat balls against k/k_max, at beta/H_* = 4 to 20, 10^5 histories per point. | see `solver/README.md` (not reproducible) |
| `external/` | Upper edge of the region excluded by Lewicki, Toczek and Vaskonen, arXiv:2402.04158, Fig. 2, digitised. | digitisation |
| `reduced/` | Products of `pipeline/`, listed below. | `make pipeline` |

Reduced files:

| File | Content | Producer |
|---|---|---|
| `precise_A.json`, `precise_B.json` | Per history of the precise production, beta/H_* = 3 to 8: collapse ratio, threshold, compaction, collapse scale, shape, and the number of histories run. | `pipeline/reduce_precise.py` |
| `precise_nowall_B.json` | As `precise_B.json`, for scenario B without the wall terms at beta/H_* = 3 to 6 (the faint lines of the letter's Fig. `fig:survival`). | `pipeline/reduce_nowall.py` |
| `largest_peaks.json` | Compaction profiles of the ten largest peaks at beta/H_* = 3 and 6. | `pipeline/largest_peaks.py` |
| `inv_calH_max.json` | 1/(aH)_max per rate, from the radius grid of the production. | `pipeline/inv_calH_max.py` |
| `tail_threshold_A.json`, `tail_threshold_B.json` | Threshold of the fast estimate, the mean of delta_c over the top 5 percent in x. | `pipeline/tail_threshold.py` |
| `fast_A.npz`, `fast_B.npz` | delta^(C) of the fast production, 10^6 histories per rate, sorted. | `pipeline/collect_fast.py` |
| `xi_tail.json` | Mean of [H(t_L)/H_*]^{1/2} over the top 1 percent of the tail. | `pipeline/xi_tail.py` |
| `tail_fits_A.json`, `tail_fits_B.json` | Tail fits of the survival per rate and joint over the rates, for the four forms, with bootstrap errors and beta_PBH. | `pipeline/fit_tails.py` |
| `highrate_A.json` | Scenario A at beta/H_* = 9 to 12 from the fast arm alone: the compressed form fitted jointly over these rates and the fast production at 6 to 8, with T_reh at f_PBH = 1 per rate. | `pipeline/highrate.py` |
| `PR_fit_LV16_a3.json` | Fit of the curvature spectrum per rate and joint over the rates. | `pipeline/spectrum_fit.py` |

The reduced files of the archive are those of the papers. `make pipeline` reproduces them
bit for bit with numpy 1.26.4 and scipy 1.13.1, except `PR_fit_LV16_a3.json` and
`highrate_A.json`, which were made with the versions of `requirements.txt`. With the
versions of `requirements.txt` every step agrees to about 1e-11 relative, except the
DeltaFit2 tail fits, which move by up to 4e-4 relative because the least-squares routine
of scipy changed. Figures made from either set are pixel-identical.

## Raw production

| Folder | Content | Made by |
|---|---|---|
| `precise/A`, `precise/B` | Precise production, beta/H_* = 3 to 8, 26 nested radii per history. Each chunk folder holds `*_dC.bin` (Nsim x 26 float64, delta^(C) of each radius at its re-entry), `*_prof.bin` (Nsim x 26 x 26 float64, each radius at the re-entry time of every other) and `*_meta.txt` (counts, radii, evaluation times, seeds). | `solver/production` |
| `precise_nowall/B` | Scenario B without the wall terms (`PTL_NOWALL=1`), the histories of `precise/B` from `js` = 0, beta/H_* = 3 to 6, chunks of 1024 histories, same layout. | `solver/production` with `nowall.patch` |
| `fast/A`, `fast/B` | Fast production, beta/H_* = 3 to 8, one radius, 64 chunks of 15625 histories per rate. `*_dC.bin` holds one float64 per history. | `solver/production` |
| `fast_highrate/A` | Fast production of scenario A at beta/H_* = 9 to 12, folders `b9` to `b12`, five chunks of 2000 histories per rate. | `solver/production` |

Scenarios A and B replay the same histories with the same seeds.
