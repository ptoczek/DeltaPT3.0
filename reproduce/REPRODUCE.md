# Figure by figure

Every figure is made by `python figures/<paper>/<name>.py`, which writes `<name>.pdf`
into `output/` (or `--out DIR`). Figures are listed in the order of the papers and named
by their LaTeX label. Data paths are relative to `data/`. The last column gives the
pipeline steps between the figure and the raw solver output, and the solver program at
the end of the chain.

## Long paper

| Figure | Label | Reads | From the solver through |
|---|---|---|---|
| `big_picture` | `fig:big_picture` | nothing, schematic | |
| `sigmagamma_avg` | `fig:sigmagamma_avg` | `catalogue/sigmagamma_dump_A_g1692999.dat.gz`, `catalogue/bkg_A_g1692999.dat` | `solver/catalogue` with `sigmagamma_dump.patch` |
| `coarse_graining_window` | `fig:cg_window` | `catalogue/profile_A_*`, `catalogue/catalogue_A_*`, `catalogue/bkg_A_*` | `solver/catalogue` |
| `nucleation_statistics` | `fig:nuc_walls` | `catalogue/catalogue_A_*`, `catalogue/bkg_A_*` | `solver/catalogue` |
| `background_and_perturbations` | `fig:bkg_and_pert` | `catalogue/dense/profile_{A,B}_*`, `catalogue/catalogue_A_*`, `catalogue/bkg_A_*` | `solver/catalogue` |
| `perturbations_ensemble` | `fig:scenarioAB_ensemble` | `validation/run{A,B}` | `solver/validation` |
| `PR_fitfunc_validation` | `fig:PR_fitfunc` | `spectrum/*.csv`, `reduced/PR_fit_LV16_a3.json` | `spectrum_fit`; the spectrum tables cannot be regenerated |
| `pdf_deltaC` | `fig:pdf_deltaC` | `reduced/fast_{A,B}.npz` | `collect_fast` < `fast/` < `solver/production` |
| `compaction_betascan` | `fig:compaction_betascan` | `reduced/largest_peaks.json`, `reduced/tail_threshold_{A,B}.json` | `largest_peaks`, `reduce_precise`, `tail_threshold` < `precise/` < `solver/production` |
| `deltaC_and_thresholds` | `fig:deltaC_thresholds` | `reduced/precise_{A,B}.json`, `reduced/tail_threshold_{A,B}.json` | `reduce_precise`, `tail_threshold` < `precise/` |
| `deltaCc_vs_deltaC` | `fig:dcc_vs_dc` | `reduced/precise_{A,B}.json` | `reduce_precise` < `precise/` |
| `survival_tailforms` | `fig:survival` | `reduced/precise_{A,B}.json`, `reduced/tail_fits_{A,B}.json`, `reduced/fast_{A,B}.npz` | `fit_tails`, `collect_fast`, `tail_threshold`, `reduce_precise` < `precise/`, `fast/` |
| `ratio_by_Lmax` | `fig:ratio_by_Lmax` | `reduced/precise_B.json`, `reduced/inv_calH_max.json` | `reduce_precise`, `inv_calH_max` < `precise/B` |
| `psi_mass_function` | `fig:psi_mass_function` | `reduced/precise_B.json` | `reduce_precise` < `precise/B` |
| `bound_treh` | `fig:bound_treh` | `reduced/tail_fits_{A,B}.json`, `reduced/xi_tail.json`, `reduced/highrate_A.json`, `external/ltv2402_bound_digitised.json` | `fit_tails`, `xi_tail`, `highrate` < `precise/`, `fast/`, `fast_highrate/` |
| `appD_late_bubbles` | `fig:appD_late` | nothing, schematic | |
| `survival_forms` | `fig:survival_forms` | `reduced/precise_{A,B}.json`, `reduced/tail_fits_{A,B}.json` | `fit_tails`, `reduce_precise` < `precise/`, `fast/` |

## Letter

| Figure | Label | Reads | From the solver through |
|---|---|---|---|
| `letter_bubbles_ball` | `fig:ball` | nothing, schematic | |
| `letter_compaction` | `fig:compaction` | `reduced/largest_peaks.json`, `reduced/tail_threshold_A.json` | `largest_peaks`, `tail_threshold`, `reduce_precise` < `precise/` |
| `letter_survival` | `fig:survival` | `reduced/precise_{A,B}.json`, `reduced/tail_fits_{A,B}.json`, `reduced/xi_tail.json` | `fit_tails`, `xi_tail`, `reduce_precise` < `precise/`, `fast/` |
| `letter_bound_flipped` | `fig:bound` | `reduced/tail_fits_{A,B}.json`, `reduced/xi_tail.json`, `external/ltv2402_bound_digitised.json` | `fit_tails`, `xi_tail` < `precise/`, `fast/` |

## Pipeline order

`make pipeline` runs, in this order,

| Step | Reads | Writes |
|---|---|---|
| `spectrum_fit` | `spectrum/` | `PR_fit_LV16_a3.json` |
| `reduce_precise` | `precise/{A,B}` | `precise_{A,B}.json` |
| `largest_peaks` | `precise/{A,B}` | `largest_peaks.json` |
| `inv_calH_max` | `precise/B` | `inv_calH_max.json` |
| `tail_threshold` | `precise_{A,B}.json` | `tail_threshold_{A,B}.json` |
| `collect_fast` | `fast/{A,B}` | `fast_{A,B}.npz` |
| `xi_tail` | `precise_{A,B}.json` | `xi_tail.json` |
| `fit_tails` | `precise_{A,B}.json`, `tail_threshold_{A,B}.json`, `fast_{A,B}.npz` | `tail_fits_{A,B}.json` |
| `highrate` | `fast_highrate/A`, `tail_fits_A.json`, `xi_tail.json` | `highrate_A.json` |

All outputs go to `data/reduced/`. `fit_tails` is the slow step, about ten minutes per
scenario on ten cores (`--workers` sets the number of processes).

## Hard-coded inputs

A few numbers enter the figures as constants. Each is commented where it is defined.

| Constant | Where | What it is |
|---|---|---|
| 1/calH_max = 0.569 (beta/H_* = 3), 0.542 (6) | `deltapt/largest_peaks.py` | `inv_calH_max.json` rounded to three digits |
| `INV_CALH_MAX` | `figures/long/psi_mass_function.py` | the same, rounded to three digits |
| beta_PBH/P(>1) = 0.55 (B), 0.71 (A) | survival figures | 3 times the mean critical-collapse factor of the precise fits over beta/H_* = 3 to 8 |
| [H(t_L)/H_*]^{1/2} = 0.6 | `figures/long/survival_tailforms.py` | round value of `xi_tail.json`, for the reheating markers |
| d ln M_H / d ln L = 1.78 | `figures/long/psi_mass_function.py` | slope of the horizon mass with the collapse scale |
| Gouttenoire and Volansky fit constants | `deltapt/bounds.py` | arXiv:2305.04942, Eqs. 15 and 16 |
| gamma = 0.36, K = 3 | `deltapt/collapse.py` | critical collapse |
