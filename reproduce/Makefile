# Figures of the two deltaPT 3.0 papers.
#
#   make figures        all figures into output/ (needs the reduced data, see data/README.md)
#   make <name>         one figure, for example make bound_treh
#   make pipeline       rebuild data/reduced from the raw solver output
#   make list           names of all figures
#
# DELTAPT_DATA and DELTAPT_OUTPUT move the data and output folders.

PYTHON ?= python3
export PYTHONPATH := $(CURDIR)$(if $(PYTHONPATH),:$(PYTHONPATH))

LONG := big_picture sigmagamma_avg coarse_graining_window nucleation_statistics \
        background_and_perturbations perturbations_ensemble PR_fitfunc_validation \
        pdf_deltaC compaction_betascan deltaC_and_thresholds deltaCc_vs_deltaC \
        survival_tailforms ratio_by_Lmax psi_mass_function bound_treh \
        appD_late_bubbles survival_forms
LETTER := letter_bubbles_ball letter_compaction letter_survival letter_bound_flipped

# Order matters: later steps read the output of earlier ones.
PIPELINE := spectrum_fit reduce_precise largest_peaks inv_calH_max tail_threshold \
            collect_fast xi_tail fit_tails highrate

.PHONY: figures pipeline list $(LONG) $(LETTER)

figures: $(LONG) $(LETTER)

$(LONG):
	$(PYTHON) figures/long/$@.py

$(LETTER):
	$(PYTHON) figures/letter/$@.py

pipeline:
	@for step in $(PIPELINE); do \
	    echo "== $$step"; $(PYTHON) pipeline/$$step.py || exit 1; \
	done

list:
	@echo $(LONG) $(LETTER) | tr ' ' '\n'
