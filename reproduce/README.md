# Reproducing the figures of the deltaPT 3.0 papers

This folder makes every figure of

- Y. Gouttenoire, M. Lewicki, P. Toczek, V. Vaskonen, *Linear Perturbation Theory for
  Cosmological First-Order Phase Transitions* (the long paper), and
- Y. Gouttenoire, M. Lewicki, P. Toczek, V. Vaskonen, *Completing the Picture of
  Primordial Black Hole Formation from First-Order Phase Transitions* (the letter),

from the output of the solver, and holds the production version of the solver that
made that output. The solver at the root of this repository, by P. Toczek, is the
reference implementation of the method. This folder is needed only to reproduce the
papers.

## Quick start

```
pip install -r requirements.txt
pip install -e .                 # makes the deltapt package importable
python data/fetch.py             # downloads the reduced data (see data/README.md)
make figures                     # writes every figure into output/
```

`make <name>` makes one figure, for example `make bound_treh`, and `make list` lists
the names. Each figure script can also be run directly, `python figures/long/bound_treh.py
--out somewhere/`. [REPRODUCE.md](REPRODUCE.md) gives, for every figure, its script, its
inputs and the chain back to the solver.

## Layout

| Folder | Content |
|---|---|
| `figures/long/`, `figures/letter/` | one script per figure, named after the PDF it writes |
| `deltapt/` | code shared by several scripts (style, background, threshold, compaction, tail fits, collapse weight, bounds) |
| `pipeline/` | scripts that reduce the raw solver output to the files in `data/reduced/` |
| `solver/` | the C++ that produced the raw data, with build and job scripts ([solver/README.md](solver/README.md)) |
| `data/` | downloaded data, not in git ([data/README.md](data/README.md)) |

## Three levels of reproduction

1. **Figures from reduced data.** `make figures` needs only the figure data (a 175 MB
   download) and takes about seven minutes. The slowest figure,
   `coarse_graining_window`, takes about three.
2. **Reduced data from raw solver output.** `make pipeline` rebuilds `data/reduced/` from
   the raw production (about 2 GB, a separate download). It reproduces the published
   reduced files to about 1e-11 relative, the size of the differences between numpy
   versions.
3. **Raw output from the solver.** [solver/README.md](solver/README.md) gives the sources,
   the build, and the exact arguments, environment and seeds of every production run.
   The precise and fast productions ran on a computing cluster.

## Exactness

With the package versions of `requirements.txt` and the reduced data of the archive,
every figure script writes a PDF that renders pixel for pixel like the figure in the
papers. Other matplotlib versions can move axis labels and legends by a fraction of a
point.

Known limits:

- The spectrum tables behind `PR_fitfunc_validation` (`data/spectrum/`) come from a run
  whose driver program was not kept and whose seeds came from the clock. The fit and the
  figure are reproducible from the tables, the tables are not reproducible from the
  solver.
- The bound of Lewicki, Toczek and Vaskonen (arXiv:2402.04158) drawn in `bound_treh` and
  `letter_bound_flipped` is digitised from Fig. 2 of that paper
  (`data/external/ltv2402_bound_digitised.json`).
- The precise samples (`data/precise/`) compute the sources of the late bubbles,
  j > J, with the ensemble-mean false-vacuum fraction. This lowers the tail of
  delta^(C), most in scenario A at high beta/H_*, so the scenario A abundances and
  bounds of the papers are conservative. The solver now has the option
  `PTL_LATEHIST=3`, which uses the history's own false-vacuum fraction (see
  `solver/README.md`). The published data were not rerun with it.

## Use of AI

The code in this folder was written by Y. Gouttenoire with the help of Claude
(Anthropic), as stated in the acknowledgements of the papers. Y. G. takes
responsibility for it.
