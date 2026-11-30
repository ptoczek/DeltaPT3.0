# DeltaPT3.0
C++ code that computes the evolution of linear perturbations generated in strongly supercooled phase transitions. Generates the distributions of the density contrast and comoving curvature perturbations. 

## Repository contents

| Folder | What it is | Author |
|---|---|---|
| repository root | The deltaPT 3.0 solver: linear cosmological perturbations sourced by the bubbles of a strongly supercooled first-order phase transition. | Piotr Toczek |
| [`reproduce/`](reproduce/) | Everything needed to remake each figure of the two papers below: the production version of the solver used for the papers, the analysis pipeline, and one script per figure. | Yann Gouttenoire, with Claude (Anthropic) |

The root code is the reference implementation of the method. `reproduce/` extends it to
everything the papers compute and is not needed to use the solver. In particular it
evaluates the compaction function on many comoving radii, locates the collapse scale of
each history, measures the collapse threshold from the profile shape, and turns the
resulting distributions into the PBH abundance and the bound on the reheating
temperature.

## Papers

- Y. Gouttenoire, M. Lewicki, P. Toczek, V. Vaskonen, *Linear Perturbation Theory for
  Cosmological First-Order Phase Transitions*, arXiv:XXXX.XXXXX.
- Y. Gouttenoire, M. Lewicki, P. Toczek, V. Vaskonen, *Completing the Picture of
  Primordial Black Hole Formation from First-Order Phase Transitions*, arXiv:XXXX.XXXXX.

Please cite both papers if you use this code (see [`CITATION.cff`](CITATION.cff)).

## Credits

- **Piotr Toczek** wrote the deltaPT 3.0 solver at the root of this repository.
- **Yann Gouttenoire** wrote `reproduce/`, starting from Piotr's solver.
- **Marek Lewicki** and **Ville Vaskonen** are co-authors of both papers.

## Use of AI

The code in `reproduce/` was written with the help of Claude (Anthropic), as stated in
the acknowledgements of the papers. Y. G. takes responsibility for it. Every figure
script was checked to reproduce the published figure.
