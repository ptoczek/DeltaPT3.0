# Solver: sources, builds and production runs

This folder holds the C++ code that produced the raw data in `data/`, the exact
arguments of every production run, and scripts to repeat them.

| Folder or file | Program | Data it makes |
|---|---|---|
| `production/` | ball solver, driver `main_PT_Lscan.cpp` | `data/precise/{A,B}`, `data/fast/{A,B}`, `data/fast_highrate/A` |
| `catalogue/` | global catalogue generator, driver `main_CL_global.cpp` | `data/catalogue` |
| `validation/` | validation ensemble, driver `main_extended.cpp` | `data/validation/{runA,runB}` |
| `jobs/` | SLURM templates, task lists and local run scripts | |
| `stubinc/` | a header stub, only for Homebrew GCC on macOS | |
| `build.sh` | builds every binary into `bin/` | |
| `MD5SUMS` | md5 of every file in this folder | |

`data/spectrum` cannot be rebuilt from this folder. See "What could not be recovered".

Every C++ file is shipped byte for byte as it was compiled for one of the runs,
so its md5 sum can be checked against the records quoted under "Provenance" (one
file, `production/functions_A_conv.cpp`, is a reconstruction, see there). The
files were not cleaned up for the release. Their comments record the development in the
words of the time, and several files contain routines that the runs never call
(for example `rhoevolutionNG_new0` to `rhoevolutionNG_new4` in the `functions*.cpp`
files). Every run that matters is described in this README, so the comments are
not needed to use the code.


## Relation to P. Toczek's solver

The solver at the root of this repository is P. Toczek's. The three programs here
descend from it and keep its organisation: a driver `main*.cpp`, the physics in
`functions*.cpp` with the routine names of the original (`averageevolution`,
`findtrange`, `Nbark`, `ddist`, `Fk2`, `gamma_w_fun`, the four `*_term_fun`
mean-field kernels and the evolution `rhoevolutionNG_new`), and `basics.cpp`,
`basics.h`. The `basics.*` files of `production/` and `validation/` are
byte-identical to those of P. Toczek's code as we received it in July 2026.

* `validation/` is the July 2026 state. `main_extended.cpp` describes itself as
  the original `main.cpp` for small scans. `functions_scenarioA.cpp` and
  `functions_scenarioB.cpp` are the two closures of the papers (scenario A keeps
  the whole wall population, scenario B removes the collided fragments and adds
  the plasma flux).
* `production/main_PT_Lscan.cpp` states in its header that its control flow is
  P. Toczek's cluster driver `main_cluster_run.cpp`, extended from one ball radius
  to 26 nested radii that all replay one bubble catalogue per history.
  `production/functions.cpp` is the scenario B physics with the changes needed for
  that scan (catalogue replay, one exact to mean-field handover time for all
  radii, and the replay cut `PTL_JCUT`). `production/functions_A_conv.cpp` is the
  same file with the scenario A differences inserted under `#ifdef SCEN_A`. Its
  header says how it was generated: the A minus B difference of the two
  `validation/` closures, applied to `functions.cpp`.
* `catalogue/` is a separate driver for one large global catalogue, evolved at 32
  nested radii, built on the same `functions.cpp` lineage.


## Compiler: use GCC

The bubble catalogues are drawn with `std::mt19937_64` and the standard
distributions (`std::poisson_distribution`, `std::normal_distribution`,
`std::generate_canonical`). The generator is fully specified by the C++ standard,
the distributions are not. GCC's libstdc++ and clang's libc++ turn the same random
stream into different bubbles, so a clang build gives other nucleation histories
and does not reproduce `data/precise`, `data/fast`, `data/fast_highrate` or the
catalogue in `data/catalogue`. All of these were made with GCC. On macOS,
`/usr/bin/g++` is Apple clang. Use Homebrew GCC (`/opt/homebrew/opt/gcc/bin/g++-16`
was used for the checks below) with `-I stubinc`, which `build.sh` adds on macOS.

Two cases do not depend on the compiler. The profile tables in `data/catalogue`
replay the stored catalogue instead of drawing one, and the validation ensemble
comes out the same with GCC and Apple clang (its mean bubble number per time step
is small, where the two libraries draw alike).

The cluster builds of the ball solver used `-march=native` on x86-64, which lets
GCC fuse multiplies and adds. Another machine fuses differently, so values differ
in the last bits. The checks below find agreement to 2e-16 of the largest value in
the fast arm and 2e-15 in the precise arm.


## Build

Copy `solver/` to a path without spaces (the catalogue generator reads paths from
a white-space separated list file), then

```
cd solver
CXX=g++ ./build.sh                                   # Linux
CXX=/opt/homebrew/opt/gcc/bin/g++-16 ./build.sh      # macOS
```

This writes into `bin/`:

| Binary | Sources | Flags of the published runs |
|---|---|---|
| `binPTL_conv` | `production/{main_PT_Lscan.cpp, functions.cpp, basics.cpp}` | `g++ -O3 -march=native -std=c++17 -pthread` (GCC 8.5.0) |
| `binPTL_conv_A` | `production/{main_PT_Lscan.cpp, functions_A_conv.cpp, basics.cpp}` | same plus `-DSCEN_A` |
| `binGlobal_A` | `catalogue/src_A/{main_CL_global.cpp, functions.cpp, basics.cpp}` | `g++ -O2 -std=c++17 -pthread` (GCC 8.5.0, x86-64, no FMA) |
| `binGlobal_B` | `catalogue/src_A/main_CL_global.cpp`, `catalogue/src_B/functions.cpp`, `catalogue/src_A/basics.cpp`, with `-Isrc_B -Isrc_A` | same |
| `binGlobal_A_siggam` | `catalogue/src_A` with `catalogue/sigmagamma_dump.patch` applied | `build.sh`, Homebrew GCC 16 `-O2 -ffp-contract=off -std=c++17` |
| `binGlobal_A_src`, `binGlobal_B_src` | as `binGlobal_A`, `binGlobal_B`, with `catalogue/sources_column.patch` applied | `build.sh`, Homebrew GCC 16 `-O2 -ffp-contract=off -std=c++17` |
| `binPTL_nw` | `production/` with `production/nowall.patch` applied, built as `binPTL_conv` (not built by `build.sh`) | Homebrew GCC 16 `-O3 -march=native -std=c++17 -pthread` |
| `binValA`, `binValB` | `validation/{main_extended.cpp, functions_scenario{A,B}.cpp, basics.cpp}` | `g++ -O2 -std=c++17` (compiler not recorded, GCC and Apple clang give the same files) |

`build.sh` takes `CXX`, `PROD_FLAGS` (default `-O3 -march=native`), `CAT_FLAGS`
(default `-O2 -ffp-contract=off`, which on x86-64 is the production build and on
arm64 avoids fused multiply-adds) and `EXTRA_FLAGS`.


## Provenance: which source made which data set

| Data | Made by | Where | Shipped source and how closely it reproduces the data |
|---|---|---|---|
| `data/precise/B` (76 chunks) | `binPTL_conv` | cluster, GCC 8.5.0 | `production/` with `functions.cpp`, byte-identical to the run (md5 sums below). Checked on 4 histories of `b8.0_c1`, all 26 radii: agreement to 2e-15 of the largest value |
| `data/precise/A` (77 chunks) | `binPTL_conv_A` | cluster, GCC 8.5.0 | `production/` with `functions_A_conv.cpp`. This file was rebuilt from its recipe (the run record keeps the md5 of the binary, ca9c09dd, not of the source). Checked on 4 histories of `b5.0_c1`, 3 radii: agreement to 2e-15 of the largest value |
| `data/fast/B` (384 chunks) | `binPTL_conv` | cluster, GCC 8.5.0 | as `data/precise/B`. Checked on 100 histories of `b3/c000`: 57 bitwise equal, the rest within 2e-16 |
| `data/fast/A` (384 chunks) | `binPTL_conv_A` | cluster, GCC 8.5.0 | as `data/precise/A`. Checked on 100 histories of `b3/c000`: 42 bitwise equal, the rest within 2e-16 |
| `data/fast_highrate/A/b9` to `b12` (5 chunks each) | a laptop descendant of `production/` with extra diagnostics and speed switches, Homebrew GCC 16 | laptop | not shipped. `binPTL_conv_A` with the settings given below reproduces it. Checked on 32 histories of `b10/c00000`: delta^(C) bitwise equal |
| `data/precise_nowall/B` | `binPTL_nw` with `PTL_NOWALL=1` | laptop, Homebrew GCC 16 | `production/` plus `nowall.patch`, the exact sources |
| `data/catalogue`: catalogue, `bkg_*`, `profile_*` | `binGlobal_A`, `binGlobal_B` | cluster, GCC 8.5.0 | `catalogue/`, see the next paragraph. The regenerated catalogue has the same 4141617 bubbles, the same nucleation times bit for bit, and distances within 8e-16 relative (the macOS `cbrt` differs from glibc's in the last bit). The background table is byte-identical. Replaying the published catalogue at one radius, the A profile has delta^(C) bitwise equal and the B profile agrees to 1e-13 |
| `data/catalogue/dense` | `binGlobal_A_src`, `binGlobal_B_src` with `nrows=0`, one radius | laptop, Homebrew GCC 16, as built by `build.sh` | `catalogue/` plus `sources_column.patch`, the exact sources. Its first eleven columns are bitwise equal to an earlier 32-radius dense run without the patch (Apple clang), whose every 35th row matched the `profile_*` tables to 1e-16 (A) and 3e-9 (B) |
| `data/catalogue/sigmagamma_dump_A_g1692999.dat.gz` | `binGlobal_A_siggam` | laptop, Homebrew GCC 16, as built by `build.sh` | `catalogue/src_A` plus `sigmagamma_dump.patch`, the exact sources |
| `data/validation` | `binValA`, `binValB` | laptop (no run record) | `validation/`, the exact sources. Histories 0 to 2 of both closures rebuilt byte-identical, with GCC and with Apple clang |

The md5 sums recorded with the cluster runs are

```
binPTL_conv (B):      production/basics.cpp 9492359c  basics.h ef2e5aa9  functions.cpp 6202f017
                      functions.h a9313dd1  main_PT_Lscan.cpp e6840e66   binary d3516a21
binPTL_conv_A (A):    the same main, header and basics with functions_A_conv.cpp   binary ca9c09dd
binGlobal (A and B):  main_CL_global.cpp e026a36e  functions.h b50aaa37  basics.cpp f0a4a4ff
                      basics.h d4ea24fa  A: functions.cpp ab4512b2  B: functions.cpp 484b8683
```

The catalogue generator is shipped in its later state, which made `data/catalogue/dense`.
It differs from the cluster version of `data/catalogue` in two places. The first
changes nothing, the second moves the B profiles by about 1e-13 (see "Checks"):

* `main_CL_global.cpp` (md5 0738933f) adds the option `nrows=` to profbatch. Its
  default, 500 rows per radius, is the hard-coded value of the cluster version.
* `src_B/functions.cpp` (md5 68368a72) integrates the background false-vacuum
  fraction with recentred moments, as `src_A/functions.cpp` already did. The cluster
  version (484b8683) used raw moments, which put 58 of the conformal-time nodes near
  the end of the transition 1 ulp away from the A grid. The cluster run therefore
  fed closure B the A catalogue with those nucleation times moved onto the B grid
  by at most 1e-16. With the shipped file both closures share one grid and replay
  the catalogue as it is.

`catalogue/sigmagamma_dump.patch` is the patch that made the published dump. An
earlier dump of the walls 1, 2, 3, 10, 30 and 100, made with Apple clang `-O3`, agrees
with it to 1e-11 relative on the walls they share.

`catalogue/sources_column.patch` adds the column Sv of `data/catalogue/dense`, the
momentum-flux source of delta^(C), -(rho + p) <nabla^2 v>_L/(a calH). In scenario B it
also adds the plasma flux to that source. It changes no evolution: the other eleven
columns come out bitwise equal to those of the unpatched generator.


## How to run each data set

All runs are deterministic. History `js` (a global index) uses `mt19937_64` seeded
with `20260722 + 7919*js`, so a chunk can be cut, merged or rerun anywhere and gives
the same values. `PTL_NB` (histories held in memory) and the thread count do not
change the results.

### `data/precise/A` and `data/precise/B`

26 nested radii per history, 2048 histories per chunk. The task files list one
chunk per line, `beta chunk js0 Nsim J_budget`, exactly as run:

* `jobs/tasks_precise_B.txt`: beta/H = 3..8, `J_budget` 15360, 76 chunks.
* `jobs/tasks_precise_A.txt`: beta/H = 3..5 at 30720, beta/H = 6, 7 at 92160 and
  beta/H = 8 at 138240, 77 chunks. At beta/H = 8 the first chunk was run as two
  halves of 1024 histories (`c0h0`, `c0h1`).

```
cd jobs && mkdir -p logs
sbatch --array=0-37%4 --export=ALL,SCEN=B,TASKFILE=$PWD/tasks_precise_B.txt precise.slurm
sbatch --array=0-38%4 --export=ALL,SCEN=A,TASKFILE=$PWD/tasks_precise_A.txt precise.slurm
```

Each chunk runs

```
PTL_TRUNC=0 PTL_NK=26 PTL_NKGEN=26 PTL_NB=<Nsim> PTL_NW=64 SLURM_CPUS_PER_TASK=64 \
PTL_PROFILE=1 PTL_ESTOP=1 PTL_JALIGN=1 PTL_JCUT=1 PTL_JCAPFAC=1.5 PTL_JDIAG=1 \
  binPTL_conv[_A] <beta> 0.0 <js0> <Nsim> 10.0 <J_budget>
```

in the folder `b<beta>_<chunk>`, which is the layout of `data/precise/{A,B}`. One
chunk of 2048 histories took 2 to 4.5 hours on 64 cores and 30 to 90 GB at
`J_budget` 15360 to 30720. The scenario A chunks at beta/H = 6 to 8 (`J_budget`
92160 and 138240) took up to 16 hours and 220 GB each, which is why the template
asks for 30 hours and 500 GB per node.

### `data/precise_nowall/B`

Scenario B without the wall terms, for the faint lines of the letter's Fig. `fig:survival`.
`production/nowall.patch` adds the switch `PTL_NOWALL`. With `PTL_NOWALL=1` the wall
sources <nabla^2 v>, <nabla^2 Pi>, <Pi> and <v> are zero, late-bubble and constant parts
included, so that Phi = Psi and the plasma carries all of the momentum q. Without the
switch the patched solver is the shipped one (see "Checks"). Scenario A has no plasma,
so without the walls its delta^(C) is zero and it has no such run.

```
cp -R production nowall && cd nowall && patch -p1 < nowall.patch
g++ -O3 -march=native -std=c++17 -pthread -I../stubinc \
    main_PT_Lscan.cpp functions.cpp basics.cpp -o binPTL_nw
```

The runs replay the histories of `data/precise/B` (same seeds, radii and `J_budget`),
beta/H = 3 to 6, in chunks of 1024 histories from `js0` = 0, each in `b<beta>_c<chunk>`:

```
PTL_NOWALL=1 PTL_TRUNC=0 PTL_NK=26 PTL_NKGEN=26 PTL_PROFILE=1 PTL_ESTOP=1 \
PTL_JALIGN=1 PTL_JCUT=1 PTL_JCAPFAC=1.5 PTL_NB=1024 PTL_NW=3 \
  binPTL_nw <beta> 0.0 <js0> 1024 10.0 15360
```

Without the wall kernels a history costs about 20 core-seconds at 26 radii, against
about 650 with them, so one chunk takes two hours on 3 threads of a laptop.

### `data/fast/A` and `data/fast/B`

One radius, k = 0.8 k_max, 10^6 histories per rate in 64 chunks of 15625. Chunk
`c` of every rate holds the histories `c*15625` to `c*15625 + 15624`, so A and B
are the same histories.

```
cd jobs && mkdir -p logs
sbatch --array=0-191%4 --export=ALL,SCEN=A fast.slurm
sbatch --array=0-191%4 --export=ALL,SCEN=B fast.slurm
```

Each chunk runs, in `b<beta>/c<ccc>`,

```
PTL_NK=1 PTL_QQ=1.3161 PTL_II0=0 PTL_JK0=7 PTL_NB=1024 PTL_NW=64 SLURM_CPUS_PER_TASK=64 \
PTL_ESTOP=1 PTL_PROFILE=0 \
  binPTL_conv[_A] <beta> 0 <c*15625> 15625 10 122880
```

`J = 122880` exceeds the number of bubbles that reach the ball, so every bubble is
treated exactly. A chunk took 7 to 17 minutes on 64 cores and 12 to 36 GB.

### `data/fast_highrate/A`

The scenario A fast arm at beta/H = 9, 10, 11 and 12, 10^4 histories per rate in five
chunks of 2000, otherwise the settings of `data/fast`:

```
jobs/run_fast_highrate.sh <OUT> [rates]  # rates "9 10 11 12" and NTHREADS=4 by default
```

runs, for `js0` = 0, 2000, 4000, 6000, 8000, in `c<js0 as 5 digits>`,

```
PTL_NK=1 PTL_JK0=7 PTL_II0=0 PTL_QQ=1.3161 PTL_NB=1024 PTL_ESTOP=1 PTL_PROFILE=0 \
  binPTL_conv_A <beta> 0 <js0> 2000 10 122880
```

The published chunks were made on a laptop by a descendant of `production/` (same
driver and physics plus diagnostics) with `PTL_FASTF=1 PTL_CATONLY=1` and without
`PTL_ESTOP`. `PTL_FASTF=1` selected the prefix and suffix products of F^{neq j}
that `production/functions_A_conv.cpp` always uses, `PTL_CATONLY=1` skipped the
evolution in the catalogue pass, and `PTL_ESTOP=1` only stops each evolution after
the last time read. None of the three changes delta^(C) (see "Checks"). That run wrote its
files with a `_f0` before the suffix and two more outputs (`_ext.bin`, `_prof.bin`),
which the analysis does not read. About 2 core-seconds per history with
`PTL_ESTOP=1`, so the 10^4 histories of a rate take a few core-hours.

### `data/catalogue`

```
jobs/run_catalogue.sh <OUT> catalogue    # catalogue_A_g1692999.dat, bkg_A_g1692999.dat (seconds)
jobs/run_catalogue.sh <OUT> profiles     # profile_*, bkg_*, compaction_* for A and B
jobs/run_catalogue.sh <OUT> dense        # dense/profile_{A,B}_g1692999.dat, one radius, with Sv
jobs/run_catalogue.sh <OUT> siggam       # sigmagamma_dump_A_g1692999.dat.gz
```

The steps after the first replay the stored catalogue, from `<OUT>/catalogue` or
from `$DELTAPT_DATA/catalogue`. One profile run is about 2.6 core-hours per closure.
`NTHREADS` sets the threads. The commands are

```
# catalogue: one catalogue, index 1692999, seed catseed = 20260724*2654435761 + 40503*(1692999+1) (unsigned 32 bit)
CATSIZE_MAX=64000000 binGlobal_A catonly 5.0 0.0 0.10 30.0 1692999 1693000 20260724 1.43 100 A
# profiles, T = A and B, list.txt holds the line "g1692999 <catalogue file>"
CATSIZE_MAX=64000000 JDMAX=20000 KSCAN_MIN=0.15 KSCAN_MAX=2.0 KSCAN_N=32 NTHREADS=64 \
  binGlobal_<T> profbatch 5.0 0.0 0.10 30.0 0 0 20260724 1.43 100 <T> list=list.txt outdir=<dir>/
# dense profiles, one radius (the 16th of the 32 above), with the source column Sv
CATSIZE_MAX=20000000 KSCAN_MIN=0.52531095061815114 KSCAN_MAX=0.52531095061815114 KSCAN_N=1 NTHREADS=4 \
  binGlobal_<T>_src profbatch 5.0 0.0 0.10 30.0 0 1692999 20260724 0 100 <T> list=list.txt outdir=<dir>/ nrows=0
# wall-energy dump, one radius (the 16th of the 32 above), then gzip
KSCAN_MIN=0.52531095061815114 KSCAN_MAX=0.52531095061815114 KSCAN_N=1 SIGGAM_DUMP=siggam_dump.dat \
  binGlobal_A_siggam profbatch 5.0 0.0 0.10 30.0 0 0 20260724 1.43 100 A list=list.txt outdir=<dir>/
```

The nucleation cut `tnuc_cut = 1.43` does not bind. The sampler stops by itself at
the first grid time where rho_V <= 1e-10 rho_V0 (t = 1.4275), and a run with the
cut switched off (`0`) gives a byte-identical catalogue. In profbatch mode the
arguments `c0`, `c1` and `tnuc_cut` are only printed.

### `data/validation`

```
jobs/run_validation.sh <OUT>
```

runs `binVal{A,B} 8.0 0.0 10 12 100.0` in `validation/run{A,B}`: ten histories
(js = 0..9), k index 12 (k = 0.9 k_max), grid to t = 100. It takes a few minutes.


## Ball solver reference (`production/`)

```
binPTL_conv[_A] <beta> <gamma/beta> <js0> <Nsim> [tmax = 10] [J = 100]
```

The nucleation rate is Gamma(t) = exp(beta t - (gamma/beta * beta t)^2 / 2) in units
of H_*. Histories `js0` to `js0 + Nsim - 1` are evolved. The ball radii are
L_i = 1/k_i with k_i = f k_max QQ^(II0 - i), i = 0..NK-1, where f is entry `JK0` of
(0.1, 0.2, ..., 0.8, 0.82, ..., 0.98, 1.0), so `JK0 = 7` is 0.8 and `JK0 = 12` is 0.9.
Each history draws one catalogue in the largest ball and replays it in every ball.
delta^(C) of ball i is read at its horizon crossing (or at percolation when
k_i >= k_max). `J` is the number of bubbles treated exactly. With `PTL_JALIGN=1` it is
the budget at the generation ball, which fixes one handover time for all radii, and
the arrays are sized `max(J + 32, PTL_JCAPFAC * J)`.

| Variable | Default | Production | Meaning |
|---|---|---|---|
| `PTL_NK` | 26 | 26 precise, 1 fast | number of radii evaluated |
| `PTL_NKGEN` | `PTL_NK` | 26 precise | the catalogue is drawn in ball `PTL_NKGEN - 1` |
| `PTL_QQ`, `PTL_II0`, `PTL_JK0` | 1.0476, 4, 12 | the defaults (precise), 1.3161, 0, 7 (fast) | radius grid, see above |
| `PTL_JALIGN` | 0 | 1 precise | one exact to mean-field handover time for every radius |
| `PTL_JCAPFAC` | 3.0 | 1.5 precise | array capacity factor under `PTL_JALIGN` |
| `PTL_JCUT` | 0 | 1 precise | replay in each ball only the catalogue bubbles that enter it before the handover (needs `PTL_JALIGN=1`) |
| `PTL_PROFILE` | 1 | 1 precise, 0 fast | write the common-time profile `_prof.bin` |
| `PTL_ESTOP` | 0 | 1 | stop each evolution after the last time read (exact) |
| `PTL_ESTOPPAD` | 8 | 8 | steps kept after that time |
| `PTL_JDIAG` | 0 | 1 precise | print the handover diagnostics of every radius |
| `PTL_TRUNC`, `PTL_TRUNCPAD` | 0, 200 | 0 | shorten the background per radius. Changes the mean-field kernels, keep 0 |
| `PTL_NOGENK` | 0 | 0 | draw the catalogue at k_0 instead of the largest ball (test only) |
| `PTL_DENSITY` | 0 | 0 | if > 0, J = density * L_gen^3 |
| `PTL_JDMAX` | 20000 | 20000 | bins of the nucleation-distance tables |
| `PTL_NB` | 64 | Nsim precise, 1024 fast | histories held in memory at once |
| `PTL_NW` | 10 | 64 | worker threads. `SLURM_CPUS_PER_TASK`, when set, overrides it |
| `CL_DDPREC` | 1 | 1 | stride of the distance integral in `Fk2` |
| `PTL_LATEHIST` | 0 | 0 | late-bubble sources: 0 tables with the ensemble-mean false vacuum (published runs), 3 recomputed with the history's own false vacuum (recommended for new runs), 1 and 2 checks. See below |

Outputs, written to the current folder with the stem
`PTL_beta_<beta>_gammaperbeta_<g>_js<js0>` (three decimals):

| File | Content |
|---|---|
| `_dC.bin` | float64, `Nsim x NK`, row-major `[js][i]`: delta^(C) of ball i at its own evaluation time |
| `_psi.bin`, `_R.bin` | the same layout for Psi and R = Psi - a H q/(rho + P) |
| `_prof.bin` | float64, `Nsim x NK x NK`, `[js][i][j]`: delta^(C) of ball i at the evaluation time of ball j |
| `_meta.txt` | the run parameters, one `key value` per line, then `k i k_i t_i` for every radius and the mean number of exactly treated bubbles per radius (`jbmean`) |

`data/precise` keeps `_dC.bin`, `_prof.bin` and `_meta.txt`. `data/fast` keeps
`_dC.bin` and `_meta.txt`.

### Late-bubble sources (`PTL_LATEHIST`)

Past the handover, the bubbles j > J enter through four averaged sources (boundary
flux, nabla^2 Pi, Pi and v, App. D/E of the paper). Each late bubble carries the
collision-averaged wall energy F gamma_w - S_c, and the collision sum S_c is built from
the changes of F. With `PTL_LATEHIST=0` the four `*_term_fun` kernels tabulate these
sums once per ball with the ensemble-mean false-vacuum fraction `Ft`. The late sources
are then the same in every history. In a given history the late walls see that
history's own false vacuum, so the tables miss a part of the late contribution that
follows the early fluctuation of the history. At finite J the distribution of
delta^(C) comes out too narrow and its tail too low, most in scenario A at high
beta/H_*.

`PTL_LATEHIST=3` recomputes the same four sums at run time, step by step, with the
false-vacuum fraction of the ball being evolved, F = F_S F_W. The sources are needed
at the top of a step, before that step's F is known, so F is lagged by one step.
Modes 1 and 2 are checks: run time with the mean `Ft`, without and with the lag. The
code is in `late_hist_sources` of `functions.cpp` and `functions_A_conv.cpp`. A run
with the flag on writes `latehist <mode>` to `_meta.txt`.

Checks on one ball of radius 1/(0.8 k_max) (`PTL_NK=1 PTL_QQ=1.3161 PTL_II0=0
PTL_JK0=7`), 1000 histories, against the same histories with every bubble tracked:

* With the flag off the output files are byte-identical to the solver without it.
  Mode 1 reproduces the tables bit for bit, and the lag of modes 2 and 3 is a
  common shift of 0.016 standard deviations.
* Mode 0 at J = 100 gives 0.68 of the width of delta^(C) and 0.62 of its top 1% in
  scenario A at beta/H_* = 8, 0.92 and 0.90 in scenario B at beta/H_* = 3.
* Mode 3 gives 0.95 and 0.88 at J = 100, 0.99 and 1.01 at J = 1000, in scenario A at
  beta/H_* = 8, and 1.00 and 1.00 in scenario B at beta/H_* = 3 and J = 100. The
  width of R is within 1% of the exact one.

The cost per history is one pass over the earlier time steps per step, small next to
the table setup.

The published `data/precise` were made with mode 0. The fast arms, `data/fast` and
`data/fast_highrate`, use J = 122880 with no handover, so no late sources enter them
and the flag has no effect there.


## Catalogue generator reference (`catalogue/`)

```
binGlobal_<T> <mode> <beta> <gamma/beta> <kfrac_min> <tmax> <c0> <c1> <seed0> <tnuc_cut> <J> <tag> [key=value ...]
```

The catalogue `c` is a Poisson bubble field in a comoving ball of radius
Rmax = 1/(kfrac_min k_max) (5.4222 here), drawn with the seed
`seed0*2654435761 + 40503*(c+1)`.

* `catonly` writes `bkg_<tag>.dat` (columns t, a, H, calH) and, for every `c` in
  `[c0, c1)`, `shard_<c/1000>/catalogue_<tag>_g<c>.dat` (columns conformal
  nucleation time, comoving distance from the centre).
* `profbatch` reads the catalogues listed in `list=<file>` (lines `id path`) and
  evolves each at `KSCAN_N` radii, k = k_max * (`KSCAN_MIN` ... `KSCAN_MAX`)
  geometrically spaced. It writes to `outdir=<dir/>`:
  `profile_<tag>_<id>.dat` (columns t, L, k, delta^(C), q, F, Pi, phi, psi,
  nabla^2 Pi, delta p, one block of rows per radius, every `ntime/nrows`-th time
  step), `bkg_<tag>_<id>.dat` and `compaction_<tag>_<id>.dat` (one row per radius,
  its header explains the columns).
* `search` and `profile` are earlier modes that the published data do not use.

Environment: `CATSIZE_MAX` (size guard, default 2e6), `JDMAX` (default 20000),
`KSCAN_MIN`, `KSCAN_MAX`, `KSCAN_N` (defaults 0.25, 3.0, 40), `NTHREADS` or
`SLURM_CPUS_PER_TASK`. With the patch, `SIGGAM_DUMP=<file>` writes for the
walls j = 1, 3, 5, 18 and 100 in order of arrival (solver index j - 1) the columns t, tau, j, eta_nuc, d, jtn,
F^{neq j}, the free-wall sigma gamma, its uncollided part, minus the fragment sum,
the collision-averaged sigma gamma, a and H. The stream is never flushed, so its
last line is cut. The figures skip incomplete lines.


## Validation driver reference (`validation/`)

```
binVal<T> <beta> <gamma/beta> [Nsim = 1000] [k index = 12] [tmax = 1.077]
```

`J = 100` is fixed. It writes `bkg_beta_*.dat` (t, a, H, tau, rho_V, rho_R),
`klist_beta_*.dat` (k, t_k, H(t_k)) and, for the first ten histories,
`results_combined_rand_beta_*_<js>.dat` (t, F, delta^(C), delta^(N), Phi, Psi, q,
boundary term, R, Pi, nabla^2 Pi). Other files it writes are not used.
`SLURM_CPUS_PER_TASK` sets the threads (default 10).


## Checks

Done for this release with Homebrew GCC 16.2.0 on an Apple M4, at most 4 threads,
comparing with the published files:

| Data | Run | Result |
|---|---|---|
| `data/fast/B` | `binPTL_conv`, histories 0 to 99 of `b3/c000` | 57 of 100 values bitwise equal, the others within 1.1e-16 (2e-16 of the largest value) |
| `data/fast/A` | `binPTL_conv_A`, histories 0 to 99 of `b3/c000` | 42 of 100 bitwise equal, the others within 1.7e-16 (2e-16 of the largest value) |
| `data/precise/B` | `binPTL_conv`, histories 2048 to 2051 of `b8.0_c1`, all 26 radii | `_dC.bin` and `_prof.bin` within 2.4e-16 (2e-15 of the largest value), 28 of 104 and 763 of 2704 values bitwise equal |
| `data/precise/A` | `binPTL_conv_A`, histories 2048 to 2051 of `b5.0_c1`, the 3 smallest radii | within 6e-16 (2e-15 of the largest value) |
| `data/fast_highrate/A` | `binPTL_conv_A` with `PTL_ESTOP=1 PTL_PROFILE=0`, histories 0 to 31 of `b10/c00000` | delta^(C) bitwise equal, Psi and R within 7e-17 of the largest value |
| `data/catalogue` | `binGlobal_A catonly` | same 4141617 bubbles, nucleation times bitwise equal, distances within 8e-16 relative, `bkg_A` byte-identical |
| `data/catalogue` | `binGlobal_A` and `binGlobal_B profbatch` replaying the published catalogue at one radius, L = 1.032194 (`KSCAN_N=1`) | A: delta^(C), F, Pi and nabla^2 Pi bitwise equal in all 514 rows, q, phi and psi within 1e-16 of the largest value. B: delta^(C) within 1.1e-13 of the largest value (504 of 514 rows bitwise equal), the other columns within 1e-16. `bkg_A` and `bkg_B` byte-identical |
| `data/validation` | `binValA` (GCC and Apple clang) and `binValB` (Apple clang), histories 0 to 2 | `results_combined_rand_*_{0,1,2}.dat`, `bkg_*` and `klist_*` byte-identical |
| `PTL_NOWALL` | `binPTL_nw` without `PTL_NOWALL` against `binPTL_conv`, beta/H = 4, `PTL_NK=3 PTL_NKGEN=26`, 2 histories | `_dC.bin`, `_prof.bin`, `_R.bin` and `_psi.bin` byte-identical |
| `PTL_LATEHIST` | `binPTL_conv_A` at beta/H = 8 and `binPTL_conv` at beta/H = 3, one ball (`PTL_NK=1 PTL_QQ=1.3161 PTL_II0=0 PTL_JK0=7`), J = 100, histories 0 to 39, against the solver before the option was added | flag off: `_dC.bin`, `_R.bin`, `_psi.bin` and `_meta.txt` byte-identical. Mode 1: equal to the flag off. Mode 3: bitwise equal to the test build of the checks in "Late-bubble sources" |

The precise A check used `PTL_NK=3 PTL_NKGEN=26`. This keeps the generation ball, the
catalogue, the handover time and the radii of the production and only skips the 23
larger balls, which hold most of the cost. The precise B check took 18 minutes and
the others between one and five minutes, on 4 threads of a shared machine. Only
these subsets were rerun. The full chunks were not.

`jobs/check_build.sh` repeats the two fast-arm checks and the catalogue check in a
few minutes.


## What could not be recovered

* `data/spectrum` (the variance spectra `pk_spectrum_sigma_fine_hiN_b*.csv`). Its
  driver `main_pk_fine_hiN.cpp` and the `functions.cpp` of that time (June 2026) are
  lost, and the run seeded its random numbers from the clock. The data are shipped
  as they are and cannot be regenerated.
* The cluster records keep md5 sums of every source of `data/precise/B`,
  `data/fast/B` and `data/catalogue`, but only of the binary for scenario A.
  `production/functions_A_conv.cpp` was rebuilt by applying the recorded patch to
  the recorded starting file. The agreement in "Checks" (bitwise for most values)
  is the evidence that it is the file that ran.
* No run record survives for `data/validation`. The build line is the one written
  next to the data at the time, and the check above shows that the compiler does
  not matter there.
